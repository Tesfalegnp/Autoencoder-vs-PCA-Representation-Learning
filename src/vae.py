"""Variational Autoencoder (VAE) architecture, loss, training, and evaluation."""

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from src.config import (
    BATCH_SIZE,
    BOTTLENECK_DIMS,
    DEVICE,
    EPOCHS,
    HIDDEN_DIM,
    HISTORIES_DIR,
    INPUT_DIM,
    LEARNING_RATE,
    METRICS_DIR,
    MODELS_DIR,
    RANDOM_SEED,
    ensure_output_dirs,
)
from src.data import DatasetSplit, DigitsDatasetBundle, build_dataloaders
from src.metrics import compute_overall_mse, compute_per_image_mse, summarize_per_image_mse
from src.model import count_parameters
from src.reproducibility import set_seed

# Principled beta weighting to balance per-pixel MSE (~0.03-0.06) against per-image KL (nats)
DEFAULT_VAE_BETA: float = 0.002


@dataclass(frozen=True)
class VAEConfig:
    """Configuration for a Variational Autoencoder run."""

    latent_dim: int
    beta: float = DEFAULT_VAE_BETA
    epochs: int = EPOCHS
    batch_size: int = BATCH_SIZE
    learning_rate: float = LEARNING_RATE
    seed: int = RANDOM_SEED
    input_dim: int = INPUT_DIM
    hidden_dim: int = HIDDEN_DIM
    device: str = DEVICE


class DigitVAE(nn.Module):
    """Fully connected Variational Autoencoder for 8x8 normalized digit images.

    Architecture:
        Encoder shared: Linear(64, 32) -> ReLU
        Posterior head: Linear(32, latent_dim) for mu, Linear(32, latent_dim) for logvar
        Decoder       : Linear(latent_dim, 32) -> ReLU -> Linear(32, 64) -> Sigmoid
    """

    def __init__(
        self,
        latent_dim: int,
        input_dim: int = INPUT_DIM,
        hidden_dim: int = HIDDEN_DIM,
    ) -> None:
        super().__init__()
        if latent_dim <= 0:
            raise ValueError(f"latent_dim must be positive, got {latent_dim}")

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim

        self.encoder_hidden = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
        )
        self.fc_mu = nn.Linear(hidden_dim, latent_dim)
        self.fc_logvar = nn.Linear(hidden_dim, latent_dim)

        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, input_dim),
            nn.Sigmoid(),
        )

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode input [N, 64] into posterior (mu, logvar) each of shape [N, latent_dim]."""
        h = self.encoder_hidden(x)
        return self.fc_mu(h), self.fc_logvar(h)

    @staticmethod
    def reparameterize(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        """Sample z = mu + sigma * eps where eps ~ N(0, I) and sigma = exp(0.5 * logvar)."""
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + std * eps

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Decode latent vectors [N, latent_dim] into reconstructed pixels [N, 64] in (0, 1)."""
        return self.decoder(z)

    def forward(
        self,
        x: torch.Tensor,
        deterministic: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (reconstruction, mu, logvar, z).

        When deterministic=True, uses z = mu (posterior mean) instead of sampling.
        """
        mu, logvar = self.encode(x)
        z = mu if deterministic else self.reparameterize(mu, logvar)
        reconstruction = self.decode(z)
        return reconstruction, mu, logvar, z


def compute_vae_loss(
    reconstruction: torch.Tensor,
    target: torch.Tensor,
    mu: torch.Tensor,
    logvar: torch.Tensor,
    beta: float = DEFAULT_VAE_BETA,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute (total_loss, recon_mse, kl_div).

    recon_mse: mean squared error averaged over batch and 64 pixels.
    kl_div   : mean KL(N(mu, sigma^2) || N(0, I)) per sample in nats.
    total_loss = recon_mse + beta * kl_div.
    """
    recon_mse = F.mse_loss(reconstruction, target, reduction="mean")
    kl_per_sample = -0.5 * torch.sum(
        1.0 + logvar - mu.pow(2) - logvar.exp(),
        dim=1,
    )
    kl_div = torch.mean(kl_per_sample)
    total_loss = recon_mse + beta * kl_div
    return total_loss, recon_mse, kl_div


def train_vae_one_epoch(
    model: DigitVAE,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    beta: float,
    device: str = DEVICE,
) -> tuple[float, float, float]:
    """Run one VAE training epoch; return sample-weighted (total, recon_mse, kl)."""
    model.train()
    sum_total = 0.0
    sum_recon = 0.0
    sum_kl = 0.0
    total_samples = 0

    for (inputs,) in loader:
        inputs = inputs.to(device)
        batch_size = inputs.size(0)

        optimizer.zero_grad()
        recon, mu, logvar, _ = model(inputs, deterministic=False)
        total_loss, recon_loss, kl_loss = compute_vae_loss(
            recon, inputs, mu, logvar, beta=beta
        )
        total_loss.backward()
        optimizer.step()

        sum_total += float(total_loss.item()) * batch_size
        sum_recon += float(recon_loss.item()) * batch_size
        sum_kl += float(kl_loss.item()) * batch_size
        total_samples += batch_size

    return (
        sum_total / total_samples,
        sum_recon / total_samples,
        sum_kl / total_samples,
    )


def evaluate_vae_epoch(
    model: DigitVAE,
    loader: DataLoader,
    beta: float,
    device: str = DEVICE,
    deterministic: bool = True,
) -> tuple[float, float, float]:
    """Evaluate VAE without weight updates; return sample-weighted (total, recon_mse, kl)."""
    model.eval()
    sum_total = 0.0
    sum_recon = 0.0
    sum_kl = 0.0
    total_samples = 0

    with torch.no_grad():
        for (inputs,) in loader:
            inputs = inputs.to(device)
            batch_size = inputs.size(0)

            recon, mu, logvar, _ = model(inputs, deterministic=deterministic)
            total_loss, recon_loss, kl_loss = compute_vae_loss(
                recon, inputs, mu, logvar, beta=beta
            )

            sum_total += float(total_loss.item()) * batch_size
            sum_recon += float(recon_loss.item()) * batch_size
            sum_kl += float(kl_loss.item()) * batch_size
            total_samples += batch_size

    return (
        sum_total / total_samples,
        sum_recon / total_samples,
        sum_kl / total_samples,
    )


def train_vae(
    bundle: DigitsDatasetBundle,
    config: VAEConfig,
    models_dir: Path = MODELS_DIR,
    histories_dir: Path = HISTORIES_DIR,
    verbose: bool = False,
    use_progress_bar: bool = False,
) -> dict[str, Any]:
    """Train a DigitVAE from scratch and save best and last checkpoints."""
    ensure_output_dirs()
    models_dir.mkdir(parents=True, exist_ok=True)
    histories_dir.mkdir(parents=True, exist_ok=True)

    set_seed(config.seed)
    loaders = build_dataloaders(
        bundle=bundle,
        batch_size=config.batch_size,
        seed=config.seed,
    )

    model = DigitVAE(
        latent_dim=config.latent_dim,
        input_dim=config.input_dim,
        hidden_dim=config.hidden_dim,
    ).to(config.device)

    param_info = count_parameters(model)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)

    if verbose:
        print("=" * 60)
        print(f"TRAINING VAE — LATENT DIMENSION {config.latent_dim}")
        print("=" * 60)
        print(f"Model: VAE-{config.latent_dim}D | Beta: {config.beta} | Device: {config.device.upper()}")
        print(f"Epochs: {config.epochs} | Batch size: {config.batch_size} | Optimizer: Adam (lr={config.learning_rate})")
        print(f"Trainable parameters: {param_info['total_parameters']:,}\n")

    epochs_list: list[int] = []
    train_total_hist: list[float] = []
    train_recon_hist: list[float] = []
    train_kl_hist: list[float] = []
    val_total_hist: list[float] = []
    val_recon_hist: list[float] = []
    val_kl_hist: list[float] = []

    best_val_total = float("inf")
    best_val_recon = float("inf")
    best_val_kl = float("inf")
    best_epoch = -1
    best_state_dict: dict[str, torch.Tensor] | None = None

    t0 = time.perf_counter()
    epoch_iter = range(1, config.epochs + 1)
    if use_progress_bar:
        epoch_iter = tqdm(epoch_iter, desc=f"VAE-{config.latent_dim}D", leave=True)

    for epoch in epoch_iter:
        tr_tot, tr_rec, tr_kl = train_vae_one_epoch(
            model, loaders["train"], optimizer, beta=config.beta, device=config.device
        )
        va_tot, va_rec, va_kl = evaluate_vae_epoch(
            model, loaders["validation"], beta=config.beta, device=config.device, deterministic=True
        )

        epochs_list.append(epoch)
        train_total_hist.append(tr_tot)
        train_recon_hist.append(tr_rec)
        train_kl_hist.append(tr_kl)
        val_total_hist.append(va_tot)
        val_recon_hist.append(va_rec)
        val_kl_hist.append(va_kl)

        is_best = va_tot < best_val_total
        if is_best:
            best_val_total = va_tot
            best_val_recon = va_rec
            best_val_kl = va_kl
            best_epoch = epoch
            best_state_dict = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if verbose:
            suffix = " | Best: Saved" if is_best else ""
            msg = (
                f"Epoch {epoch:02d}/{config.epochs:02d} | "
                f"Train Recon: {tr_rec:.6f} | Train KL: {tr_kl:.4f} | "
                f"Val Recon: {va_rec:.6f} | Val Total: {va_tot:.6f}{suffix}"
            )
            if use_progress_bar:
                tqdm.write(msg)
            else:
                print(msg)

    duration_sec = time.perf_counter() - t0
    last_state_dict = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    best_path = models_dir / f"vae_{config.latent_dim}d_best.pt"
    last_path = models_dir / f"vae_{config.latent_dim}d_last.pt"

    torch.save(
        {
            "latent_dim": config.latent_dim,
            "beta": config.beta,
            "checkpoint_type": "best",
            "best_epoch": best_epoch,
            "best_val_total_loss": best_val_total,
            "best_val_recon_mse": best_val_recon,
            "best_val_kl": best_val_kl,
            "final_epoch": config.epochs,
            "parameter_count": param_info["total_parameters"],
            "training_duration_sec": duration_sec,
            "config": asdict(config),
            "model_state_dict": best_state_dict,
        },
        best_path,
    )
    torch.save(
        {
            "latent_dim": config.latent_dim,
            "beta": config.beta,
            "checkpoint_type": "last",
            "best_epoch": best_epoch,
            "final_epoch": config.epochs,
            "final_val_total_loss": val_total_hist[-1],
            "final_val_recon_mse": val_recon_hist[-1],
            "final_val_kl": val_kl_hist[-1],
            "parameter_count": param_info["total_parameters"],
            "training_duration_sec": duration_sec,
            "config": asdict(config),
            "model_state_dict": last_state_dict,
        },
        last_path,
    )

    if verbose:
        print(f"\nBest validation reconstruction MSE: {best_val_recon:.6f}")
        print(f"Best epoch: {best_epoch}")
        print(f"Checkpoint saved: {best_path.name} (and {last_path.name})\n")

    history_payload = {
        "latent_dim": config.latent_dim,
        "beta": config.beta,
        "epochs": epochs_list,
        "train_total_loss": train_total_hist,
        "train_recon_mse": train_recon_hist,
        "train_kl": train_kl_hist,
        "val_total_loss": val_total_hist,
        "val_recon_mse": val_recon_hist,
        "val_kl": val_kl_hist,
        "best_epoch": best_epoch,
        "best_val_total_loss": best_val_total,
        "best_val_recon_mse": best_val_recon,
        "best_val_kl": best_val_kl,
        "final_train_recon_mse": train_recon_hist[-1],
        "final_train_kl": train_kl_hist[-1],
        "final_val_recon_mse": val_recon_hist[-1],
        "final_val_kl": val_kl_hist[-1],
        "training_duration_sec": duration_sec,
        "parameter_count": param_info["total_parameters"],
        "best_checkpoint_path": str(best_path),
        "last_checkpoint_path": str(last_path),
        "config": asdict(config),
    }

    with (histories_dir / f"vae_history_z{config.latent_dim}.json").open("w", encoding="utf-8") as f:
        json.dump(history_payload, f, indent=2)

    return history_payload


def load_best_vae_checkpoint(
    latent_dim: int,
    models_dir: Path = MODELS_DIR,
    device: str = DEVICE,
) -> tuple[DigitVAE, dict[str, Any]]:
    """Load the saved best-validation VAE checkpoint."""
    ckpt_path = models_dir / f"vae_{latent_dim}d_best.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"VAE checkpoint not found: {ckpt_path}")
    payload = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = DigitVAE(latent_dim=latent_dim).to(device)
    model.load_state_dict(payload["model_state_dict"])
    model.eval()
    return model, payload


def evaluate_vae_on_split(
    model: DigitVAE,
    split: DatasetSplit,
    seed: int = RANDOM_SEED,
    device: str = DEVICE,
) -> dict[str, Any]:
    """Evaluate VAE on a split using both posterior mean (deterministic) and sampled z (stochastic)."""
    model.eval()
    inputs = torch.from_numpy(split.features).to(device)
    with torch.no_grad():
        det_recon, mu, logvar, _ = model(inputs, deterministic=True)
        set_seed(seed)
        stoch_recon, _, _, _ = model(inputs, deterministic=False)

    det_np = det_recon.cpu().numpy()
    stoch_np = stoch_recon.cpu().numpy()
    det_per_img = compute_per_image_mse(split.features, det_np)
    stoch_per_img = compute_per_image_mse(split.features, stoch_np)

    return {
        "deterministic_test_mse": compute_overall_mse(split.features, det_np),
        "deterministic_per_image_stats": summarize_per_image_mse(det_per_img),
        "stochastic_test_mse": compute_overall_mse(split.features, stoch_np),
        "stochastic_per_image_stats": summarize_per_image_mse(stoch_per_img),
        "deterministic_reconstructions": det_np,
        "stochastic_reconstructions": stoch_np,
        "mu": mu.cpu().numpy(),
        "logvar": logvar.cpu().numpy(),
    }


def run_all_vae_experiments(
    bundle: DigitsDatasetBundle,
    dims: tuple[int, ...] = BOTTLENECK_DIMS,
    beta: float = DEFAULT_VAE_BETA,
    verbose: bool = True,
) -> dict[str, Any]:
    """Train and evaluate VAE-2, VAE-8, and VAE-16."""
    histories: dict[int, dict[str, Any]] = {}
    test_results: dict[str, Any] = {}

    for d in dims:
        cfg = VAEConfig(latent_dim=d, beta=beta)
        histories[d] = train_vae(bundle, cfg, verbose=verbose, use_progress_bar=False)
        model, ckpt = load_best_vae_checkpoint(d)
        eval_out = evaluate_vae_on_split(model, bundle.test)

        test_results[str(d)] = {
            "latent_dim": d,
            "beta": beta,
            "parameter_count": int(ckpt["parameter_count"]),
            "best_epoch": int(ckpt["best_epoch"]),
            "best_val_recon_mse": float(ckpt["best_val_recon_mse"]),
            "best_val_kl": float(ckpt["best_val_kl"]),
            "deterministic_test_mse": eval_out["deterministic_test_mse"],
            "deterministic_per_image_stats": eval_out["deterministic_per_image_stats"],
            "stochastic_test_mse": eval_out["stochastic_test_mse"],
            "training_duration_sec": float(ckpt["training_duration_sec"]),
            "checkpoint_size_bytes": (MODELS_DIR / f"vae_{d}d_best.pt").stat().st_size,
        }

    with (METRICS_DIR / "vae_test_results.json").open("w", encoding="utf-8") as f:
        json.dump({"test_count": len(bundle.test.sample_ids), "models": test_results}, f, indent=2)

    return {"histories": histories, "test_results": test_results}


if __name__ == "__main__":
    from src.data import load_and_validate_dataset

    b = load_and_validate_dataset()
    out = run_all_vae_experiments(b, verbose=True)
    for k, v in out["test_results"].items():
        print(
            f"VAE-{k}D | params={v['parameter_count']} | best_ep={v['best_epoch']} | "
            f"det_test_mse={v['deterministic_test_mse']:.6f} | sto_test_mse={v['stochastic_test_mse']:.6f}"
        )
