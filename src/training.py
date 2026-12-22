"""PyTorch training loop, validation evaluation, and checkpoint selection."""

from dataclasses import asdict
import json
from pathlib import Path
import time
from typing import Any

import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from src.config import (
    CHECKPOINTS_DIR,
    ExperimentConfig,
    HISTORIES_DIR,
    MODELS_DIR,
    ensure_output_dirs,
)
from src.data import DigitsDatasetBundle, build_dataloaders
from src.model import DigitAutoencoder, count_parameters
from src.reproducibility import set_seed


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: str = "cpu",
) -> float:
    """Run one training epoch and return sample-weighted mean MSE."""
    model.train()
    total_weighted_loss = 0.0
    total_samples = 0

    for (inputs,) in loader:
        inputs = inputs.to(device)
        batch_size = inputs.size(0)

        optimizer.zero_grad()
        reconstruction = model(inputs)
        loss = criterion(reconstruction, inputs)
        loss.backward()
        optimizer.step()

        total_weighted_loss += float(loss.item()) * batch_size
        total_samples += batch_size

    return total_weighted_loss / total_samples


def evaluate_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: str = "cpu",
) -> float:
    """Evaluate model without gradient updates and return sample-weighted mean MSE."""
    model.eval()
    total_weighted_loss = 0.0
    total_samples = 0

    with torch.no_grad():
        for (inputs,) in loader:
            inputs = inputs.to(device)
            batch_size = inputs.size(0)

            reconstruction = model(inputs)
            loss = criterion(reconstruction, inputs)

            total_weighted_loss += float(loss.item()) * batch_size
            total_samples += batch_size

    return total_weighted_loss / total_samples


def train_autoencoder(
    bundle: DigitsDatasetBundle,
    config: ExperimentConfig,
    checkpoints_dir: Path = CHECKPOINTS_DIR,
    histories_dir: Path = HISTORIES_DIR,
    models_dir: Path | None = None,
    verbose: bool = False,
    use_progress_bar: bool = False,
) -> dict[str, Any]:
    """Train a DigitAutoencoder from scratch and save both best and last checkpoints.

    Tie-breaking rule: strict '<' ensures that if two epochs achieve identical
    minimum validation loss, the earliest epoch is preserved.
    """
    ensure_output_dirs()
    if models_dir is None:
        models_dir = MODELS_DIR if checkpoints_dir == CHECKPOINTS_DIR else checkpoints_dir.parent / "models"
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    histories_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    # Reset random state before each independent model run
    set_seed(config.seed)
    loaders = build_dataloaders(
        bundle=bundle,
        batch_size=config.batch_size,
        seed=config.seed,
    )

    model = DigitAutoencoder(
        latent_dim=config.latent_dim,
        input_dim=config.input_dim,
        hidden_dim=config.hidden_dim,
    ).to(config.device)

    param_info = count_parameters(model)
    criterion = nn.MSELoss(reduction="mean")
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)

    if verbose:
        print("=" * 60)
        print(f"TRAINING AUTOENCODER: LATENT DIMENSION = {config.latent_dim}")
        print("=" * 60)
        print(f"Model: Autoencoder-{config.latent_dim}D")
        print(f"Device: {config.device.upper()}")
        print(f"Epochs: {config.epochs}")
        print(f"Batch size: {config.batch_size}")
        print("Optimizer: Adam")
        print(f"Learning rate: {config.learning_rate}")
        print("Loss function: MSE")
        print(f"Trainable parameters: {param_info['total_parameters']:,}\n")

    history_epochs: list[int] = []
    train_losses: list[float] = []
    val_losses: list[float] = []

    best_val_loss = float("inf")
    best_epoch = -1
    best_state_dict: dict[str, torch.Tensor] | None = None

    t_start = time.perf_counter()
    epoch_iter = range(1, config.epochs + 1)
    if use_progress_bar:
        epoch_iter = tqdm(
            epoch_iter,
            desc=f"Autoencoder-{config.latent_dim}D",
            leave=True,
        )

    for epoch in epoch_iter:
        train_mse = train_one_epoch(
            model=model,
            loader=loaders["train"],
            criterion=criterion,
            optimizer=optimizer,
            device=config.device,
        )
        val_mse = evaluate_epoch(
            model=model,
            loader=loaders["validation"],
            criterion=criterion,
            device=config.device,
        )

        history_epochs.append(epoch)
        train_losses.append(train_mse)
        val_losses.append(val_mse)

        # Strict '<' selects the earliest epoch on exact ties
        is_best = val_mse < best_val_loss
        if is_best:
            best_val_loss = val_mse
            best_epoch = epoch
            best_state_dict = {
                k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            }

        if verbose:
            suffix = " | Best checkpoint: Saved" if is_best else ""
            msg = (
                f"Epoch {epoch:02d}/{config.epochs:02d} | "
                f"Train MSE: {train_mse:.6f} | "
                f"Validation MSE: {val_mse:.6f}{suffix}"
            )
            if use_progress_bar:
                tqdm.write(msg)
            else:
                print(msg)

    duration_sec = time.perf_counter() - t_start

    last_state_dict = {
        k: v.detach().cpu().clone() for k, v in model.state_dict().items()
    }

    best_payload = {
        "latent_dim": config.latent_dim,
        "checkpoint_type": "best",
        "best_epoch": best_epoch,
        "best_val_mse": best_val_loss,
        "final_epoch": config.epochs,
        "parameter_count": param_info["total_parameters"],
        "training_duration_sec": duration_sec,
        "config": asdict(config),
        "model_state_dict": best_state_dict,
    }
    last_payload = {
        "latent_dim": config.latent_dim,
        "checkpoint_type": "last",
        "best_epoch": best_epoch,
        "best_val_mse": best_val_loss,
        "final_epoch": config.epochs,
        "final_train_mse": train_losses[-1],
        "final_val_mse": val_losses[-1],
        "parameter_count": param_info["total_parameters"],
        "training_duration_sec": duration_sec,
        "config": asdict(config),
        "model_state_dict": last_state_dict,
    }

    # Save to outputs/models/ (best & last) and outputs/checkpoints/ (backward-compatible)
    best_model_path = models_dir / f"autoencoder_{config.latent_dim}d_best.pt"
    last_model_path = models_dir / f"autoencoder_{config.latent_dim}d_last.pt"
    ckpt_compat_path = checkpoints_dir / f"autoencoder_z{config.latent_dim}_best.pt"

    torch.save(best_payload, best_model_path)
    torch.save(last_payload, last_model_path)
    torch.save(best_payload, ckpt_compat_path)

    if verbose:
        print(f"\nTraining completed: Autoencoder-{config.latent_dim}D")
        print(f"Best epoch: {best_epoch}")
        print(f"Best validation MSE: {best_val_loss:.6f}")
        print(f"Final epoch: {config.epochs}/{config.epochs}")
        print(f"Last checkpoint: Saved ({last_model_path.name})")
        print(f"Best checkpoint: Saved ({best_model_path.name})")
        print(f"Training duration: {duration_sec:.2f}s\n")

    history_payload: dict[str, Any] = {
        "latent_dim": config.latent_dim,
        "epochs": history_epochs,
        "train_mse": train_losses,
        "val_mse": val_losses,
        "best_epoch": best_epoch,
        "best_val_mse": best_val_loss,
        "final_train_mse": train_losses[-1],
        "final_val_mse": val_losses[-1],
        "training_duration_sec": duration_sec,
        "parameter_count": param_info["total_parameters"],
        "per_tensor_parameters": param_info["per_tensor"],
        "best_checkpoint_path": str(best_model_path),
        "last_checkpoint_path": str(last_model_path),
        "checkpoint_path": str(ckpt_compat_path),
        "config": asdict(config),
    }

    history_path = histories_dir / f"history_z{config.latent_dim}.json"
    with history_path.open("w", encoding="utf-8") as f:
        json.dump(history_payload, f, indent=2)

    return history_payload
