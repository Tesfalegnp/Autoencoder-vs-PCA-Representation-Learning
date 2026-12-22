"""Cached model, PCA parameter, and experiment metrics loading."""

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from src.config import DEVICE, HISTORIES_DIR, METRICS_DIR, MODELS_DIR
from src.model import DigitAutoencoder
from src.vae import DigitVAE


def load_autoencoder_model(
    latent_dim: int,
    models_dir: Path = MODELS_DIR,
    device: str = DEVICE,
) -> tuple[DigitAutoencoder, dict[str, Any]]:
    """Load a trained Autoencoder best checkpoint from outputs/models/."""
    path = models_dir / f"autoencoder_{latent_dim}d_best.pt"
    if not path.exists():
        raise FileNotFoundError(
            f"Missing Autoencoder checkpoint: {path}. Run `python -m src.compare_all` first."
        )
    payload = torch.load(path, map_location=device, weights_only=False)
    model = DigitAutoencoder(latent_dim=latent_dim).to(device)
    model.load_state_dict(payload["model_state_dict"])
    model.eval()
    return model, payload


def load_vae_model(
    latent_dim: int,
    models_dir: Path = MODELS_DIR,
    device: str = DEVICE,
) -> tuple[DigitVAE, dict[str, Any]]:
    """Load a trained VAE best checkpoint from outputs/models/."""
    path = models_dir / f"vae_{latent_dim}d_best.pt"
    if not path.exists():
        raise FileNotFoundError(
            f"Missing VAE checkpoint: {path}. Run `python -m src.compare_all` first."
        )
    payload = torch.load(path, map_location=device, weights_only=False)
    model = DigitVAE(latent_dim=latent_dim).to(device)
    model.load_state_dict(payload["model_state_dict"])
    model.eval()
    return model, payload


def load_pca_params(
    latent_dim: int,
    models_dir: Path = MODELS_DIR,
) -> dict[str, np.ndarray]:
    """Load saved PCA components, mean, and explained variance ratio."""
    path = models_dir / f"pca_{latent_dim}d_params.npz"
    if not path.exists():
        raise FileNotFoundError(
            f"Missing PCA parameters: {path}. Run `python -m src.compare_all` first."
        )
    data = np.load(path)
    return {
        "components": data["components"].astype(np.float32),
        "mean": data["mean"].astype(np.float32),
        "explained_variance_ratio": data["explained_variance_ratio"].astype(np.float32),
    }


def load_json_metric(filename: str, metrics_dir: Path = METRICS_DIR) -> dict[str, Any] | None:
    """Read a saved JSON metrics file if present, else return None."""
    path = metrics_dir / filename
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_training_histories(histories_dir: Path = HISTORIES_DIR) -> dict[str, dict[int, dict[str, Any]]]:
    """Load saved AE and VAE epoch histories from outputs/histories/."""
    ae_hist: dict[int, dict[str, Any]] = {}
    vae_hist: dict[int, dict[str, Any]] = {}
    for d in (2, 8, 16):
        ae_p = histories_dir / f"history_z{d}.json"
        if ae_p.exists():
            with ae_p.open("r", encoding="utf-8") as f:
                ae_hist[d] = json.load(f)
        vae_p = histories_dir / f"vae_history_z{d}.json"
        if vae_p.exists():
            with vae_p.open("r", encoding="utf-8") as f:
                vae_hist[d] = json.load(f)
    return {"ae": ae_hist, "vae": vae_hist}
