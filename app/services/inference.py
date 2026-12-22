"""Inference routines for Autoencoder, PCA, and VAE (deterministic & stochastic)."""

from typing import Any

import numpy as np
import torch

from src.config import DEVICE, IMAGE_SHAPE
from src.metrics import compute_overall_mse
from src.model import DigitAutoencoder
from src.reproducibility import set_seed
from src.vae import DigitVAE


def run_autoencoder_inference(
    model: DigitAutoencoder,
    vec_64: np.ndarray,
    device: str = DEVICE,
) -> dict[str, Any]:
    """Encode and decode a single 64-D vector using a trained Autoencoder."""
    x = torch.from_numpy(vec_64.astype(np.float32)).unsqueeze(0).to(device)
    model.eval()
    with torch.no_grad():
        z = model.encode(x)
        recon = model.decode(z)
    recon_np = recon.squeeze(0).cpu().numpy()
    mse = compute_overall_mse(vec_64.reshape(1, 64), recon_np.reshape(1, 64))
    return {
        "method": "Autoencoder",
        "reconstruction_64": recon_np,
        "reconstruction_8x8": recon_np.reshape(IMAGE_SHAPE),
        "latent": z.squeeze(0).cpu().numpy(),
        "mse": mse,
    }


def run_pca_inference(
    pca_params: dict[str, np.ndarray],
    vec_64: np.ndarray,
) -> dict[str, Any]:
    """Project and inverse-project a single 64-D vector using fitted PCA parameters."""
    mean = pca_params["mean"]
    components = pca_params["components"]
    centered = vec_64.astype(np.float32) - mean
    z = centered @ components.T
    raw_recon = z @ components + mean
    mse = compute_overall_mse(vec_64.reshape(1, 64), raw_recon.reshape(1, 64))
    clipped = np.clip(raw_recon, 0.0, 1.0)
    return {
        "method": "PCA",
        "reconstruction_64": clipped,
        "raw_reconstruction_64": raw_recon,
        "reconstruction_8x8": clipped.reshape(IMAGE_SHAPE),
        "latent": z,
        "mse": mse,
        "explained_variance_ratio": float(np.sum(pca_params["explained_variance_ratio"])),
    }


def run_vae_inference(
    model: DigitVAE,
    vec_64: np.ndarray,
    deterministic: bool = True,
    seed: int = 42,
    device: str = DEVICE,
) -> dict[str, Any]:
    """Reconstruct a single 64-D vector using VAE posterior mean or sampled latent z."""
    x = torch.from_numpy(vec_64.astype(np.float32)).unsqueeze(0).to(device)
    model.eval()
    if not deterministic:
        set_seed(seed, deterministic=False)
    with torch.no_grad():
        recon, mu, logvar, z = model(x, deterministic=deterministic)

    recon_np = recon.squeeze(0).cpu().numpy()
    mse = compute_overall_mse(vec_64.reshape(1, 64), recon_np.reshape(1, 64))
    mode_label = "Posterior Mean (mu)" if deterministic else f"Stochastic Sample (seed={seed})"
    return {
        "method": "VAE",
        "mode_label": mode_label,
        "reconstruction_64": recon_np,
        "reconstruction_8x8": recon_np.reshape(IMAGE_SHAPE),
        "mu": mu.squeeze(0).cpu().numpy(),
        "logvar": logvar.squeeze(0).cpu().numpy(),
        "latent": z.squeeze(0).cpu().numpy(),
        "mse": mse,
    }


def sample_vae_prior(
    model: DigitVAE,
    n_samples: int = 8,
    seed: int = 42,
    device: str = DEVICE,
) -> np.ndarray:
    """Sample latent vectors z ~ N(0, I) and decode into 8x8 images."""
    set_seed(seed, deterministic=False)
    model.eval()
    with torch.no_grad():
        z = torch.randn(n_samples, model.latent_dim, device=device)
        decoded = model.decode(z).cpu().numpy()
    return decoded.reshape(n_samples, *IMAGE_SHAPE)
