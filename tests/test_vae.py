"""Automated tests for Variational Autoencoder (VAE) architecture, loss, and training."""

from pathlib import Path

import pytest
import torch

from src.config import DATA_PATH
from src.data import build_dataloaders, load_and_validate_dataset
from src.model import count_parameters
from src.reproducibility import set_seed
from src.vae import (
    DigitVAE,
    VAEConfig,
    compute_vae_loss,
    evaluate_vae_epoch,
    load_best_vae_checkpoint,
    train_vae,
    train_vae_one_epoch,
)


@pytest.mark.parametrize("latent_dim,expected_params", [(2, 4420), (8, 5008), (16, 5792)])
def test_vae_shapes_reparameterization_and_params(latent_dim: int, expected_params: int) -> None:
    model = DigitVAE(latent_dim=latent_dim)
    assert count_parameters(model)["total_parameters"] == expected_params

    x = torch.rand(16, 64, dtype=torch.float32)
    mu, logvar = model.encode(x)
    assert mu.shape == (16, latent_dim)
    assert logvar.shape == (16, latent_dim)

    z_sample = model.reparameterize(mu, logvar)
    assert z_sample.shape == (16, latent_dim)

    recon_det, mu_det, _, z_det = model(x, deterministic=True)
    assert torch.equal(z_det, mu_det)
    assert recon_det.shape == (16, 64)
    assert recon_det.min().item() >= 0.0
    assert recon_det.max().item() <= 1.0


def test_vae_loss_and_kl_zero_at_standard_normal() -> None:
    x = torch.rand(8, 64)
    recon = x.clone()
    mu = torch.zeros(8, 4)
    logvar = torch.zeros(8, 4)
    total, rec_loss, kl_loss = compute_vae_loss(recon, x, mu, logvar, beta=0.002)
    assert abs(rec_loss.item()) < 1e-7
    assert abs(kl_loss.item()) < 1e-7
    assert abs(total.item()) < 1e-7

    # Non-zero mu should give positive KL
    total2, _, kl2 = compute_vae_loss(recon, x, torch.ones(8, 4), logvar, beta=0.002)
    assert kl2.item() > 0.0
    assert abs(total2.item() - 0.002 * kl2.item()) < 1e-6


def test_vae_gradient_flow_and_checkpointing(tmp_path: Path) -> None:
    bundle = load_and_validate_dataset(DATA_PATH)
    loaders = build_dataloaders(bundle, batch_size=64, seed=42)
    set_seed(42)

    model = DigitVAE(latent_dim=2)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    before = {k: v.clone() for k, v in model.state_dict().items()}

    tot, rec, kl = train_vae_one_epoch(model, loaders["train"], optimizer, beta=0.002)
    assert tot > 0 and rec > 0 and kl >= 0
    assert any(not torch.equal(before[k], v) for k, v in model.state_dict().items())

    after_train = {k: v.clone() for k, v in model.state_dict().items()}
    evaluate_vae_epoch(model, loaders["validation"], beta=0.002)
    for k, v in model.state_dict().items():
        assert torch.equal(after_train[k], v)

    cfg = VAEConfig(latent_dim=2, epochs=2, beta=0.002)
    hist = train_vae(bundle, cfg, models_dir=tmp_path, histories_dir=tmp_path, verbose=False)
    assert len(hist["epochs"]) == 2
    assert (tmp_path / "vae_2d_best.pt").exists()
    assert (tmp_path / "vae_2d_last.pt").exists()
    loaded, payload = load_best_vae_checkpoint(2, models_dir=tmp_path)
    assert isinstance(loaded, DigitVAE)
    assert payload["latent_dim"] == 2
