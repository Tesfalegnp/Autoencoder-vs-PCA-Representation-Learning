"""Automated tests for DigitAutoencoder architecture, shapes, and parameter counts."""

import pytest
import torch

from src.model import DigitAutoencoder, count_parameters


@pytest.mark.parametrize(
    "latent_dim,expected_params",
    [
        (2, 4354),
        (8, 4744),
        (16, 5264),
    ],
)
def test_parameter_counts_and_shapes(latent_dim: int, expected_params: int) -> None:
    model = DigitAutoencoder(latent_dim=latent_dim)
    info = count_parameters(model)
    assert info["total_parameters"] == expected_params
    assert info["trainable_parameters"] == expected_params

    x = torch.rand(64, 64, dtype=torch.float32)
    z = model.encode(x)
    recon = model.decode(z)
    out = model(x)

    assert z.shape == (64, latent_dim)
    assert recon.shape == (64, 64)
    assert out.shape == (64, 64)
    assert torch.isfinite(out).all()
    assert out.min().item() >= 0.0
    assert out.max().item() <= 1.0
