"""Reusable fully connected autoencoder architecture (64 -> 32 -> z_dim -> 32 -> 64)."""

import torch
from torch import nn

from src.config import HIDDEN_DIM, INPUT_DIM


class DigitAutoencoder(nn.Module):
    """Fully connected autoencoder for 8x8 normalized digit vectors.

    Architecture:
        Encoder: Linear(64, 32) -> ReLU -> Linear(32, latent_dim)
        Decoder: Linear(latent_dim, 32) -> ReLU -> Linear(32, 64) -> Sigmoid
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

        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, latent_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, input_dim),
            nn.Sigmoid(),
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Project input batch [N, 64] to latent representation [N, latent_dim]."""
        return self.encoder(x)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Reconstruct normalized pixels [N, 64] in [0, 1] from latent codes [N, latent_dim]."""
        return self.decoder(z)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Encode input x and decode back to reconstructed pixels."""
        z = self.encode(x)
        return self.decode(z)


def count_parameters(model: nn.Module) -> dict[str, object]:
    """Programmatically compute total, trainable, and per-parameter tensor counts."""
    per_tensor: dict[str, int] = {}
    total = 0
    trainable = 0

    for name, param in model.named_parameters():
        num = param.numel()
        per_tensor[name] = num
        total += num
        if param.requires_grad:
            trainable += num

    return {
        "total_parameters": total,
        "trainable_parameters": trainable,
        "per_tensor": per_tensor,
    }
