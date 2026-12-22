"""Centralized, frozen experimental configuration for the autoencoder project."""

from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DATA_PATH: Path = PROJECT_ROOT / "data" / "digits_autoencoder.csv"

OUTPUTS_DIR: Path = PROJECT_ROOT / "outputs"
CHECKPOINTS_DIR: Path = OUTPUTS_DIR / "checkpoints"
MODELS_DIR: Path = OUTPUTS_DIR / "models"
OUTPUT_DATA_DIR: Path = OUTPUTS_DIR / "data"
METRICS_DIR: Path = OUTPUTS_DIR / "metrics"
HISTORIES_DIR: Path = OUTPUTS_DIR / "histories"
FIGURES_DIR: Path = OUTPUTS_DIR / "figures"
LOGS_DIR: Path = OUTPUTS_DIR / "logs"

RANDOM_SEED: int = 42
EPOCHS: int = 30
BATCH_SIZE: int = 64
LEARNING_RATE: float = 0.001
BOTTLENECK_DIMS: tuple[int, ...] = (2, 8, 16)

INPUT_DIM: int = 64
HIDDEN_DIM: int = 32
IMAGE_SHAPE: tuple[int, int] = (8, 8)
PIXEL_MIN: int = 0
PIXEL_MAX: int = 16
PIXEL_SCALE: float = 16.0
DEVICE: str = "cpu"
VAE_BETA: float = 0.001

EXPECTED_SPLITS: dict[str, int] = {
    "train": 1257,
    "validation": 270,
    "test": 270,
}
EXPECTED_TOTAL_SAMPLES: int = 1797


@dataclass(frozen=True)
class ExperimentConfig:
    """Immutable configuration for an autoencoder training run."""

    latent_dim: int
    epochs: int = EPOCHS
    batch_size: int = BATCH_SIZE
    learning_rate: float = LEARNING_RATE
    seed: int = RANDOM_SEED
    input_dim: int = INPUT_DIM
    hidden_dim: int = HIDDEN_DIM
    device: str = DEVICE


def ensure_output_dirs() -> None:
    """Create all output directories if they do not already exist."""
    for directory in (
        OUTPUTS_DIR,
        CHECKPOINTS_DIR,
        MODELS_DIR,
        OUTPUT_DATA_DIR,
        METRICS_DIR,
        HISTORIES_DIR,
        FIGURES_DIR,
        LOGS_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)
