"""Automated tests for training updates, validation isolation, checkpointing, and reproducibility."""

from pathlib import Path

import torch
from torch import nn

from src.config import DATA_PATH, ExperimentConfig
from src.data import build_dataloaders, load_and_validate_dataset
from src.evaluation import load_best_checkpoint
from src.model import DigitAutoencoder
from src.reproducibility import set_seed
from src.training import evaluate_epoch, train_autoencoder, train_one_epoch


def test_training_updates_and_validation_does_not() -> None:
    bundle = load_and_validate_dataset(DATA_PATH)
    loaders = build_dataloaders(bundle, batch_size=64, seed=42)
    set_seed(42)

    model = DigitAutoencoder(latent_dim=2)
    criterion = nn.MSELoss(reduction="mean")
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    initial_weights = {k: v.clone() for k, v in model.state_dict().items()}
    train_loss = train_one_epoch(model, loaders["train"], criterion, optimizer)
    assert torch.isfinite(torch.tensor(train_loss))

    changed = any(
        not torch.equal(initial_weights[k], v)
        for k, v in model.state_dict().items()
    )
    assert changed, "Training epoch must update model parameters."

    after_train_weights = {k: v.clone() for k, v in model.state_dict().items()}
    val_loss = evaluate_epoch(model, loaders["validation"], criterion)
    assert torch.isfinite(torch.tensor(val_loss))

    for k, v in model.state_dict().items():
        assert torch.equal(after_train_weights[k], v), "Validation must not modify parameters."


def test_checkpoint_selection_and_reproducibility(tmp_path: Path) -> None:
    bundle = load_and_validate_dataset(DATA_PATH)
    cfg = ExperimentConfig(latent_dim=2, epochs=3, batch_size=64, learning_rate=0.001, seed=42)

    ckpt_dir_a = tmp_path / "run_a" / "checkpoints"
    hist_dir_a = tmp_path / "run_a" / "histories"
    mod_dir_a = tmp_path / "run_a" / "models"
    hist_a = train_autoencoder(bundle, cfg, checkpoints_dir=ckpt_dir_a, histories_dir=hist_dir_a, models_dir=mod_dir_a)

    ckpt_dir_b = tmp_path / "run_b" / "checkpoints"
    hist_dir_b = tmp_path / "run_b" / "histories"
    mod_dir_b = tmp_path / "run_b" / "models"
    hist_b = train_autoencoder(bundle, cfg, checkpoints_dir=ckpt_dir_b, histories_dir=hist_dir_b, models_dir=mod_dir_b)

    assert hist_a["train_mse"] == hist_b["train_mse"]
    assert hist_a["val_mse"] == hist_b["val_mse"]
    assert hist_a["best_epoch"] == hist_b["best_epoch"]

    # Verify earliest-epoch tie rule in history
    min_val = min(hist_a["val_mse"])
    expected_best_epoch = hist_a["val_mse"].index(min_val) + 1
    assert hist_a["best_epoch"] == expected_best_epoch

    loaded_model, payload = load_best_checkpoint(latent_dim=2, checkpoints_dir=ckpt_dir_a)
    assert payload["best_epoch"] == expected_best_epoch
    assert isinstance(loaded_model, DigitAutoencoder)
