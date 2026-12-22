"""Held-out test evaluation and checkpoint loading."""

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from src.config import (
    BOTTLENECK_DIMS,
    CHECKPOINTS_DIR,
    DEVICE,
    METRICS_DIR,
    MODELS_DIR,
    ensure_output_dirs,
)
from src.data import DatasetSplit, DigitsDatasetBundle
from src.metrics import (
    compute_overall_mse,
    compute_per_image_mse,
    select_highest_error_sample_ids,
    select_smallest_sample_ids,
    summarize_per_image_mse,
)
from src.model import DigitAutoencoder, count_parameters


def load_best_checkpoint(
    latent_dim: int,
    checkpoints_dir: Path = CHECKPOINTS_DIR,
    device: str = DEVICE,
) -> tuple[DigitAutoencoder, dict[str, Any]]:
    """Load the saved best-validation-loss checkpoint for a given latent dimension."""
    canonical_path = MODELS_DIR / f"autoencoder_{latent_dim}d_best.pt"
    compat_path = checkpoints_dir / f"autoencoder_z{latent_dim}_best.pt"
    ckpt_path = compat_path if checkpoints_dir != CHECKPOINTS_DIR or not canonical_path.exists() else canonical_path
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    payload = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = DigitAutoencoder(latent_dim=latent_dim).to(device)
    model.load_state_dict(payload["model_state_dict"])
    model.eval()
    return model, payload


def reconstruct_split(
    model: DigitAutoencoder,
    split: DatasetSplit,
    device: str = DEVICE,
) -> tuple[np.ndarray, np.ndarray]:
    """Run forward pass on a split without gradients; return (reconstructions, latents)."""
    model.eval()
    inputs = torch.from_numpy(split.features).to(device)
    with torch.no_grad():
        latents = model.encode(inputs)
        reconstructions = model.decode(latents)
    return reconstructions.cpu().numpy(), latents.cpu().numpy()


def evaluate_all_models(
    bundle: DigitsDatasetBundle,
    latent_dims: tuple[int, ...] = BOTTLENECK_DIMS,
    checkpoints_dir: Path = CHECKPOINTS_DIR,
    metrics_dir: Path = METRICS_DIR,
    device: str = DEVICE,
) -> dict[str, Any]:
    """Evaluate all trained checkpoints on the held-out test split and save metrics."""
    ensure_output_dirs()
    metrics_dir.mkdir(parents=True, exist_ok=True)

    test_split = bundle.test
    originals = test_split.features

    models_summary: dict[str, Any] = {}
    reconstructions_by_dim: dict[int, np.ndarray] = {}
    per_image_mse_by_dim: dict[int, np.ndarray] = {}

    for dim in latent_dims:
        model, ckpt_meta = load_best_checkpoint(
            latent_dim=dim,
            checkpoints_dir=checkpoints_dir,
            device=device,
        )
        recons, _ = reconstruct_split(model, test_split, device=device)
        overall_mse = compute_overall_mse(originals, recons)
        per_image = compute_per_image_mse(originals, recons)
        stats = summarize_per_image_mse(per_image)
        param_info = count_parameters(model)

        reconstructions_by_dim[dim] = recons
        per_image_mse_by_dim[dim] = per_image

        models_summary[str(dim)] = {
            "latent_dim": dim,
            "parameter_count": param_info["total_parameters"],
            "best_epoch": int(ckpt_meta["best_epoch"]),
            "best_val_mse": float(ckpt_meta["best_val_mse"]),
            "test_mse": overall_mse,
            "per_image_mse_stats": stats,
            "checkpoint_path": str(checkpoints_dir / f"autoencoder_z{dim}_best.pt"),
        }

    smallest_ids = select_smallest_sample_ids(test_split.sample_ids, k=2)
    if 2 not in per_image_mse_by_dim:
        raise ValueError("2D model is required to identify the two worst failure IDs.")
    worst_2d_ids = select_highest_error_sample_ids(
        test_split.sample_ids,
        per_image_mse_by_dim[2],
        k=2,
    )

    id_to_idx = {int(sid): idx for idx, sid in enumerate(test_split.sample_ids)}
    reference_cases = []
    for sid in smallest_ids:
        idx = id_to_idx[sid]
        reference_cases.append(
            {
                "sample_id": sid,
                "per_image_mse": {
                    str(dim): float(per_image_mse_by_dim[dim][idx])
                    for dim in latent_dims
                },
            }
        )

    failure_cases = []
    for sid in worst_2d_ids:
        idx = id_to_idx[sid]
        failure_cases.append(
            {
                "sample_id": sid,
                "per_image_mse": {
                    str(dim): float(per_image_mse_by_dim[dim][idx])
                    for dim in latent_dims
                },
            }
        )

    results = {
        "test_count": len(test_split.sample_ids),
        "models": models_summary,
        "fixed_reference_sample_ids": smallest_ids,
        "fixed_reference_cases": reference_cases,
        "worst_2d_sample_ids": worst_2d_ids,
        "failure_cases": failure_cases,
    }

    output_path = metrics_dir / "official_test_results.json"
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    return {
        "summary": results,
        "reconstructions_by_dim": reconstructions_by_dim,
        "per_image_mse_by_dim": per_image_mse_by_dim,
    }
