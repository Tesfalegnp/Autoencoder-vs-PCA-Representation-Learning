"""Evaluation metrics and deterministic sample selection utilities."""

import numpy as np


def compute_overall_mse(
    originals: np.ndarray,
    reconstructions: np.ndarray,
) -> float:
    """Compute Mean Squared Error averaged over all samples and all 64 pixels."""
    if originals.shape != reconstructions.shape:
        raise ValueError(
            f"Shape mismatch: originals {originals.shape} vs reconstructions {reconstructions.shape}"
        )
    return float(np.mean((originals - reconstructions) ** 2))


def compute_per_image_mse(
    originals: np.ndarray,
    reconstructions: np.ndarray,
) -> np.ndarray:
    """Compute Mean Squared Error for each individual image across its 64 pixels."""
    if originals.shape != reconstructions.shape:
        raise ValueError(
            f"Shape mismatch: originals {originals.shape} vs reconstructions {reconstructions.shape}"
        )
    return np.mean((originals - reconstructions) ** 2, axis=1)


def summarize_per_image_mse(per_image_mse: np.ndarray) -> dict[str, float]:
    """Return summary statistics (mean, median, std, min, max) for per-image MSE."""
    return {
        "mean": float(np.mean(per_image_mse)),
        "median": float(np.median(per_image_mse)),
        "std": float(np.std(per_image_mse)),
        "min": float(np.min(per_image_mse)),
        "max": float(np.max(per_image_mse)),
    }


def select_smallest_sample_ids(sample_ids: np.ndarray, k: int = 2) -> list[int]:
    """Return the k smallest sample_ids in ascending order."""
    sorted_ids = np.sort(sample_ids)
    return [int(x) for x in sorted_ids[:k]]


def select_highest_error_sample_ids(
    sample_ids: np.ndarray,
    per_image_mse: np.ndarray,
    k: int = 2,
) -> list[int]:
    """Return the k sample_ids with the highest per-image MSE (descending)."""
    if len(sample_ids) != len(per_image_mse):
        raise ValueError("sample_ids and per_image_mse must have the same length.")
    # Stable sort descending by MSE; break ties by smaller sample_id
    order = np.lexsort((sample_ids, -per_image_mse))
    return [int(sample_ids[idx]) for idx in order[:k]]
