"""Automated tests for MSE metrics and deterministic sample ID selection."""

import numpy as np

from src.metrics import (
    compute_overall_mse,
    compute_per_image_mse,
    select_highest_error_sample_ids,
    select_smallest_sample_ids,
    summarize_per_image_mse,
)


def test_mse_calculations() -> None:
    # Matches PPTX Slide 6 example: [0, 1, 0, 1] vs [0, 0.5, 0.5, 1] -> MSE = 0.125
    originals = np.array([[0.0, 1.0, 0.0, 1.0], [1.0, 1.0, 1.0, 1.0]], dtype=np.float32)
    recons = np.array([[0.0, 0.5, 0.5, 1.0], [1.0, 1.0, 1.0, 1.0]], dtype=np.float32)

    per_img = compute_per_image_mse(originals, recons)
    np.testing.assert_allclose(per_img, np.array([0.125, 0.0], dtype=np.float32), atol=1e-7)

    overall = compute_overall_mse(originals, recons)
    assert abs(overall - 0.0625) < 1e-7

    stats = summarize_per_image_mse(per_img)
    assert abs(stats["mean"] - 0.0625) < 1e-7
    assert abs(stats["min"] - 0.0) < 1e-7
    assert abs(stats["max"] - 0.125) < 1e-7


def test_sample_id_selection() -> None:
    sample_ids = np.array([50, 12, 3, 99, 7])
    per_image_mse = np.array([0.10, 0.45, 0.02, 0.45, 0.25])

    assert select_smallest_sample_ids(sample_ids, k=2) == [3, 7]
    # Tie at 0.45 between ID 12 and ID 99 breaks by smaller sample_id (12 before 99)
    assert select_highest_error_sample_ids(sample_ids, per_image_mse, k=2) == [12, 99]
