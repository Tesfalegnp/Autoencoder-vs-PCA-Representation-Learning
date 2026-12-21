"""Automated tests for dataset loading, validation, and preprocessing."""

import numpy as np

from src.config import BATCH_SIZE, DATA_PATH, EXPECTED_SPLITS, INPUT_DIM
from src.data import build_dataloaders, load_and_validate_dataset


def test_dataset_counts_and_splits() -> None:
    bundle = load_and_validate_dataset(DATA_PATH)
    assert bundle.summary["total_samples"] == 1797
    assert bundle.summary["missing_values"] == 0
    assert bundle.summary["duplicate_sample_ids"] == 0
    assert len(bundle.train.sample_ids) == EXPECTED_SPLITS["train"]
    assert len(bundle.validation.sample_ids) == EXPECTED_SPLITS["validation"]
    assert len(bundle.test.sample_ids) == EXPECTED_SPLITS["test"]


def test_pixel_normalization_and_shapes() -> None:
    bundle = load_and_validate_dataset(DATA_PATH)
    for split in (bundle.train, bundle.validation, bundle.test):
        assert split.features.dtype == np.float32
        assert split.features.shape[1] == INPUT_DIM
        assert split.features.min() >= 0.0
        assert split.features.max() <= 1.0
        np.testing.assert_allclose(
            split.features,
            split.raw_pixels.astype(np.float32) / 16.0,
            atol=1e-7,
        )


def test_dataloaders_exclude_metadata() -> None:
    bundle = load_and_validate_dataset(DATA_PATH)
    loaders = build_dataloaders(bundle, batch_size=BATCH_SIZE, seed=42)
    batch = next(iter(loaders["train"]))
    assert len(batch) == 1
    assert batch[0].shape == (BATCH_SIZE, INPUT_DIM)
