"""Dataset loading, schema validation, normalization, and DataLoader creation."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

from src.config import (
    BATCH_SIZE,
    DATA_PATH,
    EXPECTED_SPLITS,
    EXPECTED_TOTAL_SAMPLES,
    INPUT_DIM,
    PIXEL_MAX,
    PIXEL_MIN,
    PIXEL_SCALE,
    RANDOM_SEED,
)
from src.reproducibility import set_seed

PIXEL_COLUMNS: list[str] = [f"pixel_{i:02d}" for i in range(INPUT_DIM)]
EXPECTED_COLUMNS: list[str] = ["sample_id", "split"] + PIXEL_COLUMNS


@dataclass(frozen=True)
class DatasetSplit:
    """Container for a single dataset partition with separated metadata."""

    name: str
    sample_ids: np.ndarray
    features: np.ndarray
    raw_pixels: np.ndarray


@dataclass(frozen=True)
class DigitsDatasetBundle:
    """Validated train, validation, and test splits plus dataset audit summary."""

    train: DatasetSplit
    validation: DatasetSplit
    test: DatasetSplit
    summary: dict[str, Any]


def load_and_validate_dataset(csv_path: Path = DATA_PATH) -> DigitsDatasetBundle:
    """Load digits_autoencoder.csv, verify all constraints, and normalize pixels.

    Pixels are cast to float32 and divided by 16.0 to map [0, 16] -> [0.0, 1.0].
    Metadata (sample_id, split) is kept separate and never passed to the model.
    """
    df = pd.read_csv(csv_path)

    if list(df.columns) != EXPECTED_COLUMNS:
        raise ValueError(
            f"Unexpected columns in {csv_path}. Expected {EXPECTED_COLUMNS[:4]}...{EXPECTED_COLUMNS[-2:]}, "
            f"got {list(df.columns[:4])}...{list(df.columns[-2:])}"
        )

    missing_count = int(df.isna().sum().sum())
    if missing_count != 0:
        raise ValueError(f"Dataset contains {missing_count} missing values.")

    duplicate_ids = int(df["sample_id"].duplicated().sum())
    if duplicate_ids != 0:
        raise ValueError(f"Dataset contains {duplicate_ids} duplicate sample_id values.")

    if len(df) != EXPECTED_TOTAL_SAMPLES:
        raise ValueError(
            f"Expected {EXPECTED_TOTAL_SAMPLES} rows, found {len(df)}."
        )

    split_counts = df["split"].value_counts().to_dict()
    for split_name, expected_count in EXPECTED_SPLITS.items():
        actual_count = int(split_counts.get(split_name, 0))
        if actual_count != expected_count:
            raise ValueError(
                f"Split '{split_name}' expected {expected_count} rows, found {actual_count}."
            )

    raw_all = df[PIXEL_COLUMNS].to_numpy(dtype=np.int64)
    min_val = int(raw_all.min())
    max_val = int(raw_all.max())
    if min_val < PIXEL_MIN or max_val > PIXEL_MAX:
        raise ValueError(
            f"Pixel values out of expected range [{PIXEL_MIN}, {PIXEL_MAX}]: "
            f"found [{min_val}, {max_val}]."
        )

    splits: dict[str, DatasetSplit] = {}
    for split_name in ("train", "validation", "test"):
        sub = df[df["split"] == split_name].reset_index(drop=True)
        sample_ids = sub["sample_id"].to_numpy(dtype=np.int64)
        raw_pixels = sub[PIXEL_COLUMNS].to_numpy(dtype=np.int64)
        features = raw_pixels.astype(np.float32) / np.float32(PIXEL_SCALE)
        splits[split_name] = DatasetSplit(
            name=split_name,
            sample_ids=sample_ids,
            features=features,
            raw_pixels=raw_pixels,
        )

    norm_all = raw_all.astype(np.float32) / np.float32(PIXEL_SCALE)
    summary: dict[str, Any] = {
        "total_samples": int(len(df)),
        "num_columns": int(df.shape[1]),
        "num_pixel_features": INPUT_DIM,
        "split_counts": {k: int(v) for k, v in split_counts.items()},
        "missing_values": missing_count,
        "duplicate_sample_ids": duplicate_ids,
        "raw_pixel_min": min_val,
        "raw_pixel_max": max_val,
        "raw_pixel_mean": float(raw_all.mean()),
        "raw_pixel_std": float(raw_all.std()),
        "normalized_pixel_min": float(norm_all.min()),
        "normalized_pixel_max": float(norm_all.max()),
        "zero_pixel_fraction": float((raw_all == 0).mean()),
    }

    return DigitsDatasetBundle(
        train=splits["train"],
        validation=splits["validation"],
        test=splits["test"],
        summary=summary,
    )


def build_dataloaders(
    bundle: DigitsDatasetBundle,
    batch_size: int = BATCH_SIZE,
    seed: int = RANDOM_SEED,
) -> dict[str, DataLoader]:
    """Build PyTorch DataLoaders for train, validation, and test splits.

    Only the training loader shuffles batches, using a seeded torch.Generator.
    """
    generator = set_seed(seed)

    train_dataset = TensorDataset(torch.from_numpy(bundle.train.features))
    val_dataset = TensorDataset(torch.from_numpy(bundle.validation.features))
    test_dataset = TensorDataset(torch.from_numpy(bundle.test.features))

    return {
        "train": DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            generator=generator,
        ),
        "validation": DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
        ),
        "test": DataLoader(
            test_dataset,
            batch_size=batch_size,
            shuffle=False,
        ),
    }
