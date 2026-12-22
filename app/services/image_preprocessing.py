"""Image preprocessing and dataset sample loading for Streamlit inference."""

from typing import BinaryIO

import numpy as np
from PIL import Image, UnidentifiedImageError
import torch

from src.config import DATA_PATH, IMAGE_SHAPE
from src.data import DigitsDatasetBundle, load_and_validate_dataset


def preprocess_pil_image(
    image: Image.Image,
    invert: bool = False,
) -> tuple[np.ndarray, np.ndarray, torch.Tensor]:
    """Convert an arbitrary PIL image into an 8x8 grayscale vector in [0, 1].

    Steps:
        1. Convert to 8-bit grayscale ('L').
        2. Resize to 8x8 pixels.
        3. Normalize [0, 255] -> [0.0, 1.0] float32 (optionally invert 1.0 - x).
        4. Flatten in row-major order to [64] and build tensor [1, 64].
    """
    if image is None:
        raise ValueError("No image provided.")

    gray = image.convert("L")
    resized = gray.resize(IMAGE_SHAPE, Image.Resampling.BILINEAR)
    arr_8x8 = np.asarray(resized, dtype=np.float32) / np.float32(255.0)

    if invert:
        arr_8x8 = np.float32(1.0) - arr_8x8

    arr_8x8 = np.clip(arr_8x8, 0.0, 1.0).astype(np.float32)
    vec_64 = arr_8x8.reshape(-1)
    tensor_1x64 = torch.from_numpy(vec_64).unsqueeze(0)
    return arr_8x8, vec_64, tensor_1x64


def load_uploaded_image(file_obj: BinaryIO) -> Image.Image:
    """Safely open an uploaded PNG/JPG file with PIL."""
    try:
        img = Image.open(file_obj)
        img.load()
        return img
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ValueError(f"Invalid or corrupted image file: {exc}") from exc


def get_dataset_bundle() -> DigitsDatasetBundle:
    """Load the authoritative validated dataset bundle."""
    return load_and_validate_dataset(DATA_PATH)
