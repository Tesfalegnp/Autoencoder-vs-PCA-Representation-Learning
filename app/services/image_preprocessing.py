"""Image preprocessing and dataset sample loading for Streamlit inference."""

from typing import BinaryIO

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
import torch

from src.config import DATA_PATH, IMAGE_SHAPE
from src.data import DigitsDatasetBundle, load_and_validate_dataset


def preprocess_pil_image(
    image: Image.Image,
    invert: bool = False,
) -> tuple[np.ndarray, np.ndarray, torch.Tensor]:
    """Convert an arbitrary PIL image into a centered 8x8 grayscale vector.

    The uploaded image is inverted when needed, foreground-cropped, resized with
    its aspect ratio preserved, centered on the 8x8 canvas, and normalized to
    [0, 1]. This better matches the 8x8 digit distribution used for training.
    """
    if image is None:
        raise ValueError("No image provided.")

    gray = image.convert("L")
    arr = np.asarray(gray, dtype=np.float32) / np.float32(255.0)

    if invert:
        arr = np.float32(1.0) - arr

    arr = np.clip(arr, 0.0, 1.0).astype(np.float32)

    # Crop only meaningful foreground pixels. A small threshold avoids keeping
    # near-black/near-white compression noise as the bounding box.
    foreground = arr >= np.float32(0.08)
    if np.any(foreground):
        ys, xs = np.where(foreground)
        y1, y2 = int(ys.min()), int(ys.max()) + 1
        x1, x2 = int(xs.min()), int(xs.max()) + 1

        if y2 > y1 and x2 > x1:
            cropped = arr[y1:y2, x1:x2]
            cropped_img = Image.fromarray(
                np.rint(cropped * np.float32(255.0)).astype(np.uint8),
                mode="L",
            )

            # Fit into a 7x7 area and pad evenly to match the centered layout of
            # the digits in the training dataset.
            contained = ImageOps.contain(cropped_img, (7, 7), method=Image.Resampling.LANCZOS)
            canvas = Image.new("L", (8, 8), color=0)
            left = (8 - contained.width) // 2
            top = (8 - contained.height) // 2
            canvas.paste(contained, (left, top))
            arr_8x8 = np.asarray(canvas, dtype=np.float32) / np.float32(255.0)
        else:
            arr_8x8 = np.zeros((8, 8), dtype=np.float32)
    else:
        arr_8x8 = np.zeros((8, 8), dtype=np.float32)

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
