"""Image upload and test dataset sample selector component."""

from typing import Any

import numpy as np
from PIL import Image
import streamlit as st

from app.services.image_preprocessing import load_uploaded_image, preprocess_pil_image
from src.config import IMAGE_SHAPE


def render_image_input_panel(bundle: Any) -> dict[str, Any] | None:
    """Render input source controls (dataset sample or PNG/JPG upload)."""
    st.subheader("1. Input Image Selection")
    st.info(
        "This model was trained on 8x8 grayscale digit-like images. Uploads are foreground-cropped, "
        "aspect-preserved, centered, and scaled to 8x8 before inference. Reconstructions are intentionally "
        "lossy; 2D/8D/16D bottlenecks cannot preserve every uploaded detail, and out-of-distribution images "
        "may become blurred or resemble a different digit."
    )

    source_mode = st.radio(
        "Choose input source",
        options=["Test Dataset Sample (Held-Out)", "Upload PNG / JPG Image"],
        horizontal=True,
    )

    if source_mode == "Test Dataset Sample (Held-Out)":
        test_ids = bundle.test.sample_ids.tolist()
        col1, col2 = st.columns([2, 3])
        with col1:
            selected_id = st.selectbox(
                "Select Test Sample ID (unlabeled)",
                options=test_ids,
                index=0,
            )
            quick_col1, quick_col2 = st.columns(2)
            with quick_col1:
                if st.button("Load Reference ID 5"):
                    selected_id = 5
            with quick_col2:
                if st.button("Load 2D Failure ID 1572"):
                    selected_id = 1572

        idx = test_ids.index(selected_id)
        vec_64 = bundle.test.features[idx]
        arr_8x8 = vec_64.reshape(IMAGE_SHAPE)
        with col2:
            st.caption(
                f"Loaded held-out test sample_id={selected_id} (already normalized to [0, 1], "
                f"shape={vec_64.shape}, dtype={vec_64.dtype}). No class labels exist in the dataset."
            )
        return {
            "source_type": "dataset",
            "label": f"Test Sample ID {selected_id}",
            "original_image": None,
            "arr_8x8": arr_8x8,
            "vec_64": vec_64,
            "inverted": False,
        }

    # Upload mode
    uploaded = st.file_uploader("Upload a digit-like image (PNG, JPG, JPEG)", type=["png", "jpg", "jpeg"])
    invert = st.checkbox(
        "Invert pixel intensities (check if your image has dark ink on a light/white background)",
        value=True,
        help="Training digits use bright strokes (1.0) on a dark background (0.0).",
    )
    st.caption(
        "Preprocessing pipeline: 1) Convert to grayscale -> 2) Invert if selected -> "
        "3) Crop foreground and preserve aspect ratio -> 4) Center in 8x8 -> "
        "5) Flatten row-major to [1, 64] tensor."
    )

    if uploaded is None:
        st.warning("Upload a PNG or JPG image above, or switch to 'Test Dataset Sample' to begin.")
        return None

    try:
        pil_img = load_uploaded_image(uploaded)
        arr_8x8, vec_64, _ = preprocess_pil_image(pil_img, invert=invert)
    except ValueError as exc:
        st.error(f"Could not process uploaded image: {exc}")
        return None

    return {
        "source_type": "upload",
        "label": f"Uploaded: {uploaded.name}",
        "original_image": pil_img,
        "arr_8x8": arr_8x8,
        "vec_64": vec_64,
        "inverted": invert,
    }
