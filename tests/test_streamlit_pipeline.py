"""Automated end-to-end smoke tests for the Streamlit preprocessing and inference pipeline."""

import io
from pathlib import Path

import numpy as np
from PIL import Image
import pytest

from app.services.image_preprocessing import (
    get_dataset_bundle,
    load_uploaded_image,
    preprocess_pil_image,
)
from app.services.inference import (
    run_autoencoder_inference,
    run_pca_inference,
    run_vae_inference,
    sample_vae_prior,
)
from app.services.model_loader import (
    load_autoencoder_model,
    load_pca_params,
    load_vae_model,
)


def test_image_preprocessing_and_inversion() -> None:
    # White canvas (255) -> 1.0 normally, 0.0 when inverted
    img = Image.new("RGB", (32, 32), color=(255, 255, 255))
    arr, vec, tensor = preprocess_pil_image(img, invert=False)
    assert arr.shape == (8, 8)
    assert vec.shape == (64,)
    assert tensor.shape == (1, 64)
    assert arr.max() <= 1.0

    arr_inv, _, _ = preprocess_pil_image(img, invert=True)
    assert np.allclose(arr_inv, 0.0)

    # A white canvas with a centered dark rectangle becomes centered bright
    # foreground after inversion and remains centered after 8x8 conversion.
    digit = Image.new("RGB", (40, 40), color=(255, 255, 255))
    from PIL import ImageDraw

    ImageDraw.Draw(digit).rectangle((12, 8, 28, 32), fill=(0, 0, 0))
    centered, _, _ = preprocess_pil_image(digit, invert=True)
    assert centered.shape == (8, 8)
    assert centered[1:7, 2:6].max() > 0.9
    assert centered.sum() > 8.0


def test_invalid_image_and_missing_checkpoint_handling(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        preprocess_pil_image(None)  # type: ignore[arg-type]

    bad_stream = io.BytesIO(b"not-a-valid-image")
    with pytest.raises(ValueError):
        load_uploaded_image(bad_stream)

    with pytest.raises(FileNotFoundError):
        load_autoencoder_model(2, models_dir=tmp_path)
    with pytest.raises(FileNotFoundError):
        load_vae_model(2, models_dir=tmp_path)
    with pytest.raises(FileNotFoundError):
        load_pca_params(2, models_dir=tmp_path)


def test_streamlit_end_to_end_inference_pipeline() -> None:
    bundle = get_dataset_bundle()
    vec_64 = bundle.test.features[0]

    for d in (2, 8, 16):
        ae_m, _ = load_autoencoder_model(d)
        pca_p = load_pca_params(d)
        vae_m, _ = load_vae_model(d)

        r_ae = run_autoencoder_inference(ae_m, vec_64)
        r_pca = run_pca_inference(pca_p, vec_64)
        r_vae_det = run_vae_inference(vae_m, vec_64, deterministic=True)
        r_vae_stoch = run_vae_inference(vae_m, vec_64, deterministic=False, seed=42)

        assert r_ae["reconstruction_8x8"].shape == (8, 8)
        assert r_pca["reconstruction_8x8"].shape == (8, 8)
        assert r_vae_det["reconstruction_8x8"].shape == (8, 8)
        assert r_vae_stoch["reconstruction_8x8"].shape == (8, 8)
        assert r_ae["mse"] >= 0.0
        assert r_pca["mse"] >= 0.0
        assert r_vae_det["mse"] >= 0.0

    vae_8, _ = load_vae_model(8)
    samples = sample_vae_prior(vae_8, n_samples=4, seed=42)
    assert samples.shape == (4, 8, 8)
    assert samples.min() >= 0.0 and samples.max() <= 1.0
