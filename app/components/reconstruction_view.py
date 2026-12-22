"""Reconstruction and latent-space inspection component."""

from typing import Any

import numpy as np
import streamlit as st

from app.services.inference import (
    run_autoencoder_inference,
    run_pca_inference,
    run_vae_inference,
)
from app.services.model_loader import (
    load_autoencoder_model,
    load_pca_params,
    load_vae_model,
)
from app.services.visualization import render_comparison_figure, render_single_digit_figure


@st.cache_resource
def _cached_ae(latent_dim: int):
    return load_autoencoder_model(latent_dim)


@st.cache_resource
def _cached_vae(latent_dim: int):
    return load_vae_model(latent_dim)


@st.cache_resource
def _cached_pca(latent_dim: int):
    return load_pca_params(latent_dim)


def render_reconstruction_panel(input_payload: dict[str, Any]) -> None:
    """Render model controls, preprocessed input preview, and reconstructions."""
    st.subheader("2. Interactive Reconstruction & Method Comparison")

    ctrl1, ctrl2, ctrl3 = st.columns(3)
    with ctrl1:
        latent_dim = st.selectbox("Latent Dimension", options=[2, 8, 16], index=1)
    with ctrl2:
        method_choice = st.selectbox(
            "Method Selection",
            options=["Compare All (AE + PCA + VAE)", "Autoencoder Only", "PCA Only", "VAE Only"],
        )
    with ctrl3:
        vae_mode = st.radio(
            "VAE Inference Mode",
            options=["Posterior Mean (Deterministic)", "Latent Sample (Stochastic)"],
            index=0,
        )
        vae_seed = st.number_input("VAE Sample Seed", min_value=0, max_value=9999, value=42, step=1)

    # Preview original upload + preprocessed 8x8 input
    prev_cols = st.columns(2)
    with prev_cols[0]:
        if input_payload["original_image"] is not None:
            st.image(input_payload["original_image"], caption="Original Uploaded Image", width=180)
        else:
            st.markdown(f"**Selected Input:** `{input_payload['label']}`")
            st.caption("Already in canonical 8x8 grayscale [0, 1] format.")
    with prev_cols[1]:
        fig_in = render_single_digit_figure(
            input_payload["arr_8x8"],
            title=f"Preprocessed 8x8 Input ({'Inverted' if input_payload['inverted'] else 'Standard'})",
        )
        st.pyplot(fig_in, use_container_width=False)

    vec_64 = input_payload["vec_64"]
    results = []
    deterministic_vae = vae_mode.startswith("Posterior Mean")

    try:
        if method_choice in ("Compare All (AE + PCA + VAE)", "Autoencoder Only"):
            ae_model, ae_meta = _cached_ae(latent_dim)
            res = run_autoencoder_inference(ae_model, vec_64)
            res["label"] = f"AE-{latent_dim}D"
            res["meta"] = ae_meta
            results.append(res)

        if method_choice in ("Compare All (AE + PCA + VAE)", "PCA Only"):
            pca_params = _cached_pca(latent_dim)
            res = run_pca_inference(pca_params, vec_64)
            res["label"] = f"PCA-{latent_dim}"
            results.append(res)

        if method_choice in ("Compare All (AE + PCA + VAE)", "VAE Only"):
            vae_model, vae_meta = _cached_vae(latent_dim)
            res = run_vae_inference(
                vae_model, vec_64, deterministic=deterministic_vae, seed=int(vae_seed)
            )
            res["label"] = f"VAE-{latent_dim}D"
            res["meta"] = vae_meta
            results.append(res)
    except FileNotFoundError as exc:
        st.error(str(exc))
        return

    fig_cmp = render_comparison_figure(input_payload["arr_8x8"], results)
    st.pyplot(fig_cmp, use_container_width=True)

    # Quantitative readout & latent coordinates
    metric_cols = st.columns(len(results))
    for col, res in zip(metric_cols, results):
        with col:
            st.metric(label=f"{res['label']} Reconstruction MSE", value=f"{res['mse']:.6f}")
            if res["method"] == "VAE":
                st.caption(f"Mode: `{res['mode_label']}`")
                st.caption(f"mu[:4]: `{np.round(res['mu'][:4], 3).tolist()}`")
            elif res["method"] == "PCA":
                st.caption(f"Explained Var: `{res['explained_variance_ratio']*100:.2f}%`")
                st.caption(f"Projection[:4]: `{np.round(res['latent'][:4], 3).tolist()}`")
            else:
                st.caption(f"Latent z[:4]: `{np.round(res['latent'][:4], 3).tolist()}`")
