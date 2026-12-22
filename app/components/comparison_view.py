"""Sample gallery and stochastic VAE prior generation component."""

import numpy as np
import streamlit as st

from app.components.reconstruction_view import _cached_ae, _cached_pca, _cached_vae
from app.services.inference import (
    run_autoencoder_inference,
    run_pca_inference,
    run_vae_inference,
    sample_vae_prior,
)
from app.services.visualization import render_comparison_figure, render_prior_samples_figure
from src.config import IMAGE_SHAPE


def render_comparison_and_generation_panel(bundle: object) -> None:
    """Render test gallery comparison and VAE prior latent sampling."""
    st.subheader("3. Held-Out Test Gallery & VAE Latent Sampling")

    with st.expander("Test Set Gallery: Quick Compare Across All 3 Methods", expanded=True):
        gallery_ids = [5, 13, 1572, 732] + bundle.test.sample_ids[:8].tolist()
        gallery_ids = list(dict.fromkeys(gallery_ids))
        col_g1, col_g2 = st.columns(2)
        with col_g1:
            g_id = st.selectbox("Select Test Image ID", options=gallery_ids, index=0, key="gallery_sid")
        with col_g2:
            g_dim = st.selectbox("Representation Dimension", options=[2, 8, 16], index=1, key="gallery_dim")

        test_ids = bundle.test.sample_ids.tolist()
        idx = test_ids.index(g_id)
        vec_64 = bundle.test.features[idx]
        arr_8x8 = vec_64.reshape(IMAGE_SHAPE)

        try:
            ae_m, _ = _cached_ae(g_dim)
            pca_p = _cached_pca(g_dim)
            vae_m, _ = _cached_vae(g_dim)
            r_ae = run_autoencoder_inference(ae_m, vec_64)
            r_ae["label"] = f"AE-{g_dim}D"
            r_pca = run_pca_inference(pca_p, vec_64)
            r_pca["label"] = f"PCA-{g_dim}"
            r_vae = run_vae_inference(vae_m, vec_64, deterministic=True)
            r_vae["label"] = f"VAE-{g_dim}D (mu)"
            st.pyplot(render_comparison_figure(arr_8x8, [r_ae, r_pca, r_vae]), use_container_width=True)
        except FileNotFoundError as exc:
            st.error(str(exc))

    with st.expander("VAE Generative Demo: Sample z ~ N(0, I) -> Decoder", expanded=False):
        st.caption(
            "Unlike a standard Autoencoder or PCA, a VAE regularizes its latent space toward a "
            "standard normal distribution N(0, I). Note: generated samples are stochastic and are "
            "not guaranteed to look like crisp valid digits."
        )
        sc1, sc2, sc3 = st.columns(3)
        with sc1:
            s_dim = st.selectbox("VAE Latent Dimension", options=[2, 8, 16], index=1, key="prior_dim")
        with sc2:
            n_samp = st.slider("Number of samples", min_value=2, max_value=10, value=6)
        with sc3:
            p_seed = st.number_input("Sampling seed", min_value=0, max_value=9999, value=42, key="prior_seed")

        try:
            vae_m, _ = _cached_vae(s_dim)
            samples = sample_vae_prior(vae_m, n_samples=int(n_samp), seed=int(p_seed))
            st.pyplot(render_prior_samples_figure(samples), use_container_width=True)
        except FileNotFoundError as exc:
            st.error(str(exc))
