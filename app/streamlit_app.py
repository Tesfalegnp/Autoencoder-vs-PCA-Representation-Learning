"""Interactive Streamlit demonstration for Autoencoder vs. PCA vs. VAE."""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st

from app.components.comparison_view import render_comparison_and_generation_panel
from app.components.image_input import render_image_input_panel
from app.components.metrics_view import render_metrics_dashboard
from app.components.reconstruction_view import render_reconstruction_panel
from app.services.image_preprocessing import get_dataset_bundle

st.set_page_config(
    page_title="Autoencoder vs PCA vs VAE | Representation Learning",
    layout="wide",
)


@st.cache_resource
def _cached_bundle():
    return get_dataset_bundle()


def main() -> None:
    st.title("Learning Without Labels: Autoencoder vs. PCA vs. VAE")
    st.markdown(
        "Interactive research demonstration comparing **Linear PCA**, **Nonlinear Deterministic Autoencoders**, "
        "and **Variational Autoencoders (VAE)** across `2D`, `8D`, and `16D` latent representations on $8 \\times 8$ digits."
    )

    with st.sidebar:
        st.header("Research Overview")
        st.markdown(
            "- **Dataset:** 1,797 unlabeled $8 \\times 8$ digits (`1,257` train / `270` val / `270` test)\n"
            "- **Latent Dims:** `2`, `8`, `16`\n"
            "- **Official AE:** `64 -> 32 -> z -> 32 -> 64`, 30 epochs, Adam `0.001`, Seed `42`\n"
            "- **PCA:** Analytical linear SVD fit on train split only\n"
            "- **VAE:** Gaussian posterior $(\\mu, \\log\\sigma^2)$, reparameterization, `MSE + beta*KL`"
        )

    bundle = _cached_bundle()

    tab_demo, tab_gallery, tab_metrics = st.tabs(
        ["Interactive Reconstruction", "Test Gallery & VAE Sampling", "Saved Experiment Results"]
    )

    with tab_demo:
        payload = render_image_input_panel(bundle)
        if payload is not None:
            render_reconstruction_panel(payload)

    with tab_gallery:
        render_comparison_and_generation_panel(bundle)

    with tab_metrics:
        render_metrics_dashboard()


if __name__ == "__main__":
    main()
