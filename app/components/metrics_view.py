"""Experiment results dashboard reading directly from saved metrics and figures."""

import pandas as pd
import streamlit as st

from app.services.model_loader import load_json_metric, load_training_histories
from src.config import FIGURES_DIR


def render_metrics_dashboard() -> None:
    """Display saved 9-way metrics, training curves, and model comparisons."""
    st.subheader("4. Saved Experiment Metrics & Learning Curves")

    all_cmp = load_json_metric("all_methods_comparison.json")
    if all_cmp is None:
        st.warning(
            "Metrics file `outputs/metrics/all_methods_comparison.json` not found. "
            "Run `.venv/bin/python -m src.compare_all` to generate full metrics."
        )
        return

    rows = []
    for r in all_cmp["comparison"]:
        extra = r.get("extra", {})
        detail = ""
        if r["method"] == "Autoencoder":
            detail = f"Best ep {extra.get('best_epoch')}, Val MSE={extra.get('best_val_mse', 0):.5f}"
        elif r["method"] == "PCA":
            detail = f"Explained Var={extra.get('explained_variance_ratio', 0)*100:.2f}%"
        elif r["method"] == "VAE":
            detail = (
                f"beta={extra.get('beta')}, KL={extra.get('best_val_kl', 0):.2f} nats, "
                f"Stoch MSE={extra.get('stochastic_test_mse', 0):.5f}"
            )

        rows.append({
            "Method": r["method"],
            "Latent Dim": r["latent_dim"],
            "Test MSE": round(r["test_mse"], 6),
            "Parameters": "N/A" if r["parameters"] is None else f"{r['parameters']:,}",
            "Saved Size (B)": f"{r['model_size_bytes']:,}",
            "Train/Fit Time (s)": round(r["training_time_sec"], 3),
            "Infer Batch (ms)": round(r["inference_batch_ms"], 3),
            "Notes": detail,
        })

    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    fig_col1, fig_col2 = st.columns(2)
    with fig_col1:
        p1 = FIGURES_DIR / "all_methods_mse_comparison.png"
        if p1.exists():
            st.image(str(p1), caption="9-Way Held-Out Test MSE Comparison", use_container_width=True)
    with fig_col2:
        p2 = FIGURES_DIR / "learning_curves.png"
        if p2.exists():
            st.image(str(p2), caption="Official Autoencoder Learning Curves (30 Epochs)", use_container_width=True)

    p3 = FIGURES_DIR / "vae_learning_curves.png"
    if p3.exists():
        st.image(str(p3), caption="VAE Learning Curves: Reconstruction MSE & KL Divergence", use_container_width=True)

    histories = load_training_histories()
    if histories["ae"] and histories["vae"]:
        with st.expander("Method Explanation: Linear vs. Nonlinear Deterministic vs. Probabilistic"):
            st.markdown(
                """
- **PCA (Linear Representation Learning):** Finds orthogonal linear axes maximizing variance analytically via SVD. Zero epochs or gradient steps; optimal under linear $L_2$ MSE.
- **Autoencoder (Nonlinear Deterministic):** Compresses via `64 -> 32 (ReLU) -> z_dim -> 32 (ReLU) -> 64 (Sigmoid)` trained over 30 epochs with Adam (`lr=0.001`). Maps each image to a single deterministic point $\\mathbf{z}$.
- **VAE (Probabilistic Representation Learning):** Encodes each input to a distribution $(\\mu, \\log\\sigma^2)$, samples $z = \\mu + \\sigma \\odot \\epsilon$ via the reparameterization trick, and optimizes Reconstruction MSE $+ \\beta \\cdot \\text{KL}(q(z|x) \\| \\mathcal{N}(0, I))$.
"""
            )
