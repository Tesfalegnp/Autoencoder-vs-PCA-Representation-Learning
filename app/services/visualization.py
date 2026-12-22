"""Matplotlib visualization helpers for the Streamlit interface."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def render_single_digit_figure(
    img_8x8: np.ndarray,
    title: str,
) -> plt.Figure:
    """Render a single 8x8 grayscale digit image in [0, 1]."""
    fig, ax = plt.subplots(figsize=(2.6, 2.6))
    ax.imshow(img_8x8, cmap="gray", vmin=0.0, vmax=1.0)
    ax.set_title(title, fontsize=10)
    ax.set_xticks([])
    ax.set_yticks([])
    fig.tight_layout()
    return fig


def render_comparison_figure(
    input_8x8: np.ndarray,
    results: list[dict],
) -> plt.Figure:
    """Render side-by-side input, reconstructions, and absolute error maps."""
    n_cols = 1 + len(results)
    fig, axes = plt.subplots(2, n_cols, figsize=(2.8 * n_cols, 5.2))
    if n_cols == 1:
        axes = np.expand_dims(axes, axis=1)

    axes[0, 0].imshow(input_8x8, cmap="gray", vmin=0.0, vmax=1.0)
    axes[0, 0].set_title("8x8 Input", fontsize=10, fontweight="bold")
    axes[0, 0].set_xticks([])
    axes[0, 0].set_yticks([])

    axes[1, 0].text(0.5, 0.5, "Abs Error\n|x - x_hat|", ha="center", va="center", fontsize=9)
    axes[1, 0].axis("off")

    for col, res in enumerate(results, start=1):
        rec = res["reconstruction_8x8"]
        err = np.abs(input_8x8 - rec)
        axes[0, col].imshow(rec, cmap="gray", vmin=0.0, vmax=1.0)
        axes[0, col].set_title(f"{res['label']}\nMSE={res['mse']:.5f}", fontsize=9.5)
        axes[0, col].set_xticks([])
        axes[0, col].set_yticks([])

        axes[1, col].imshow(err, cmap="magma", vmin=0.0, vmax=1.0)
        axes[1, col].set_title(f"max |err|={err.max():.2f}", fontsize=8.5)
        axes[1, col].set_xticks([])
        axes[1, col].set_yticks([])

    fig.tight_layout()
    return fig


def render_prior_samples_figure(samples: np.ndarray) -> plt.Figure:
    """Render a grid of VAE prior-sampled digits z ~ N(0, I)."""
    n = len(samples)
    fig, axes = plt.subplots(1, n, figsize=(1.8 * n, 2.2))
    if n == 1:
        axes = [axes]
    for i, ax in enumerate(axes):
        ax.imshow(samples[i], cmap="gray", vmin=0.0, vmax=1.0)
        ax.set_title(f"Sample {i + 1}", fontsize=8.5)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle("Stochastic VAE Prior Samples (z ~ N(0, I))", fontsize=10.5)
    fig.tight_layout()
    return fig
