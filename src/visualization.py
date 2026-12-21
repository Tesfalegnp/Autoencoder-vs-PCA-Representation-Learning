"""Publication-quality Matplotlib figures for dataset, training, and reconstructions."""

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.config import BOTTLENECK_DIMS, IMAGE_SHAPE
from src.data import DatasetSplit, DigitsDatasetBundle


def plot_sample_digits(
    bundle: DigitsDatasetBundle,
    output_path: Path,
    n_samples: int = 10,
) -> Path:
    """Plot a row of actual normalized 8x8 training digits with their sample IDs."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, n_samples, figsize=(1.5 * n_samples, 2.2))

    for i in range(n_samples):
        img = bundle.train.features[i].reshape(IMAGE_SHAPE)
        sid = int(bundle.train.sample_ids[i])
        ax = axes[i]
        ax.imshow(img, cmap="gray", vmin=0.0, vmax=1.0)
        ax.set_title(f"ID {sid}", fontsize=9)
        ax.axis("off")

    fig.suptitle("Sample Normalized 8x8 Handwritten Digits (Train Split)", fontsize=11, y=1.02)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_learning_curves(
    histories: dict[int, dict[str, Any]],
    output_path: Path,
) -> Path:
    """Plot training and validation MSE vs. epoch for all bottleneck dimensions."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    dims = sorted(histories.keys())
    fig, axes = plt.subplots(1, len(dims), figsize=(5.2 * len(dims), 4.2), sharey=True)
    if len(dims) == 1:
        axes = [axes]

    for ax, dim in zip(axes, dims):
        hist = histories[dim]
        epochs = hist["epochs"]
        train_mse = hist["train_mse"]
        val_mse = hist["val_mse"]
        best_ep = hist["best_epoch"]
        best_val = hist["best_val_mse"]

        ax.plot(epochs, train_mse, label="Train MSE", linewidth=2.0, color="#1f77b4")
        ax.plot(epochs, val_mse, label="Validation MSE", linewidth=2.0, color="#ff7f0e")
        ax.scatter(
            [best_ep],
            [best_val],
            color="#d62728",
            zorder=5,
            s=55,
            label=f"Best Val (ep {best_ep}: {best_val:.5f})",
        )
        ax.axvline(best_ep, color="#d62728", linestyle="--", alpha=0.4, linewidth=1.0)
        ax.set_title(f"Bottleneck = {dim}D ({hist['parameter_count']:,} params)", fontsize=11)
        ax.set_xlabel("Epoch")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8.5, loc="upper right")

    axes[0].set_ylabel("Mean Squared Error (MSE)")
    fig.suptitle("Training and Validation MSE Learning Curves (30 Epochs, Seed 42)", fontsize=12, y=1.02)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_test_mse_by_dimension(
    eval_summary: dict[str, Any],
    output_path: Path,
) -> Path:
    """Bar chart comparing final held-out test MSE across bottleneck dimensions."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    dims = [int(d) for d in sorted(eval_summary["models"].keys(), key=int)]
    mses = [eval_summary["models"][str(d)]["test_mse"] for d in dims]
    params = [eval_summary["models"][str(d)]["parameter_count"] for d in dims]

    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    bars = ax.bar([f"{d}D\n({p:,} params)" for d, p in zip(dims, params)], mses, color=["#4c72b0", "#55a868", "#c44e52"], width=0.55)
    for bar, val in zip(bars, mses):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + 0.0008,
            f"{val:.5f}",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
        )
    ax.set_ylabel("Held-Out Test MSE")
    ax.set_title("Held-Out Test MSE by Bottleneck Dimension (270 Test Images)")
    ax.set_ylim(0, max(mses) * 1.18)
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_reconstruction_grid(
    sample_ids_to_plot: list[int],
    test_split: DatasetSplit,
    reconstructions_by_dim: dict[int, np.ndarray],
    per_image_mse_by_dim: dict[int, np.ndarray],
    title: str,
    output_path: Path,
    dims: tuple[int, ...] = BOTTLENECK_DIMS,
    include_error_maps: bool = True,
) -> Path:
    """Plot original, 2D/8D/16D reconstructions, and optional |error| maps for fixed test IDs.

    All digit images use cmap='gray', vmin=0, vmax=1 as required.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    id_to_idx = {int(sid): i for i, sid in enumerate(test_split.sample_ids)}

    n_rows = len(sample_ids_to_plot) * (2 if include_error_maps else 1)
    n_cols = 1 + len(dims)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(2.6 * n_cols, 2.5 * n_rows))
    if n_rows == 1:
        axes = np.expand_dims(axes, axis=0)

    for case_idx, sid in enumerate(sample_ids_to_plot):
        idx = id_to_idx[sid]
        orig = test_split.features[idx].reshape(IMAGE_SHAPE)
        row_img = case_idx * (2 if include_error_maps else 1)

        ax_orig = axes[row_img, 0]
        ax_orig.imshow(orig, cmap="gray", vmin=0.0, vmax=1.0)
        ax_orig.set_title(f"Original (ID {sid})", fontsize=9.5, fontweight="bold")
        ax_orig.axis("off")

        for col_offset, dim in enumerate(dims, start=1):
            recon = reconstructions_by_dim[dim][idx].reshape(IMAGE_SHAPE)
            mse_val = float(per_image_mse_by_dim[dim][idx])
            ax_rec = axes[row_img, col_offset]
            ax_rec.imshow(recon, cmap="gray", vmin=0.0, vmax=1.0)
            ax_rec.set_title(f"{dim}D Recon\nMSE={mse_val:.4f}", fontsize=9)
            ax_rec.axis("off")

        if include_error_maps:
            row_err = row_img + 1
            ax_blank = axes[row_err, 0]
            ax_blank.text(
                0.5,
                0.5,
                f"Abs Error\n|x - x_hat|\n(ID {sid})",
                ha="center",
                va="center",
                fontsize=9,
            )
            ax_blank.axis("off")

            for col_offset, dim in enumerate(dims, start=1):
                recon = reconstructions_by_dim[dim][idx].reshape(IMAGE_SHAPE)
                abs_err = np.abs(orig - recon)
                ax_err = axes[row_err, col_offset]
                im = ax_err.imshow(abs_err, cmap="magma", vmin=0.0, vmax=1.0)
                ax_err.set_title(f"{dim}D |Error| (max={abs_err.max():.2f})", fontsize=8.5)
                ax_err.axis("off")

    fig.suptitle(title, fontsize=12, y=1.01)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return output_path
