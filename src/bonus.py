"""Two bonus research experiments:
1. Nonlinear Autoencoder vs. Linear PCA (same bottleneck sizes, fit on train only).
2. Representation Efficiency and Reconstruction Trade-off (ratio, params, size, MSE, CPU latency).
"""

import json
import os
from pathlib import Path
import platform
import time
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA
import torch

from src.config import (
    BOTTLENECK_DIMS,
    CHECKPOINTS_DIR,
    DATA_PATH,
    FIGURES_DIR,
    INPUT_DIM,
    METRICS_DIR,
    RANDOM_SEED,
    ensure_output_dirs,
)
from src.data import DigitsDatasetBundle, load_and_validate_dataset
from src.evaluation import load_best_checkpoint
from src.metrics import compute_overall_mse
from src.model import count_parameters


def run_bonus1_pca_comparison(
    bundle: DigitsDatasetBundle,
    official_results: dict[str, Any],
    dims: tuple[int, ...] = BOTTLENECK_DIMS,
    metrics_dir: Path = METRICS_DIR,
    figures_dir: Path = FIGURES_DIR,
) -> dict[str, Any]:
    """Compare nonlinear autoencoders against linear PCA fitted strictly on train data."""
    x_train = bundle.train.features
    x_val = bundle.validation.features
    x_test = bundle.test.features

    rows: list[dict[str, Any]] = []
    for dim in dims:
        pca = PCA(n_components=dim, random_state=RANDOM_SEED)
        pca.fit(x_train)

        z_val = pca.transform(x_val)
        val_recon = pca.inverse_transform(z_val)
        pca_val_mse = compute_overall_mse(x_val, val_recon)

        z_test = pca.transform(x_test)
        test_recon = pca.inverse_transform(z_test)
        pca_test_mse = compute_overall_mse(x_test, test_recon)

        ae_test_mse = float(official_results["models"][str(dim)]["test_mse"])
        diff = pca_test_mse - ae_test_mse
        explained_var = float(np.sum(pca.explained_variance_ratio_))

        rows.append(
            {
                "latent_dim": dim,
                "pca_val_mse": pca_val_mse,
                "pca_test_mse": pca_test_mse,
                "ae_test_mse": ae_test_mse,
                "difference_pca_minus_ae": diff,
                "pca_explained_variance_ratio": explained_var,
            }
        )

    payload = {"comparison": rows}
    with (metrics_dir / "bonus1_pca_comparison.json").open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    # Visualization
    x_pos = np.arange(len(dims))
    width = 0.35
    pca_mses = [r["pca_test_mse"] for r in rows]
    ae_mses = [r["ae_test_mse"] for r in rows]

    fig, ax = plt.subplots(figsize=(7.2, 4.5))
    bars1 = ax.bar(x_pos - width / 2, pca_mses, width, label="Linear PCA (Train-Fit)", color="#8c564b")
    bars2 = ax.bar(x_pos + width / 2, ae_mses, width, label="Nonlinear Autoencoder", color="#1f77b4")

    for bar in list(bars1) + list(bars2):
        h = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            h + 0.0008,
            f"{h:.4f}",
            ha="center",
            va="bottom",
            fontsize=8.5,
        )

    ax.set_xticks(x_pos)
    ax.set_xticklabels([f"{d}D" for d in dims])
    ax.set_ylabel("Held-Out Test MSE")
    ax.set_title("Bonus 1: Linear PCA vs. Nonlinear Autoencoder (270 Test Digits)")
    ax.set_ylim(0, max(pca_mses + ae_mses) * 1.18)
    ax.legend()
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(figures_dir / "bonus1_pca_vs_autoencoder.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    return payload


def _measure_cpu_inference_latency(
    model: torch.nn.Module,
    test_tensor: torch.Tensor,
    warmup_runs: int = 20,
    timed_runs: int = 200,
) -> dict[str, float]:
    """Measure CPU inference latency with warm-up and repeated runs."""
    model.eval()
    with torch.no_grad():
        for _ in range(warmup_runs):
            _ = model(test_tensor)

        times_ms: list[float] = []
        for _ in range(timed_runs):
            t0 = time.perf_counter()
            _ = model(test_tensor)
            t1 = time.perf_counter()
            times_ms.append((t1 - t0) * 1000.0)

    arr = np.array(times_ms, dtype=np.float64)
    n_images = test_tensor.shape[0]
    return {
        "batch_mean_ms": float(arr.mean()),
        "batch_std_ms": float(arr.std()),
        "per_image_mean_us": float((arr.mean() * 1000.0) / n_images),
        "warmup_runs": warmup_runs,
        "timed_runs": timed_runs,
    }


def run_bonus2_efficiency_tradeoff(
    bundle: DigitsDatasetBundle,
    official_results: dict[str, Any],
    dims: tuple[int, ...] = BOTTLENECK_DIMS,
    checkpoints_dir: Path = CHECKPOINTS_DIR,
    metrics_dir: Path = METRICS_DIR,
    figures_dir: Path = FIGURES_DIR,
) -> dict[str, Any]:
    """Analyze representation ratio, parameter count, file size, MSE, and CPU latency."""
    test_tensor = torch.from_numpy(bundle.test.features).to("cpu")

    rows: list[dict[str, Any]] = []
    for dim in dims:
        model, _ = load_best_checkpoint(dim, checkpoints_dir=checkpoints_dir, device="cpu")
        param_count = count_parameters(model)["total_parameters"]
        ckpt_path = checkpoints_dir / f"autoencoder_z{dim}_best.pt"
        ckpt_bytes = ckpt_path.stat().st_size
        test_mse = float(official_results["models"][str(dim)]["test_mse"])
        latency = _measure_cpu_inference_latency(model, test_tensor)

        rows.append(
            {
                "latent_dim": dim,
                "representation_ratio": INPUT_DIM / dim,
                "parameter_count": int(param_count),
                "checkpoint_size_bytes": int(ckpt_bytes),
                "test_mse": test_mse,
                "cpu_inference": latency,
            }
        )

    environment = {
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "device": "cpu",
        "test_batch_size": int(test_tensor.shape[0]),
    }

    payload = {
        "environment": environment,
        "tradeoff": rows,
    }
    with (metrics_dir / "bonus2_efficiency_tradeoff.json").open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    # 3-panel trade-off visualization
    latent_dims = [r["latent_dim"] for r in rows]
    mses = [r["test_mse"] for r in rows]
    params = [r["parameter_count"] for r in rows]
    ratios = [r["representation_ratio"] for r in rows]

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.2))

    axes[0].plot(latent_dims, mses, marker="o", linewidth=2.2, color="#1f77b4")
    for d, m in zip(latent_dims, mses):
        axes[0].annotate(f"{m:.4f}", (d, m), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.5)
    axes[0].set_title("Latent Dimension vs. Test MSE")
    axes[0].set_xlabel("Latent Dimension (z_dim)")
    axes[0].set_ylabel("Held-Out Test MSE")
    axes[0].set_xticks(latent_dims)
    axes[0].set_ylim(0, max(mses) * 1.2)
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(latent_dims, params, marker="s", linewidth=2.2, color="#2ca02c")
    for d, p in zip(latent_dims, params):
        axes[1].annotate(f"{p:,}", (d, p), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.5)
    axes[1].set_title("Latent Dimension vs. Parameter Count")
    axes[1].set_xlabel("Latent Dimension (z_dim)")
    axes[1].set_ylabel("Trainable Parameters")
    axes[1].set_xticks(latent_dims)
    axes[1].set_ylim(min(params) * 0.92, max(params) * 1.08)
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(ratios, mses, marker="^", linewidth=2.2, color="#d62728")
    for r, m, d in zip(ratios, mses, latent_dims):
        x_off = 10 if d == 16 else 0
        axes[2].annotate(f"{d}D ({r:.0f}:1)\n{m:.4f}", (r, m), textcoords="offset points", xytext=(x_off, 9), ha="center", fontsize=8.5)
    axes[2].set_title("Representation Ratio (64 / z_dim) vs. Test MSE")
    axes[2].set_xlabel("Input-to-Latent Dimensional Ratio")
    axes[2].set_ylabel("Held-Out Test MSE")
    axes[2].set_xlim(0, max(ratios) * 1.15)
    axes[2].set_ylim(0, max(mses) * 1.25)
    axes[2].grid(True, alpha=0.3)

    fig.suptitle("Bonus 2: Representation Efficiency and Reconstruction Trade-off", fontsize=12, y=1.02)
    fig.tight_layout()
    fig.savefig(figures_dir / "bonus2_efficiency_tradeoff.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    return payload


def run_all_bonus_experiments(data_path: Path = DATA_PATH) -> dict[str, Any]:
    """Run both bonus experiments using existing official test results."""
    ensure_output_dirs()
    bundle = load_and_validate_dataset(data_path)
    official_path = METRICS_DIR / "official_test_results.json"
    if not official_path.exists():
        raise FileNotFoundError(
            "official_test_results.json not found. Run src.run_experiments first."
        )
    with official_path.open("r", encoding="utf-8") as f:
        official_results = json.load(f)

    bonus1 = run_bonus1_pca_comparison(bundle, official_results)
    bonus2 = run_bonus2_efficiency_tradeoff(bundle, official_results)
    return {"bonus1": bonus1, "bonus2": bonus2}


if __name__ == "__main__":
    out = run_all_bonus_experiments()
    print("Bonus 1 (PCA vs AE):")
    for row in out["bonus1"]["comparison"]:
        print(
            f"  {row['latent_dim']}D | PCA Test MSE={row['pca_test_mse']:.6f} | "
            f"AE Test MSE={row['ae_test_mse']:.6f} | Diff={row['difference_pca_minus_ae']:+.6f}"
        )
    print("Bonus 2 (Efficiency Trade-off):")
    for row in out["bonus2"]["tradeoff"]:
        print(
            f"  {row['latent_dim']}D | Ratio={row['representation_ratio']:.1f}:1 | "
            f"Params={row['parameter_count']} | Size={row['checkpoint_size_bytes']} B | "
            f"Test MSE={row['test_mse']:.6f} | Batch={row['cpu_inference']['batch_mean_ms']:.3f} ms"
        )
