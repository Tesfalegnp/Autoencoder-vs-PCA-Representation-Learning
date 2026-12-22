"""Unified 9-way scientific comparison across Autoencoder, PCA, and VAE (2D, 8D, 16D)."""

import json
from pathlib import Path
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
    DATA_PATH,
    DEVICE,
    FIGURES_DIR,
    IMAGE_SHAPE,
    METRICS_DIR,
    MODELS_DIR,
    RANDOM_SEED,
    ensure_output_dirs,
)
from src.data import DigitsDatasetBundle, load_and_validate_dataset
from src.evaluation import evaluate_all_models, load_best_checkpoint
from src.metrics import compute_overall_mse
from src.run_experiments import run_official_pipeline
from src.vae import (
    DEFAULT_VAE_BETA,
    evaluate_vae_on_split,
    load_best_vae_checkpoint,
    run_all_vae_experiments,
)


def _measure_torch_inference_ms(model: torch.nn.Module, test_tensor: torch.Tensor) -> float:
    model.eval()
    with torch.no_grad():
        for _ in range(20):
            _ = model(test_tensor)
        times = []
        for _ in range(200):
            t0 = time.perf_counter()
            _ = model(test_tensor)
            times.append((time.perf_counter() - t0) * 1000.0)
    return float(np.mean(times))


def _measure_pca_inference_ms(pca: PCA, x_test: np.ndarray) -> float:
    for _ in range(20):
        _ = pca.inverse_transform(pca.transform(x_test))
    times = []
    for _ in range(200):
        t0 = time.perf_counter()
        _ = pca.inverse_transform(pca.transform(x_test))
        times.append((time.perf_counter() - t0) * 1000.0)
    return float(np.mean(times))


def plot_vae_learning_curves(histories: dict[int, dict[str, Any]], output_path: Path) -> Path:
    """Plot VAE training/validation reconstruction MSE and KL divergence over 30 epochs."""
    dims = sorted(histories.keys())
    fig, axes = plt.subplots(2, len(dims), figsize=(5.0 * len(dims), 7.2), sharex=True)
    for col, d in enumerate(dims):
        h = histories[d]
        ep = h["epochs"]
        best_ep = h["best_epoch"]

        ax_rec = axes[0, col]
        ax_rec.plot(ep, h["train_recon_mse"], label="Train Recon MSE", linewidth=2.0, color="#1f77b4")
        ax_rec.plot(ep, h["val_recon_mse"], label="Val Recon MSE", linewidth=2.0, color="#ff7f0e")
        ax_rec.scatter([best_ep], [h["best_val_recon_mse"]], color="#d62728", zorder=5, label=f"Best ep {best_ep}")
        ax_rec.set_title(f"VAE-{d}D (beta={h['beta']}, {h['parameter_count']:,} params)")
        ax_rec.set_ylabel("Reconstruction MSE" if col == 0 else "")
        ax_rec.grid(True, alpha=0.3)
        ax_rec.legend(fontsize=8)

        ax_kl = axes[1, col]
        ax_kl.plot(ep, h["train_kl"], label="Train KL (nats)", linewidth=2.0, color="#2ca02c")
        ax_kl.plot(ep, h["val_kl"], label="Val KL (nats)", linewidth=2.0, color="#9467bd")
        ax_kl.set_xlabel("Epoch")
        ax_kl.set_ylabel("KL Divergence (nats)" if col == 0 else "")
        ax_kl.grid(True, alpha=0.3)
        ax_kl.legend(fontsize=8)

    fig.suptitle("VAE Learning Curves: Reconstruction MSE and KL Divergence (30 Epochs)", fontsize=12, y=1.01)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_9way_mse_comparison(rows: list[dict[str, Any]], output_path: Path) -> Path:
    """Grouped bar chart comparing Autoencoder, PCA, and VAE at 2D, 8D, 16D."""
    dims = list(BOTTLENECK_DIMS)
    lookup = {(r["method"], r["latent_dim"]): r["test_mse"] for r in rows}

    x = np.arange(len(dims))
    w = 0.25
    ae_vals = [lookup[("Autoencoder", d)] for d in dims]
    pca_vals = [lookup[("PCA", d)] for d in dims]
    vae_vals = [lookup[("VAE", d)] for d in dims]

    fig, ax = plt.subplots(figsize=(8.4, 4.8))
    b1 = ax.bar(x - w, ae_vals, w, label="Autoencoder (Nonlinear Deterministic)", color="#1f77b4")
    b2 = ax.bar(x, pca_vals, w, label="PCA (Linear Orthogonal)", color="#8c564b")
    b3 = ax.bar(x + w, vae_vals, w, label="VAE (Probabilistic, Posterior Mean)", color="#2ca02c")

    for bar in list(b1) + list(b2) + list(b3):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.0008, f"{h:.4f}", ha="center", va="bottom", fontsize=7.8)

    ax.set_xticks(x)
    ax.set_xticklabels([f"{d}D" for d in dims])
    ax.set_ylabel("Held-Out Test MSE (270 Digits)")
    ax.set_title("9-Way Comparison: Autoencoder vs. PCA vs. VAE")
    ax.set_ylim(0, max(ae_vals + pca_vals + vae_vals) * 1.2)
    ax.legend()
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_3method_reconstructions(
    bundle: DigitsDatasetBundle,
    sample_ids: list[int],
    ae_recons: dict[int, np.ndarray],
    pca_recons: dict[int, np.ndarray],
    vae_recons: dict[int, np.ndarray],
    output_path: Path,
) -> Path:
    """Plot Original vs AE, PCA, and VAE across 2D, 8D, 16D for selected test IDs."""
    id_to_idx = {int(s): i for i, s in enumerate(bundle.test.sample_ids)}
    cols = [
        "Original",
        "AE-2D", "PCA-2", "VAE-2",
        "AE-8D", "PCA-8", "VAE-8",
        "AE-16D", "PCA-16", "VAE-16",
    ]
    fig, axes = plt.subplots(len(sample_ids), len(cols), figsize=(16.5, 2.3 * len(sample_ids)))
    if len(sample_ids) == 1:
        axes = np.expand_dims(axes, axis=0)

    for r, sid in enumerate(sample_ids):
        idx = id_to_idx[sid]
        orig = bundle.test.features[idx].reshape(IMAGE_SHAPE)
        imgs = [orig]
        for d in BOTTLENECK_DIMS:
            imgs.append(ae_recons[d][idx].reshape(IMAGE_SHAPE))
            imgs.append(np.clip(pca_recons[d][idx], 0, 1).reshape(IMAGE_SHAPE))
            imgs.append(vae_recons[d][idx].reshape(IMAGE_SHAPE))

        for c, arr in enumerate(imgs):
            ax = axes[r, c]
            ax.imshow(arr, cmap="gray", vmin=0.0, vmax=1.0)
            if r == 0:
                ax.set_title(cols[c], fontsize=8.5, fontweight="bold")
            if c == 0:
                ax.set_ylabel(f"ID {sid}", fontsize=9, fontweight="bold")
            ax.set_xticks([])
            ax.set_yticks([])

    fig.suptitle("Visual Comparison Across All 9 Configurations (Test Split, Grayscale [0, 1])", fontsize=12)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return output_path


def run_complete_9way_pipeline(data_path: Path = DATA_PATH) -> dict[str, Any]:
    """Run/refresh AE, PCA, and VAE experiments and build unified comparison outputs."""
    ensure_output_dirs()
    bundle = load_and_validate_dataset(data_path)

    official_out = run_official_pipeline(data_path)
    ae_eval = evaluate_all_models(bundle)
    ae_recons = ae_eval["reconstructions_by_dim"]

    vae_out = run_all_vae_experiments(bundle, dims=BOTTLENECK_DIMS, beta=DEFAULT_VAE_BETA, verbose=True)
    with (METRICS_DIR / "vae_test_results.json").open("w", encoding="utf-8") as f:
        json.dump(vae_out["test_results"], f, indent=2)
    plot_vae_learning_curves(vae_out["histories"], FIGURES_DIR / "vae_learning_curves.png")

    test_tensor = torch.from_numpy(bundle.test.features).to(DEVICE)
    pca_recons: dict[int, np.ndarray] = {}
    vae_recons: dict[int, np.ndarray] = {}
    comparison_rows: list[dict[str, Any]] = []

    for d in BOTTLENECK_DIMS:
        ae_model, _ = load_best_checkpoint(d)
        ae_hist = official_out["histories"][d]
        ae_info = official_out["evaluation"]["models"][str(d)]
        ae_ckpt_path = MODELS_DIR / f"autoencoder_{d}d_best.pt"
        comparison_rows.append({
            "method": "Autoencoder",
            "latent_dim": d,
            "test_mse": float(ae_info["test_mse"]),
            "parameters": int(ae_info["parameter_count"]),
            "model_size_bytes": int(ae_ckpt_path.stat().st_size),
            "training_time_sec": float(ae_hist.get("training_duration_sec", 0.0)),
            "inference_batch_ms": _measure_torch_inference_ms(ae_model, test_tensor),
            "extra": {"best_epoch": ae_info["best_epoch"], "best_val_mse": ae_info["best_val_mse"]},
        })

        t_pca = time.perf_counter()
        pca = PCA(n_components=d, random_state=RANDOM_SEED).fit(bundle.train.features)
        pca_fit_sec = time.perf_counter() - t_pca
        pca_recon = pca.inverse_transform(pca.transform(bundle.test.features))
        pca_recons[d] = pca_recon
        pca_path = MODELS_DIR / f"pca_{d}d_params.npz"
        np.savez(
            pca_path,
            components=pca.components_,
            mean=pca.mean_,
            explained_variance_ratio=pca.explained_variance_ratio_,
        )
        comparison_rows.append({
            "method": "PCA",
            "latent_dim": d,
            "test_mse": compute_overall_mse(bundle.test.features, pca_recon),
            "parameters": None,
            "model_size_bytes": int(pca_path.stat().st_size),
            "training_time_sec": float(pca_fit_sec),
            "inference_batch_ms": _measure_pca_inference_ms(pca, bundle.test.features),
            "extra": {"explained_variance_ratio": float(np.sum(pca.explained_variance_ratio_))},
        })

        vae_model, _ = load_best_vae_checkpoint(d)
        vae_eval = evaluate_vae_on_split(vae_model, bundle.test)
        vae_recons[d] = vae_eval["deterministic_reconstructions"]
        vae_info = vae_out["test_results"][str(d)]
        vae_path = MODELS_DIR / f"vae_{d}d_best.pt"
        comparison_rows.append({
            "method": "VAE",
            "latent_dim": d,
            "test_mse": float(vae_info["deterministic_test_mse"]),
            "parameters": int(vae_info["parameter_count"]),
            "model_size_bytes": int(vae_path.stat().st_size),
            "training_time_sec": float(vae_info["training_duration_sec"]),
            "inference_batch_ms": _measure_torch_inference_ms(vae_model, test_tensor),
            "extra": {
                "beta": vae_info["beta"],
                "best_epoch": vae_info["best_epoch"],
                "best_val_recon_mse": vae_info["best_val_recon_mse"],
                "best_val_kl": vae_info["best_val_kl"],
                "stochastic_test_mse": vae_info["stochastic_test_mse"],
            },
        })

    payload = {"comparison": comparison_rows}
    with (METRICS_DIR / "all_methods_comparison.json").open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    plot_9way_mse_comparison(comparison_rows, FIGURES_DIR / "all_methods_mse_comparison.png")

    selected_ids = (
        official_out["evaluation"]["fixed_reference_sample_ids"]
        + official_out["evaluation"]["worst_2d_sample_ids"]
    )
    plot_3method_reconstructions(
        bundle=bundle,
        sample_ids=selected_ids,
        ae_recons=ae_recons,
        pca_recons=pca_recons,
        vae_recons=vae_recons,
        output_path=FIGURES_DIR / "all_methods_reconstructions.png",
    )

    return payload


if __name__ == "__main__":
    res = run_complete_9way_pipeline()
    print("\n=== 9-WAY SCIENTIFIC COMPARISON SUMMARY ===")
    for r in res["comparison"]:
        params_str = str(r["parameters"]) if r["parameters"] is not None else "N/A"
        print(
            f"  {r['method']:11s} | {r['latent_dim']:2d}D | Test MSE={r['test_mse']:.6f} | "
            f"Params={params_str:5s} | Size={r['model_size_bytes']:6d} B | "
            f"Train={r['training_time_sec']:.3f}s | Infer={r['inference_batch_ms']:.3f}ms"
        )
