"""End-to-end runner for the official autoencoder experiments (2D, 8D, 16D)."""

import json
from pathlib import Path
from typing import Any

from src.config import (
    BOTTLENECK_DIMS,
    DATA_PATH,
    ExperimentConfig,
    FIGURES_DIR,
    METRICS_DIR,
    ensure_output_dirs,
)
from src.data import load_and_validate_dataset
from src.evaluation import evaluate_all_models
from src.training import train_autoencoder
from src.visualization import (
    plot_learning_curves,
    plot_reconstruction_grid,
    plot_sample_digits,
    plot_test_mse_by_dimension,
)


def run_official_pipeline(data_path: Path = DATA_PATH) -> dict[str, Any]:
    """Execute the complete official assignment pipeline on CPU."""
    ensure_output_dirs()
    bundle = load_and_validate_dataset(data_path)

    with (METRICS_DIR / "dataset_summary.json").open("w", encoding="utf-8") as f:
        json.dump(bundle.summary, f, indent=2)

    plot_sample_digits(bundle, FIGURES_DIR / "dataset_samples.png")

    histories: dict[int, dict[str, Any]] = {}
    for dim in BOTTLENECK_DIMS:
        cfg = ExperimentConfig(latent_dim=dim)
        histories[dim] = train_autoencoder(bundle=bundle, config=cfg)

    plot_learning_curves(histories, FIGURES_DIR / "learning_curves.png")

    eval_out = evaluate_all_models(bundle=bundle, latent_dims=BOTTLENECK_DIMS)
    eval_summary = eval_out["summary"]

    plot_test_mse_by_dimension(eval_summary, FIGURES_DIR / "test_mse_by_dimension.png")

    plot_reconstruction_grid(
        sample_ids_to_plot=eval_summary["fixed_reference_sample_ids"],
        test_split=bundle.test,
        reconstructions_by_dim=eval_out["reconstructions_by_dim"],
        per_image_mse_by_dim=eval_out["per_image_mse_by_dim"],
        title="Figure A: Fixed Reference Test Digits (Two Smallest Test Sample IDs)",
        output_path=FIGURES_DIR / "figure_a_reference_reconstructions.png",
        include_error_maps=True,
    )

    plot_reconstruction_grid(
        sample_ids_to_plot=eval_summary["worst_2d_sample_ids"],
        test_split=bundle.test,
        reconstructions_by_dim=eval_out["reconstructions_by_dim"],
        per_image_mse_by_dim=eval_out["per_image_mse_by_dim"],
        title="Figure B: Failure Analysis (Two Highest Per-Image MSE Cases in 2D Model)",
        output_path=FIGURES_DIR / "figure_b_failure_reconstructions.png",
        include_error_maps=True,
    )

    return {
        "dataset_summary": bundle.summary,
        "histories": histories,
        "evaluation": eval_summary,
    }


if __name__ == "__main__":
    results = run_official_pipeline()
    print("Official pipeline completed.")
    for dim_key, info in results["evaluation"]["models"].items():
        print(
            f"  {dim_key}D | params={info['parameter_count']} | "
            f"best_epoch={info['best_epoch']} | best_val_mse={info['best_val_mse']:.6f} | "
            f"test_mse={info['test_mse']:.6f}"
        )
