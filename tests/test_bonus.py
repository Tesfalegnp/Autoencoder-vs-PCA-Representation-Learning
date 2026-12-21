"""Automated tests for Bonus 1 (PCA comparison) and Bonus 2 (efficiency trade-off)."""

from pathlib import Path

from src.bonus import run_bonus1_pca_comparison, run_bonus2_efficiency_tradeoff
from src.config import DATA_PATH
from src.data import load_and_validate_dataset
from src.evaluation import evaluate_all_models


def test_bonus1_pca_comparison(tmp_path: Path) -> None:
    bundle = load_and_validate_dataset(DATA_PATH)
    official = evaluate_all_models(bundle, metrics_dir=tmp_path)["summary"]
    out = run_bonus1_pca_comparison(
        bundle=bundle,
        official_results=official,
        metrics_dir=tmp_path,
        figures_dir=tmp_path,
    )
    assert len(out["comparison"]) == 3
    for row in out["comparison"]:
        assert row["pca_test_mse"] > 0.0
        assert 0.0 < row["pca_explained_variance_ratio"] <= 1.0
    assert (tmp_path / "bonus1_pca_vs_autoencoder.png").exists()


def test_bonus2_efficiency_tradeoff(tmp_path: Path) -> None:
    bundle = load_and_validate_dataset(DATA_PATH)
    official = evaluate_all_models(bundle, metrics_dir=tmp_path)["summary"]
    out = run_bonus2_efficiency_tradeoff(
        bundle=bundle,
        official_results=official,
        metrics_dir=tmp_path,
        figures_dir=tmp_path,
    )
    ratios = [r["representation_ratio"] for r in out["tradeoff"]]
    assert ratios == [32.0, 8.0, 4.0]
    assert (tmp_path / "bonus2_efficiency_tradeoff.png").exists()
