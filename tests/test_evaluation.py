"""Automated tests for held-out test evaluation and checkpoint loading."""

from src.config import BOTTLENECK_DIMS, DATA_PATH
from src.data import load_and_validate_dataset
from src.evaluation import evaluate_all_models, load_best_checkpoint, reconstruct_split


def test_checkpoint_loading_and_reconstruction() -> None:
    bundle = load_and_validate_dataset(DATA_PATH)
    for dim in BOTTLENECK_DIMS:
        model, payload = load_best_checkpoint(latent_dim=dim)
        assert payload["latent_dim"] == dim
        recons, latents = reconstruct_split(model, bundle.test)
        assert recons.shape == (270, 64)
        assert latents.shape == (270, dim)


def test_evaluate_all_models_ids() -> None:
    bundle = load_and_validate_dataset(DATA_PATH)
    out = evaluate_all_models(bundle)
    summary = out["summary"]
    assert summary["fixed_reference_sample_ids"] == [5, 13]
    assert summary["worst_2d_sample_ids"] == [1572, 732]
