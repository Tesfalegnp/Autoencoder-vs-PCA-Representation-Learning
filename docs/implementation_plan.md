# Implementation Plan

This plan follows the strict priority order: Official Assignment -> Core Completion Gate -> Two Bonus Experiments -> Notebook & Final Documentation.

## Phase 0: Source Material Audit (Current)
1. Inspect `data/Autoencoder_Intern_Assignment.pdf`, `data/Autoencoder_Training.pptx`, and `data/digits_autoencoder.csv`.
2. Verify Python environment and available packages.
3. Produce `docs/requirements_traceability.md` and `docs/implementation_plan.md`.

## Phase 1: Core Project Modules (`src/`)
1. `src/config.py`: Centralize frozen experimental constants (seed=42, epochs=30, batch_size=64, lr=0.001, `z_dims=[2, 8, 16]`, paths, device=`cpu`).
2. `src/reproducibility.py`: Seed `random`, `numpy`, `torch`, enable deterministic algorithms where supported, and provide seeded `torch.Generator` for `DataLoader`.
3. `src/data.py`: Load `digits_autoencoder.csv`, validate schema/counts/range/no-NaNs/unique IDs, separate `sample_id` & `split`, normalize pixels (`float32 / 16.0`), and build DataLoaders.
4. `src/model.py`: Implement `DigitAutoencoder(latent_dim)` (`64 -> 32 -> z_dim -> 32 -> 64`, `ReLU`, `Sigmoid`) with `encode`, `decode`, `forward`, and programmatic parameter counting.
5. `src/metrics.py`: Implement overall MSE and per-image MSE statistics (`mean`, `std`, `min`, `max`), plus deterministic selection of smallest test IDs and worst-2D test IDs.
6. `src/training.py`: Implement the exact PyTorch training loop (`zero_grad -> forward -> loss -> backward -> step`), sample-weighted epoch loss, `eval()` + `no_grad()` validation, and earliest-tie lowest-validation-loss checkpointing.
7. `src/evaluation.py`: Load best checkpoints, evaluate on test set, save metrics JSONs, and export per-image test errors.
8. `src/visualization.py`: Generate learning curves with best-epoch markers, dataset sample grid, Figure A (2 smallest test IDs across 2D/8D/16D + error maps), Figure B (2 worst 2D test IDs across 2D/8D/16D + error maps).

## Phase 2: Automated Testing (`tests/`)
1. Write `tests/test_data.py`, `tests/test_model.py`, `tests/test_metrics.py`, `tests/test_training.py`.
2. Run `pytest` and verify all 18+ checks pass.

## Phase 3: Official Experiments & Core Completion Gate
1. Run `python -m src.run_experiments` on CPU for `z_dim` in `{2, 8, 16}` (30 epochs each).
2. Verify all checkpoints, histories, metrics, and official figures are generated.
3. Complete `docs/core_completion_checklist.md` and verify 100% PASS before any bonus work.

## Phase 4: Two Bonus Experiments (`src/bonus.py`)
1. **Bonus 1**: Fit `sklearn.decomposition.PCA(n_components=d)` on normalized training data only for `d in {2, 8, 16}`, reconstruct test data, compute test MSE, and generate comparison table & figure.
2. **Bonus 2**: Measure representation ratio (`64 / d`), parameter count, checkpoint byte size, test MSE, and CPU inference latency (with warm-up and repeated runs), and generate trade-off figure.

## Phase 5: Jupyter Notebook & Technical Documentation
1. Build and execute `notebooks/autoencoder_research_walkthrough.ipynb` from a fresh kernel, preserving all outputs.
2. Write `docs/mathematical_explanation.md`, `docs/experiment_design.md`, `docs/evaluation_qa.md` (20+ Q&As).
3. Write `report/final_report.md` (~2 pages, grounded strictly in measured outputs) and `README.md` + `requirements.txt` + `.gitignore`.
4. Re-verify `pytest`, notebook execution, and final acceptance checklist.
