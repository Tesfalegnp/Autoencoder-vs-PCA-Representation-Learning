# Project Audit Report (Phases 1–3)

## 1. Existing Project Architecture & Git State
- **Repository:** `https://github.com/Tesfalegnp/Autoencoder-vs-PCA-Representation-Learning` (branch `main`, `HEAD` at `dce0e0c`).
- **Source Code (`src/`):** `config.py`, `reproducibility.py`, `data.py`, `model.py`, `metrics.py`, `training.py`, `evaluation.py`, `visualization.py`, `run_experiments.py`, `bonus.py`.
- **Tests (`tests/`):** 6 test modules (`test_data.py`, `test_model.py`, `test_metrics.py`, `test_training.py`, `test_evaluation.py`, `test_bonus.py`) — 14 passing tests.
- **Data (`data/`):** Original `Autoencoder_Intern_Assignment.pdf`, `Autoencoder_Training.pptx`, and `digits_autoencoder.csv` (1,797 rows, 66 columns, unmodified).
- **Outputs (`outputs/`):** `models/`, `checkpoints/`, `data/split_manifest.json`, `histories/`, `metrics/`, `figures/`, `logs/`.
- **Docs & Report (`docs/`, `report/`):** `requirements_traceability.md`, `implementation_plan.md`, `core_completion_checklist.md`, `mathematical_explanation.md`, `experiment_design.md`, `evaluation_qa.md`, `glossary.md`, `final_report.md`.
- **Notebook:** `notebooks/autoencoder_research_walkthrough.ipynb` (32 cells, 14-stage lifecycle).
- **Working Tree:** Contains uncommitted updates to `notebooks/autoencoder_research_walkthrough.ipynb`, `outputs/`, untracked `presentation/`, and this audit file.

---

## 2. Phase 2 — Independent Autoencoder Verification

| Verification | Expected Behavior | Actual Result | Status |
|---|---|---|---|
| **Architecture** | `64 -> 32 (ReLU) -> z_dim -> 32 (ReLU) -> 64 (Sigmoid)` for `z_dim` in `{2, 8, 16}` | Verified in `src/model.py`; `encode`, `decode`, `forward` shapes `[64, 64] -> [64, z_dim] -> [64, 64]` | **Pass** |
| **Parameter count** | `4224 + 65*d` -> `4,354` (2D), `4,744` (8D), `5,264` (16D) | `count_parameters()` matches `4,354`, `4,744`, `5,264` exactly | **Pass** |
| **Normalization** | `float32`, `x / 16.0` in `[0.0, 1.0]`, metadata excluded | Verified `dtype=float32`, range `[0.0, 1.0]`, `sample_id`/`split` separated | **Pass** |
| **Training** | 30 epochs, batch 64, Adam `lr=0.001`, MSE, CPU, `zero_grad -> forward -> loss -> backward -> step` | Verified in `src/training.py`; all 3 models trained 30 epochs from scratch | **Pass** |
| **Validation** | `model.eval()` + `torch.no_grad()`, zero parameter updates | Verified in `src/training.py` and `tests/test_training.py` | **Pass** |
| **Checkpoint selection** | Lowest validation MSE (earliest epoch on tie); never use test set | Strict `<` rule; epoch 30 selected for all 3 (`0.056460`, `0.035463`, `0.036584`); `best` & `last` saved | **Pass** |
| **Test evaluation** | Held-out 270-image test split; recalculated MSE matches saved metrics | Recalculated from `outputs/models/autoencoder_{2,8,16}d_best.pt`: `0.053107`, `0.032514`, `0.033670` (`diff = 0.00e+00`) | **Pass** |
| **Reproducibility** | Seed 42 (`random`, `numpy`, `torch`, `DataLoader` generator), deterministic algorithms | Repeated runs produce identical histories & test MSEs (`tests/test_training.py`) | **Pass** |

---

## 3. Phase 3 — Independent PCA Verification

PCA is a **linear** orthogonal dimensionality-reduction method solved analytically via SVD—not a neural network and not trained for 30 epochs.

| Config | Fit Split | Transform Splits | Recalculated Test MSE | Saved Test MSE | Explained Variance | Saved `.npz` Max Diff | Status |
|---|---|---|---:|---:|---:|---:|---|
| **PCA-2** | `train` (1,257) | `validation`, `test` (270) | 0.052502 | 0.052502 | 29.07% | `0.00e+00` | **Pass** |
| **PCA-8** | `train` (1,257) | `validation`, `test` (270) | 0.023802 | 0.023802 | 67.55% | `0.00e+00` | **Pass** |
| **PCA-16** | `train` (1,257) | `validation`, `test` (270) | 0.011161 | 0.011161 | 85.01% | `0.00e+00` | **Pass** |

---

## 4. Problems Discovered & Recommended Corrections
1. **Critical Bug Found During Verification — `pytest` Clobbered `outputs/models/autoencoder_2d_best.pt`:**
   - *Cause:* `train_autoencoder()` defaulted `models_dir: Path = MODELS_DIR`, whereas `tests/test_training.py` passed `tmp_path` only for `checkpoints_dir` and `histories_dir`. Running the 3-epoch smoke test overwrote `outputs/models/autoencoder_2d_best.pt` (`best_epoch=3, val_mse=0.085847`) while `outputs/checkpoints/autoencoder_z2_best.pt` still held the 30-epoch checkpoint (`best_epoch=30, val_mse=0.056460`).
   - *Fix:* Updated `src/training.py` so `models_dir` isolates into `checkpoints_dir.parent / "models"` whenever a custom `checkpoints_dir` is supplied, updated `tests/test_training.py` to pass `models_dir` explicitly, and reran `src.run_experiments` to restore the genuine 30-epoch `outputs/models/autoencoder_2d_{best,last}.pt`.
2. **Duplicate metric/checkpoint paths:** Both `outputs/checkpoints/autoencoder_z*_best.pt` and `outputs/models/autoencoder_*d_best.pt` exist, and both `bonus1_pca_comparison.json` / `pca_comparison.json` and `bonus2_efficiency_tradeoff.json` / `efficiency_comparison.json` exist with overlapping content.
   - *Fix:* Standardize `outputs/models/` as the canonical model directory while preserving `outputs/checkpoints/` compatibility; consolidate metrics cleanly.
3. **`load_best_checkpoint()` default path:** `src/evaluation.py` defaulted to `outputs/checkpoints/` instead of `outputs/models/`.
   - *Fix:* Update `src/evaluation.py` to prefer `outputs/models/autoencoder_{dim}d_best.pt` with fallback to `outputs/checkpoints/`.
4. **Missing VAE & Streamlit App:** No `src/vae.py`, no `app/streamlit_app.py`, and `streamlit` was missing from `requirements.txt`.
   - *Fix:* Implement `src/vae.py` (Phase 4), unified comparison (Phase 5), `app/` Streamlit application (Phase 6), expanded tests (Phase 7), updated notebook (Phase 8), and final reports (Phase 9–10).
