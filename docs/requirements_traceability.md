# Requirements Traceability Matrix

This document maps every requirement from the three authoritative sources:
1. `data/Autoencoder_Intern_Assignment.pdf` (official assignment specification)
2. `data/Autoencoder_Training.pptx` (conceptual & mathematical reference)
3. `data/digits_autoencoder.csv` (authoritative dataset)
4. Master Engineering Prompt (including Bonus 1, Bonus 2, and presentation format overrides)

## Source Consistency & Discrepancy Log

- **Dataset (`digits_autoencoder.csv`)**: Verified 1,797 rows, 66 columns (`sample_id`, `split`, `pixel_00`..`pixel_63`), 0 missing values, 0 duplicate `sample_id`s, integer pixels in `[0, 16]`, splits: `train=1,257`, `validation=270`, `test=270`. Matches PDF and prompt 100%.
- **Architecture**: PDF leaves hidden-layer design to the candidate ("Choose one hidden-layer design..."). PPTX Slide 3 uses `64 -> 32 -> 4 -> 32 -> 64`. Prompt specifies `64 -> 32 -> z_dim -> 32 -> 64` with `ReLU` hidden activations and `Sigmoid` output. Fully consistent.
- **Presentation Slides vs. Jupyter Notebook**: The PDF mentions "About five slides" for the walkthrough, whereas the user prompt explicitly instructs: *"I do NOT need a separate PowerPoint slide deck... Prioritize the notebook over those additional presentation tools."* Accordingly, `notebooks/autoencoder_research_walkthrough.ipynb` serves as the primary interactive presentation artifact, and this override is documented here.

---

## Traceability Table

| Requirement | Category | Source | Implementation Location | Verification | Status |
|---|---|---|---|---|---|
| Verify dataset counts (1,797 total: 1,257 train, 270 val, 270 test) & pixel range `[0, 16]` | Mandatory | PDF p.1 | `src/data.py` | `tests/test_data.py` | Verified |
| Separate `sample_id` and `split` metadata; never feed to network; no digit labels | Mandatory | PDF p.1 | `src/data.py` | `tests/test_data.py` | Verified |
| Convert pixels to `float32`, divide by `16.0`, row-major 64-D vector | Mandatory | PDF p.1, PPTX s.10 | `src/data.py` | `tests/test_data.py` | Verified |
| Reusable FC autoencoder `64 -> 32 -> z_dim -> 32 -> 64` (`encode`, `decode`, `forward`) | Mandatory | PDF p.1, PPTX s.3 | `src/model.py` | `tests/test_model.py` | Verified |
| Three independent models from scratch (`z_dim` in `{2, 8, 16}`) | Mandatory | PDF p.1, PPTX s.19 | `src/training.py` | `tests/test_training.py` | Verified |
| Report exact parameter counts (2D: 4,354; 8D: 4,744; 16D: 5,264) | Mandatory | PDF p.1 | `src/model.py`, `outputs/metrics/` | `tests/test_model.py` | Verified |
| Shared hyperparameters: 30 epochs, batch size 64, seed 42, Adam, lr=0.001, MSE, CPU | Mandatory | PDF p.1, Prompt §4.4 | `src/config.py`, `src/reproducibility.py` | `tests/test_training.py` | Verified |
| Record sample-weighted train & validation MSE every epoch (`eval()` + `no_grad()`) | Mandatory | PDF p.1 | `src/training.py` | `tests/test_training.py` | Verified |
| Select lowest-val-loss checkpoint (earliest epoch on tie); never use test loss | Mandatory | PDF p.1 | `src/training.py` | `tests/test_training.py` | Verified |
| Evaluate selected checkpoints on test split (overall MSE & per-image stats) | Mandatory | PDF p.1 | `src/evaluation.py`, `src/metrics.py` | `tests/test_metrics.py` | Verified |
| Learning curves (train & val MSE vs. epoch, best-checkpoint markers) | Mandatory | PDF p.2 | `src/visualization.py`, `outputs/figures/` | Visual & file check | Verified |
| Reconstruction figures: 2 smallest test IDs + 2 worst 2D test IDs across all 3 models (`gray`, `[0, 1]`) | Mandatory | PDF p.1–2 | `src/visualization.py`, `outputs/figures/` | `tests/test_metrics.py` & file check | Verified |
| Runnable pipeline / notebook covering load, train, val, test, figures | Mandatory | PDF p.2 | `src/run_experiments.py`, `notebooks/autoencoder_research_walkthrough.ipynb` | End-to-end execution | Verified |
| Automated unit & integration tests | Supporting documentation | Prompt §9 | `tests/test_*.py` | `pytest` | Verified |
| Technical report (~2 pages covering required sections & AI disclosure) | Mandatory | PDF p.2 | `report/final_report.md` | File & metric audit | Verified |
| README with setup, commands, dataset path, versions, seed | Mandatory | PDF p.2 | `README.md` | Command verification | Verified |
| Mathematical & experimental documentation + Evaluation Q&A (20+ Qs) | Supporting documentation | PPTX, Prompt §12 | `docs/mathematical_explanation.md`, `docs/experiment_design.md`, `docs/evaluation_qa.md` | Review | Verified |
| Bonus 1: Nonlinear Autoencoder vs. Linear PCA (2, 8, 16 components, fit on train only) | Bonus | Prompt §6 | `src/bonus.py`, `outputs/metrics/`, `outputs/figures/` | End-to-end execution | Verified |
| Bonus 2: Representation Efficiency & Reconstruction Trade-off (ratio, params, size, MSE, CPU latency) | Bonus | Prompt §6 | `src/bonus.py`, `outputs/metrics/`, `outputs/figures/` | End-to-end execution | Verified |
| Executed Jupyter Notebook walkthrough (`autoencoder_research_walkthrough.ipynb`) | Mandatory / Presentation | PDF p.2, Prompt §7 | `notebooks/autoencoder_research_walkthrough.ipynb` | Fresh kernel `nbconvert --execute` | Verified |
