<p align="center">
  <img src="assets/cover_image_autoencoder.gif" alt="Autoencoder vs PCA Representation Learning Cover" width="100%"/>
</p>

# Learning Without Labels: Handwritten-Digit Autoencoder & PCA Representation Learning

[![Python 3.12](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/)
[![PyTorch CPU](https://img.shields.io/badge/PyTorch-2.16.0%2Bcpu-ee4c2c.svg)](https://pytorch.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.10.0-f7931e.svg)](https://scikit-learn.org/)
[![Tests](https://img.shields.io/badge/pytest-22%20passed-brightgreen.svg)](tests/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.69.0-FF4B4B.svg)](app/streamlit_app.py)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

An end-to-end, reproducible PyTorch research project investigating **unsupervised representation learning** on unlabeled $8 \times 8$ handwritten digits. We compare **nonlinear deterministic Autoencoders**, **linear analytical PCA**, and **probabilistic Variational Autoencoders (VAE)** across `2D`, `8D`, and `16D` bottlenecks, complete with an interactive **Streamlit** demonstration app.

---

## Table of Contents
- [Research Question & Objectives](#research-question--objectives)
- [Dataset & Preprocessing](#dataset--preprocessing)
- [Model Architecture & Mathematics](#model-architecture--mathematics)
- [Frozen Experimental Protocol](#frozen-experimental-protocol)
- [Official Experimental Results](#official-experimental-results)
- [Bonus Research Extensions](#bonus-research-extensions)
- [Interactive Walkthrough Notebook](#interactive-walkthrough-notebook)
- [Ubuntu Linux Setup & Reproduction](#ubuntu-linux-setup--reproduction)
- [Project Structure & Outputs](#project-structure--outputs)
- [Documentation & Defense Prep](#documentation--defense-prep)
- [License & AI Assistance Disclosure](#license--ai-assistance-disclosure)

---

## Research Question & Objectives

> **How small can the latent representation be before handwritten-digit reconstruction quality degrades noticeably?**

1. Train three independent autoencoders from scratch with bottleneck dimensions $z_{\text{dim}} \in \{2, 8, 16\}$ without digit labels.
2. Select checkpoints strictly via validation Mean Squared Error (earliest epoch on ties) with zero test-set leakage.
3. Evaluate held-out test reconstructions, fixed reference digits (`ID 5`, `ID 13`), and worst `2D` failure cases (`ID 1572`, `ID 732`).
4. Benchmark nonlinear autoencoders against analytical **Linear PCA** and quantify **representation-size vs. reconstruction-quality** trade-offs.

---

## Dataset & Preprocessing

- **Source:** `data/digits_autoencoder.csv`
- **Total Records:** **1,797** unlabeled $8 \times 8$ grayscale digit images (`66` columns: `sample_id`, `split`, `pixel_00`–`pixel_63` in row-major order).
- **Data Quality:** `0` missing values, `0` duplicate `sample_id`s, integer pixels strictly in `[0, 16]`, zero `sample_id` overlap across splits.
- **Predefined Partitions:**

| Split | Samples | Purpose |
|---|---:|---|
| `train` | 1,257 | Update encoder/decoder weights via backpropagation |
| `validation` | 270 | Monitor convergence and select best checkpoint |
| `test` | 270 | Final held-out reconstruction evaluation (frozen models only) |

- **Preprocessing:** Separate `sample_id` and `split` metadata (never fed to the network), cast pixels to `float32`, and normalize to `[0, 1]` via $x_{\text{norm}} = x_{\text{orig}} / 16.0$.

---

## Model Architecture & Mathematics

All three models share the symmetric fully connected architecture `64 -> 32 -> z_dim -> 32 -> 64` implemented in [src/model.py](src/model.py):

```text
Input [B, 64] ─► Linear(64, 32) ─► ReLU ─► Linear(32, z_dim) ─► Latent z [B, z_dim]
                                                                       │
Reconstruction [B, 64] ◄─ Sigmoid ◄─ Linear(32, 64) ◄─ ReLU ◄─ Linear(z_dim, 32)
```

- **Objective:** Pixel-wise Mean Squared Error $\text{MSE} = \frac{1}{64N}\sum_{n=1}^{N}\sum_{k=1}^{64}(x_{n,k} - \hat{x}_{n,k})^2$.
- **Parameter Count Formula:** $(64\cdot 32 + 32) + (32\cdot z_{\text{dim}} + z_{\text{dim}}) + (z_{\text{dim}}\cdot 32 + 32) + (32\cdot 64 + 64) = 4224 + 65 \cdot z_{\text{dim}}$.

---

## Frozen Experimental Protocol

| Setting | Value |
|---|---|
| Bottleneck Dimensions | `2`, `8`, `16` (trained independently from scratch) |
| Epochs / Batch Size | `30` epochs / `64` samples |
| Optimizer / Learning Rate | `Adam` / `0.001` |
| Loss Function | `nn.MSELoss(reduction="mean")` |
| Random Seed / Device | `42` (Python, NumPy, PyTorch, DataLoader) / `CPU` |
| Checkpoint Policy | Lowest validation MSE (earliest epoch on ties); both `best` & `last` saved |

---

## Official Experimental Results

| Model | Parameters | Best Epoch | Best Val MSE | Held-Out Test MSE | Per-Image Min / Max MSE |
|---|---:|---:|---:|---:|---:|
| **Autoencoder-2D** | 4,354 | 30 | 0.056460 | **0.053107** | 0.006290 / 0.121558 |
| **Autoencoder-8D** | 4,744 | 30 | 0.035463 | **0.032514** | 0.007474 / 0.091784 |
| **Autoencoder-16D** | 5,264 | 30 | 0.036584 | **0.033670** | 0.008444 / 0.087953 |

- **Key Observation:** Increasing from `2D` to `8D` cuts test MSE by **38.8%** (`0.053107 → 0.032514`). Under the fixed 30-epoch, 32-hidden-unit budget, `8D` slightly outperforms `16D` (`0.033670`), demonstrating that wider bottlenecks do not automatically guarantee lower error without matched optimization capacity.
- **Failure Analysis (`sample_id` 1572 & 732):** The `2D` bottleneck blurs off-center upper-right strokes (`ID 1572`: `0.121558`) and horizontal crossbars (`ID 732`: `0.108579`), while `8D` and `16D` restore local stroke structure.

<p align="center">
  <img src="outputs/figures/learning_curves.png" alt="Learning Curves" width="95%"/>
</p>
<p align="center">
  <img src="outputs/figures/figure_b_failure_reconstructions.png" alt="Failure Analysis Reconstructions" width="90%"/>
</p>

---

## Bonus Research Extensions

### Bonus 1 — Linear PCA vs. Nonlinear Autoencoder
`sklearn.decomposition.PCA` was fitted **strictly on the normalized training split** (`1,257` images) for `2`, `8`, and `16` components and evaluated on the `270` held-out test images:

| Latent Dimension | Autoencoder Test MSE | PCA Test MSE | PCA Explained Variance |
|---:|---:|---:|---:|
| `2` | 0.053107 | **0.052502** | 29.07% |
| `8` | 0.032514 | **0.023802** | 67.55% |
| `16` | 0.033670 | **0.011161** | 85.01% |

Under this 30-epoch, 32-hidden-unit MLP protocol, **Linear PCA** achieved lower test MSE than the autoencoder across all three dimensions because PCA solves the linear $L_2$ projection problem analytically (Eckart–Young–Mirsky theorem).

<p align="center">
  <img src="outputs/figures/bonus1_pca_vs_autoencoder.png" alt="PCA vs Autoencoder" width="75%"/>
</p>

### Bonus 2 — Representation Efficiency & Trade-off
| Latent Dim | Ratio (`64 / z_dim`) | Parameters | Best Checkpoint Size | Test MSE | CPU Batch Latency (270 imgs) |
|---:|---:|---:|---:|---:|---:|
| `2` | `32.0:1` | 4,354 | 21,365 B | 0.053107 | ~0.49 ms (~1.83 µs/img) |
| `8` | `8.0:1` | 4,744 | 22,901 B | 0.032514 | ~0.54 ms (~2.00 µs/img) |
| `16` | `4.0:1` | 5,264 | 25,027 B | 0.033670 | ~0.46 ms (~1.72 µs/img) |

---

## Interactive Walkthrough Notebook

The primary presentation artifact is [notebooks/autoencoder_research_walkthrough.ipynb](notebooks/autoencoder_research_walkthrough.ipynb), structured as a **14-stage ML engineering lifecycle** with:
- Full data audit, validation assertions, and `split_manifest.json` generation
- Live `tqdm.auto` + epoch-by-epoch `Epoch 01/30` to `Epoch 30/30` training logs for `2D`, `8D`, and `16D`
- Best vs. last checkpoint verification, held-out test evaluation, inline PCA baseline fitting, visual grids, and efficiency analysis

---

### 9-Way Comparison: Autoencoder vs. PCA vs. VAE

| Method | Latent Dim | Test MSE | Parameters | Model Size | Train/Fit Time |
|---|---:|---:|---:|---:|---:|
| Autoencoder | `2` | 0.053107 | 4,354 | 21,365 B | 4.08 s |
| PCA | `2` | **0.052502** | N/A | 1,570 B | 0.07 s |
| VAE ($\beta=0.002$) | `2` | 0.057406 | 4,420 | 22,149 B | 6.28 s |
| Autoencoder | `8` | 0.032514 | 4,744 | 22,901 B | 5.88 s |
| PCA | `8` | **0.023802** | N/A | 3,130 B | 0.01 s |
| VAE ($\beta=0.002$) | `8` | 0.035752 | 5,008 | 24,453 B | 6.28 s |
| Autoencoder | `16` | 0.033670 | 5,264 | 25,027 B | 5.30 s |
| PCA | `16` | **0.011161** | N/A | 5,210 B | 0.02 s |
| VAE ($\beta=0.002$) | `16` | 0.037167 | 5,792 | 27,669 B | 6.58 s |

<p align="center">
  <img src="outputs/figures/all_methods_mse_comparison.png" alt="9-Way Comparison" width="80%"/>
</p>

## Interactive Streamlit Demonstration

Launch the interactive web application to upload PNG/JPG images (or pick held-out test samples), inspect `8×8` preprocessing, compare `Autoencoder`, `PCA`, and `VAE` reconstructions side-by-side, sample from the VAE prior $z \sim \mathcal{N}(0, I)$, and browse saved experiment dashboards:

```bash
.venv/bin/streamlit run app/streamlit_app.py
```

## Ubuntu Linux Setup & Reproduction

```bash
# 1. Create and activate virtual environment (Python 3.12 recommended)
python3 -m venv .venv
source .venv/bin/activate

# 2. Install CPU PyTorch and project dependencies
pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

# 3. Run automated unit & integration tests (22 tests)
.venv/bin/pytest -v

# 4. Run official Autoencoder experiments (2D, 8D, 16D)
.venv/bin/python -m src.run_experiments

# 5. Train & evaluate Variational Autoencoders (VAE-2, VAE-8, VAE-16)
.venv/bin/python -m src.vae

# 6. Run 9-way scientific comparison (AE vs PCA vs VAE)
.venv/bin/python -m src.compare_all

# 7. Execute the full walkthrough notebook from a fresh kernel
.venv/bin/jupyter nbconvert --to notebook --execute --inplace notebooks/autoencoder_research_walkthrough.ipynb

# 8. Launch the Streamlit demo
.venv/bin/streamlit run app/streamlit_app.py
```

---

## Project Structure & Outputs

```text
Autoencoder-assignment/
├── assets/                          # Cover media (cover_image_autoencoder.gif)
├── data/                            # Original PDF, PPTX, and digits_autoencoder.csv (unmodified)
├── src/                             # Modular Python package (config, data, model, training, evaluation, bonus)
├── tests/                           # Pytest suite (14 automated tests across 6 test modules)
├── notebooks/                       # Executed 14-stage walkthrough notebook (.ipynb)
├── outputs/
│   ├── models/                      # autoencoder_{2,8,16}d_{best,last}.pt & pca_{2,8,16}d_params.npz
│   ├── checkpoints/                 # Backward-compatible best checkpoints
│   ├── data/                        # split_manifest.json
│   ├── histories/                   # Per-model 30-epoch JSON histories
│   ├── metrics/                     # training_history.csv, official_test_results.json, pca/efficiency JSONs
│   └── figures/                     # All generated Matplotlib figures (PNG)
├── docs/                            # Traceability, plan, completion gate, math, design, glossary, Q&A
├── report/                          # Technical report (final_report.md)
├── pyproject.toml                   # Pytest configuration
├── requirements.txt                 # Pinned Python dependencies
└── README.md
```

---

## Documentation & Defense Prep

- **Final Research Report:** [report/final_research_report.md](report/final_research_report.md)
- **Project Audit (Phases 1–3):** [docs/project_audit.md](docs/project_audit.md)
- **Technical Verification Report:** [docs/technical_verification_report.md](docs/technical_verification_report.md)
- **Original Assignment Report:** [report/final_report.md](report/final_report.md)
- **Requirements Traceability:** [docs/requirements_traceability.md](docs/requirements_traceability.md)
- **Core Completion Gate:** [docs/core_completion_checklist.md](docs/core_completion_checklist.md)
- **Mathematical Foundations:** [docs/mathematical_explanation.md](docs/mathematical_explanation.md)
- **Experiment Design:** [docs/experiment_design.md](docs/experiment_design.md)
- **Technical Defense Q&A (21 Questions):** [docs/evaluation_qa.md](docs/evaluation_qa.md)
- **Glossary & Changelog:** [docs/glossary.md](docs/glossary.md) | [CHANGELOG.md](CHANGELOG.md)

---

## License & AI Assistance Disclosure

- **License:** Distributed under the [MIT License](LICENSE).
- **AI Assistance Disclosure:** Code structuring, automated testing, notebook assembly, and documentation drafting were assisted by an AI coding agent under human supervision; all experimental metrics, checkpoints, and figures were produced by executing the project code on `data/digits_autoencoder.csv`.
