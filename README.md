<p align="center">
  <img src="assets/cover_image_autoencoder.gif" alt="Autoencoder vs PCA vs VAE Representation Learning Cover" width="100%"/>
</p>

# Autoencoder vs. PCA vs. VAE: Representation Learning on Unlabeled Handwritten Digits

[![Python 3.12](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/)
[![PyTorch CPU](https://img.shields.io/badge/PyTorch-2.16.0%2Bcpu-ee4c2c.svg)](https://pytorch.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.10.0-f7931e.svg)](https://scikit-learn.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.69.0-FF4B4B.svg)](app/streamlit_app.py)
[![Tests](https://img.shields.io/badge/tests-18%20test%20functions-brightgreen.svg)](tests/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## 1. Introduction & Project Overview

This repository presents a reproducible machine-learning research and engineering study on **unsupervised representation learning** ("learning without labels") for $8 \times 8$ handwritten digits. Originating from a controlled internship assignment comparing **fully connected Autoencoders** across three bottleneck dimensions (`2D`, `8D`, `16D`), the project extends into a systematic **9-way empirical comparison** across three distinct paradigms:

1. **Nonlinear Deterministic Representation Learning:** Fully connected Autoencoder (`64 -> 32 -> z_dim -> 32 -> 64`).
2. **Linear Orthogonal Representation Learning (Bonus 1):** Analytical Principal Component Analysis (`PCA`) fitted strictly on the training split.
3. **Probabilistic Generative Representation Learning (Extension):** Variational Autoencoder (`VAE`) with Gaussian posterior $(\mu, \log \sigma^2)$, reparameterization trick, and KL-divergence regularization ($\beta = 0.002$).

The repository also includes a **representation-efficiency benchmark (Bonus 2)**, an interactive Jupyter walkthrough notebook, an interactive Streamlit demonstration application, and **22 automated pytest cases across eight test modules**.

### Assignment Deliverables Checklist

- [x] **Runnable workflow:** Data loading, training, validation, test evaluation, and figure generation are provided by `src/run_experiments.py` and the executed notebook walkthrough.
- [x] **README and dependencies:** Setup, CPU/Python requirements, random seed, dataset location, and run commands are documented below.
- [x] **Two-page-class report:** The complete findings, preprocessing, architecture, parameter counts, settings, failure analysis, and limitations are in `report/final_research_report.md`.
- [x] **Saved results:** Curves, test-MSE metrics, checkpoint histories, and paired reconstructions are stored under `outputs/`.
- [x] **Presentation:** `docs/Autoencoder_Assignment_5_Slide_Presentation.pptx` contains the five-part assignment presentation, supported by saved notebook and output artifacts.
- [x] **Evidence and downstream interpretation:** The README and report distinguish reconstruction evidence from classification/retrieval claims and identify a separate labeled evaluation needed for downstream-task claims.

---

## 2. Research Objectives & Questions

**Primary Research Question:**
> *How small can a latent representation be before handwritten-digit reconstruction quality degrades noticeably?*

**Core & Extended Objectives:**
- **Official Assignment:** Train and evaluate three independent Autoencoders (`z_dim` $\in \{2, 8, 16\}$) from scratch on CPU without digit labels, using validation-only checkpointing and held-out test evaluation.
- **Bonus 1 (Linear vs. Nonlinear):** Test whether a 30-epoch nonlinear MLP Autoencoder outperforms analytical Linear PCA at identical representation dimensions (`2`, `8`, `16`).
- **Bonus 2 (Efficiency Trade-offs):** Quantify dimensional ratio (`64 / z_dim`), parameter count, checkpoint size in bytes, and CPU inference latency.
- **VAE Extension:** Implement a genuine Variational Autoencoder, separate deterministic posterior-mean (`mu`) reconstruction from stochastic sampling (`z`), and evaluate generative prior sampling.

---

## 3. Main Capabilities

- **Validated Data Pipeline:** Automated schema, missing-value, duplicate-ID, pixel-range, and split-isolation verification with a saved split manifest (`outputs/data/split_manifest.json`).
- **Modular Training & Checkpointing:** Deterministic seeding (`seed=42`), sample-weighted epoch MSE aggregation, earliest-tie lowest-validation-loss checkpoint selection, and saving of both `best` and `last` checkpoints.
- **9-Way Scientific Benchmarking:** Unified evaluation across `{Autoencoder, PCA, VAE}` $\times$ `{2D, 8D, 16D}` with saved JSON/CSV metrics and publication-quality Matplotlib figures.
- **Interactive Streamlit App:** Upload PNG/JPG images or browse held-out test samples, inspect `8×8` grayscale preprocessing, compare all three methods side-by-side, and sample stochastically from the VAE prior.

---

## 4. Project Architecture & Repository Structure

```text
Autoencoder-assignment/
├── app/                                 # Interactive Streamlit demonstration
│   ├── streamlit_app.py                 # Main 4-tab Streamlit entry point
│   ├── components/                      # UI panels (input, recon, gallery, metrics)
│   ├── services/                        # Pure-Python preprocessing, loaders, inference, viz
│   └── README.md
├── assets/
│   └── cover_image_autoencoder.gif      # Cover animation
├── data/                                # Original unmodified assignment materials
│   ├── Autoencoder_Intern_Assignment.pdf
│   ├── Autoencoder_Training.pptx
│   └── digits_autoencoder.csv
├── docs/                                # Consolidated project documentation and slide deck
│   ├── project_documentation.md         # Protocol, math, traceability, and run guide
│   └── Autoencoder_Assignment_5_Slide_Presentation.pptx
├── notebooks/
│   └── autoencoder_research_walkthrough.ipynb
├── outputs/
│   ├── checkpoints/                     # Backward-compatible AE best checkpoints
│   ├── data/split_manifest.json         # Authoritative split IDs
│   ├── figures/                         # All generated PNG figures
│   ├── histories/                       # Per-model 30-epoch JSON histories
│   ├── metrics/                         # Canonical JSON & CSV experiment metrics
│   └── models/                          # Best & last AE/VAE checkpoints + PCA .npz params
├── report/
│   └── final_research_report.md         # Extended AE vs. PCA vs. VAE research report
├── src/                                 # Core Python package
│   ├── config.py, reproducibility.py, data.py, model.py, metrics.py
│   ├── training.py, evaluation.py, visualization.py
│   ├── run_experiments.py, bonus.py, vae.py, compare_all.py
├── tests/                               # 22 passing tests across 8 modules
├── CHANGELOG.md
├── LICENSE
├── pyproject.toml
├── requirements.txt
└── README.md
```

---

## 5. Dataset Description

- **Source:** `data/digits_autoencoder.csv` (**1,797** samples × **66** columns).
- **Columns:** `sample_id` (unique `0–1796`), `split` (`train`, `validation`, `test`), and `pixel_00`–`pixel_63` (row-major $8 \times 8$ grayscale intensities in `[0, 16]`).
- **Quality Audit:** `0` missing values, `0` duplicate `sample_id`s, `0` ID overlap across splits, raw pixel mean `4.884`, std `6.017`, zero-pixel fraction `48.93%`.
- **Partitions (fixed in CSV; never re-split):**
  - `train`: **1,257** images (weight updates / PCA fitting)
  - `validation`: **270** images (best-checkpoint selection)
  - `test`: **270** images (held-out final evaluation only)
- **Preprocessing:** `sample_id` and `split` are separated as metadata and never enter any model. Pixels are cast to `float32` and normalized via $x_{\text{norm}} = x_{\text{orig}} / 16.0 \in [0.0, 1.0]$.

---

## 6. Methodology & Mathematical Foundations

### 6.1 Standard Autoencoder (`src/model.py`, `src/training.py`)
- **Architecture:** `64 -> 32 (ReLU) -> z_dim -> 32 (ReLU) -> 64 (Sigmoid)` for $z_{\text{dim}} \in \{2, 8, 16\}$.
- **Parameter Count:** $(64\cdot 32 + 32) + (32\cdot d + d) + (d\cdot 32 + 32) + (32\cdot 64 + 64) = 4224 + 65d$ $\rightarrow$ **4,354** (2D), **4,744** (8D), **5,264** (16D).
- **Reconstruction Objective:**
  $$\text{MSE}(\mathbf{x}, \hat{\mathbf{x}}) = \frac{1}{64N}\sum_{n=1}^{N}\sum_{k=1}^{64}(x_{n,k} - \hat{x}_{n,k})^2$$

### 6.2 Linear PCA Baseline (`src/bonus.py`, `src/compare_all.py`)
- **Method:** Orthogonal linear projection fitted **strictly on normalized `train` data** via SVD—no epochs, no backpropagation, no Adam, and no test leakage.
- **Projection & Reconstruction:** $\mathbf{z} = (\mathbf{x} - \bar{\mathbf{x}})W_d^\top$, $\hat{\mathbf{x}} = \mathbf{z}W_d + \bar{\mathbf{x}}$.

### 6.3 Variational Autoencoder (`src/vae.py`)
- **Probabilistic Encoder:** `Linear(64, 32) -> ReLU` followed by parallel heads $\mu = f_\mu(\mathbf{h})$ and $\log\sigma^2 = f_{\log\sigma^2}(\mathbf{h})$ in $\mathbb{R}^d$.
- **Reparameterization Trick:** $z = \mu + \sigma \odot \epsilon$, where $\sigma = \exp(0.5 \log\sigma^2)$ and $\epsilon \sim \mathcal{N}(0, I)$.
- **Decoder:** `Linear(d, 32) -> ReLU -> Linear(32, 64) -> Sigmoid`.
- **Parameter Count:** $4224 + 98d$ $\rightarrow$ **4,420** (2D), **5,008** (8D), **5,792** (16D).
- **Loss Function:**
  $$L_{\text{VAE}} = L_{\text{MSE}}(\mathbf{x}, \hat{\mathbf{x}}) + \beta \cdot D_{\text{KL}}\big(q(z \mid x) \parallel \mathcal{N}(0, I)\big), \qquad \beta = 0.002$$
  where $\beta = 0.002$ was fixed a priori (`src/config.py`, `src/vae.py`) and never tuned on the test set.
- **Deterministic vs. Stochastic Evaluation:** Deterministic evaluation uses the posterior mean $z = \mu$; stochastic evaluation uses sampled $z = \mu + \sigma \odot \epsilon$.

---

## 7. Experimental Protocol

| Setting | Autoencoder (Official) | VAE (Extension) | PCA (Bonus 1) |
|---|---|---|---|
| Bottleneck / Components | `2`, `8`, `16` | `2`, `8`, `16` | `2`, `8`, `16` |
| Epochs / Batch Size | `30` / `64` | `30` / `64` | Analytical SVD (single fit) |
| Optimizer / Learning Rate | `Adam` / `0.001` | `Adam` / `0.001` | N/A |
| Training Objective | `MSE` | `MSE + 0.002 * KL` | Exact $L_2$ variance maximization |
| Checkpoint Selection | Lowest Val MSE (earliest tie) | Lowest Val Recon MSE (earliest tie) | N/A |
| Random Seed / Device | `42` / `CPU` | `42` / `CPU` | `42` / `CPU` |

---

## 8. Quantitative Results

### 8.1 Official Autoencoder Results (`outputs/metrics/official_test_results.json`)

| Model | Params | Best Epoch | Best Val MSE | Held-Out Test MSE | Per-Image Median | Min / Max Test MSE |
|---|---:|---:|---:|---:|---:|---:|
| **Autoencoder-2D** | 4,354 | 30 | 0.056460 | **0.053107** | 0.052518 | 0.006290 / 0.121558 |
| **Autoencoder-8D** | 4,744 | 30 | 0.035463 | **0.032514** | 0.030306 | 0.007474 / 0.091784 |
| **Autoencoder-16D** | 5,264 | 30 | 0.036584 | **0.033670** | 0.031523 | 0.008444 / 0.087953 |

### 8.2 Complete 9-Way Comparison (`outputs/metrics/all_methods_comparison.json`)

| Method | Latent Dim | Test MSE (Det.) | Stochastic Test MSE | Params | Model Size | Train/Fit Time | Infer Batch (270 imgs)* | Extra |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **Autoencoder** | 2 | 0.053107 | N/A | 4,354 | 21,365 B | 5.755 s | 1.156 ms | Best val MSE: 0.056460 |
| **PCA** | 2 | **0.052502** | N/A | N/A | 1,570 B | 0.008 s | 0.927 ms | Explained var: 29.07% |
| **VAE** ($\beta=0.002$) | 2 | 0.057406 | 0.059418 | 4,420 | 22,149 B | 9.518 s | 3.151 ms | Val KL: 2.724 nats |
| **Autoencoder** | 8 | 0.032514 | N/A | 4,744 | 22,901 B | 5.731 s | 2.678 ms | Best val MSE: 0.035463 |
| **PCA** | 8 | **0.023802** | N/A | N/A | 3,130 B | 0.018 s | 0.869 ms | Explained var: 67.55% |
| **VAE** ($\beta=0.002$) | 8 | 0.035752 | 0.041661 | 5,008 | 24,453 B | 9.961 s | 4.183 ms | Val KL: 5.286 nats |
| **Autoencoder** | 16 | 0.033670 | N/A | 5,264 | 25,027 B | 6.723 s | 1.129 ms | Best val MSE: 0.036584 |
| **PCA** | 16 | **0.011161** | N/A | N/A | 5,210 B | 0.004 s | 0.689 ms | Explained var: 85.01% |
| **VAE** ($\beta=0.002$) | 16 | 0.037167 | 0.043810 | 5,792 | 27,669 B | 8.313 s | 2.121 ms | Val KL: 4.986 nats |

*\*Note on CPU timing: `all_methods_comparison.json` used `10` warm-up / `100` timed runs; `bonus2_efficiency_tradeoff.json` (`20` warm-up / `200` runs) measured `0.893 ms` (2D), `0.838 ms` (8D), and `1.015 ms` (16D) for the Autoencoder. Minor wall-clock differences reflect CPU scheduling and benchmark loop counts.*

### 8.3 Key Scientific Interpretations
- **Why PCA Outperformed the Trained Autoencoders on Test MSE:** By the Eckart–Young–Mirsky theorem, PCA analytically computes the globally optimal rank-$d$ linear subspace under $L_2$ MSE. In contrast, our MLP Autoencoder is trained via iterative Adam optimization for only 30 epochs through 32-unit ReLU/Sigmoid layers. **This does not establish universal superiority of PCA over nonlinear autoencoders**—deeper, wider, or convolutional autoencoders trained longer can surpass linear subspaces.
- **Why `8D` Beat `16D` in the 30-Epoch Autoencoder Run:** `AE-8D` (`0.032514`) slightly outperformed `AE-16D` (`0.033670`) under the frozen 30-epoch, `lr=0.001` budget, showing that wider bottlenecks add parameters (`5,264` vs. `4,744`) that do not automatically yield lower error without matched training horizon.
- **AE vs. VAE:** The VAE incurs a modest `~0.003–0.004` MSE trade-off due to KL regularization ($\beta=0.002$), which prevents posterior collapse (`2.72–5.29` nats) and structures a continuous latent space for prior sampling $z \sim \mathcal{N}(0, I)$.
- **Downstream Tasks:** Low reconstruction MSE does **not** demonstrate that latent vectors improve digit classification or retrieval; proving downstream utility requires a separate labeled evaluation (e.g., linear probe or k-NN retrieval).

---

## 9. Reconstruction Visualizations & Representation Efficiency

<p align="center">
  <img src="outputs/figures/all_methods_mse_comparison.png" alt="9-Way Test MSE Comparison" width="80%"/>
</p>

<p align="center">
  <img src="outputs/figures/learning_curves.png" alt="Autoencoder Learning Curves" width="95%"/>
</p>

<p align="center">
  <img src="outputs/figures/figure_b_failure_reconstructions.png" alt="Failure Analysis Reconstructions" width="90%"/>
</p>

<p align="center">
  <img src="outputs/figures/vae_learning_curves.png" alt="VAE Learning Curves" width="95%"/>
</p>

<p align="center">
  <img src="outputs/figures/all_methods_reconstructions.png" alt="All 9 Configurations Visual Comparison" width="95%"/>
</p>

**Representation Efficiency (Bonus 2, `outputs/metrics/bonus2_efficiency_tradeoff.json`):**
- `2D` (`32:1` dimensional ratio): `4,354` params | `21,365 B` | `0.053107` MSE | `0.893 ms` batch (`3.31 µs/img`)
- `8D` (`8:1` dimensional ratio): `4,744` params | `22,901 B` | `0.032514` MSE | `0.838 ms` batch (`3.10 µs/img`)
- `16D` (`4:1` dimensional ratio): `5,264` params | `25,027 B` | `0.033670` MSE | `1.015 ms` batch (`3.76 µs/img`)
- Moving from `2D` to `8D` adds `390` parameters (`+9.0%`) and `1,536 B` while reducing test MSE by **38.8%**. Note that `64 / z_dim` is a **dimensional ratio**, not disk file compression.

---

## 10. Streamlit Interactive Application

The interactive demonstration in [app/streamlit_app.py](app/streamlit_app.py) provides four tabs:
1. **Interactive Reconstruction:** Upload a PNG/JPG image (converted to grayscale, resized to `8×8`, scaled to `[0, 1]`, with optional intensity inversion and an explicit out-of-distribution notice) or select a held-out test sample; compare `Autoencoder`, `PCA`, and `VAE` (`posterior mean mu` vs. `stochastic sample z`) side-by-side; sample 8 novel outputs from $z \sim \mathcal{N}(0, I)$.
2. **Test Sample Gallery (All 9):** Inspect any test `sample_id` across all 9 configurations simultaneously.
3. **Saved Experiment Dashboard:** Dynamically reads saved JSON metrics and PNG figures from `outputs/`.
4. **Methodology & Latent Space:** Concise reference for linear, nonlinear deterministic, and probabilistic representations.

---

## 11. Installation, Reproduction, & Testing

### Environment Setup (Ubuntu Linux, Python 3.12)
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

### Execute Experiments, Notebook, & Streamlit
```bash
# 1. Run all 22 automated tests
.venv/bin/pytest -v

# 2. Run official Autoencoder experiments (2D, 8D, 16D)
.venv/bin/python -m src.run_experiments

# 3. Run Bonus 1 (PCA) & Bonus 2 (Efficiency)
.venv/bin/python -m src.bonus

# 4. Train & evaluate VAE-2, VAE-8, VAE-16
.venv/bin/python -m src.vae

# 5. Run 9-way comparison & generate comparison figures
.venv/bin/python -m src.compare_all

# 6. Execute the walkthrough notebook from a fresh kernel
.venv/bin/jupyter nbconvert --to notebook --execute --inplace notebooks/autoencoder_research_walkthrough.ipynb

# 7. Launch the Streamlit interactive application
.venv/bin/streamlit run app/streamlit_app.py
```

### Verification Status
- **Automated Tests:** `.venv/bin/pytest -q` — **22 passed, 0 failed** across 8 test modules (`test_data.py`, `test_model.py`, `test_metrics.py`, `test_training.py`, `test_evaluation.py`, `test_bonus.py`, `test_vae.py`, `test_streamlit_pipeline.py`).

---

## 12. Documentation and Reports

- [Consolidated project documentation](docs/project_documentation.md)
- [Complete research report](report/final_research_report.md)
- [Five-part presentation deck](docs/Autoencoder_Assignment_5_Slide_Presentation.pptx)

---

## 13. AI and External Assistance Disclosure

Automated coding assistance was used to help organize, verify, and document this project. External code or AI-assisted contributions must be disclosed according to the policy announced for the assignment release. The implementation also uses the supplied dataset and assignment materials, PyTorch, scikit-learn, pandas, NumPy, Matplotlib, and Streamlit. All numerical findings should be verified from saved outputs and test execution before submission.

---

## 14. References & Acknowledgements

This project adheres to the highest standards of academic integrity. The ideas, algorithms, and methodologies implemented in this repository are based on the following sources:

1. **Autoencoders:** Hinton, G. E., & Salakhutdinov, R. R. (2006). Reducing the Dimensionality of Data with Neural Networks. *Science*, 313(5786), 504-507. [Link](https://www.science.org/doi/10.1126/science.1127647)
2. **Principal Component Analysis:** Jolliffe, I. T. (2002). Principal Component Analysis. *Springer Series in Statistics*. [Link](https://link.springer.com/book/10.1007/b98835)
3. **Variational Autoencoders:** Kingma, D. P., & Welling, M. (2014). Auto-Encoding Variational Bayes. *arXiv preprint arXiv:1312.6114*. [Link](https://arxiv.org/abs/1312.6114)
4. **Eckart–Young–Mirsky Theorem:** Golub, G. H., & Van Loan, C. F. (2012). Matrix Computations (4th ed.). Johns Hopkins University Press. [Link](https://www.jhupbooks.com/page/detail/Matrix-Computations/?K=9781421407944)

We acknowledge the use of the following software and libraries in the development and testing of this project:

- **Programming Language:** Python 3.12
- **Deep Learning Framework:** PyTorch 2.16.0+cpu
- **Data Science Libraries:** NumPy, pandas, scikit-learn
- **Visualization Libraries:** Matplotlib
- **Web Application Framework:** Streamlit
- **Testing Framework:** pytest

We also thank the contributors and maintainers of these projects for their invaluable work.
