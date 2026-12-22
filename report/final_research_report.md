# Final Research Report: Autoencoder vs. PCA vs. Variational Autoencoder on Handwritten Digits

## 1. Executive Summary
This study evaluates three representation-learning paradigms—**deterministic nonlinear Autoencoders (AE)**, **analytical linear Principal Component Analysis (PCA)**, and **probabilistic Variational Autoencoders (VAE)**—across three bottleneck dimensions ($d \in \{2, 8, 16\}$) on `1,797` unlabeled $8 \times 8$ handwritten digits (`digits_autoencoder.csv`). Under a controlled CPU protocol (30 epochs, batch size 64, Adam `lr = 0.001`, seed 42, earliest-tie validation checkpointing), **Linear PCA** achieved the lowest held-out test MSE (`0.052502`, `0.023802`, `0.011161`), **Autoencoder-8D** achieved the best neural reconstruction (`0.032514`), and **VAE-8D** achieved `0.035752` while regularizing a continuous Gaussian latent space for stochastic generation.

## 2. Research Problem & Objectives
- **Core Question:** How small can a latent representation be before handwritten-digit reconstruction degrades noticeably?
- **Official Assignment Objectives:** Train and evaluate `2D`, `8D`, and `16D` fully connected Autoencoders without digit labels; analyze fixed reference and failure cases.
- **Extended Research Objectives:** Benchmark against linear PCA, implement and evaluate a genuine Variational Autoencoder (`VAE-2`, `VAE-8`, `VAE-16`), and deliver an interactive Streamlit demonstration.

## 3. Dataset Description & Preprocessing
- **Source:** `data/digits_autoencoder.csv` (`1,797` rows × `66` columns; `0` missing values; `0` duplicate `sample_id`s).
- **Fixed Partitions:** `train` (`1,257`), `validation` (`270`), `test` (`270`), with zero `sample_id` overlap (`outputs/data/split_manifest.json`).
- **Preprocessing:** `sample_id` and `split` are excluded from model inputs; `pixel_00`–`pixel_63` (integers `0–16`) are cast to `float32` and divided by `16.0` to `[0, 1]`.

## 4. Experimental Methodology
### 4.1 Official Autoencoder (`src/model.py`, `src/training.py`)
- Architecture: `64 -> 32 (ReLU) -> z_dim -> 32 (ReLU) -> 64 (Sigmoid)`.
- Parameters: `4,354` (2D), `4,744` (8D), `5,264` (16D).
- Training: 30 epochs, batch size 64, Adam (`lr = 0.001`), MSE loss, seed 42, CPU. Both `best` (lowest val MSE) and `last` checkpoints saved.

### 4.2 PCA Baseline (`src/bonus.py`, `src/compare_all.py`)
- Linear orthogonal projection fitted **strictly on `train`** (`1,257` samples) via SVD—no epochs, no backpropagation, no test leakage.

### 4.3 Variational Autoencoder (`src/vae.py`)
- Architecture: `64 -> 32 (ReLU)` shared encoder producing $\mu \in \mathbb{R}^d$ and $\log\sigma^2 \in \mathbb{R}^d$; reparameterization $z = \mu + \exp(0.5\log\sigma^2)\odot\epsilon$; symmetric `d -> 32 (ReLU) -> 64 (Sigmoid)` decoder.
- Parameters: `4,420` (2D), `5,008` (8D), `5,792` (16D).
- Loss: $L_{\text{VAE}} = L_{\text{MSE}}(\mathbf{x}, \hat{\mathbf{x}}) + \beta D_{\text{KL}}(q(z|x)\parallel\mathcal{N}(0,I))$ with $\beta = 0.002$ fixed a priori.
- Evaluation reports both deterministic posterior mean ($z = \mu$) and stochastic sampling ($z = \mu + \sigma \odot \epsilon$).

## 5. Comprehensive 9-Way Experimental Results (270 Held-Out Test Digits)

| Method | Latent Dim | Test MSE | Parameters | Model Size (B) | Train/Fit Time (s) | Inference Batch (ms) | Notes |
|---|---:|---:|---:|---:|---:|---:|---|
| Autoencoder | 2 | **0.053107** | 4,354 | 21,365 | 4.078 | 0.867 | Best ep 30 (val 0.056460) |
| PCA | 2 | **0.052502** | N/A | 1,570 | 0.066 | 0.712 | 29.07% explained variance |
| VAE | 2 | **0.057406** | 4,420 | 22,149 | 6.281 | 1.766 | Stochastic MSE: 0.059418 |
| Autoencoder | 8 | **0.032514** | 4,744 | 22,901 | 5.881 | 1.217 | Best ep 30 (val 0.035463) |
| PCA | 8 | **0.023802** | N/A | 3,130 | 0.007 | 0.675 | 67.55% explained variance |
| VAE | 8 | **0.035752** | 5,008 | 24,453 | 6.279 | 1.661 | Stochastic MSE: 0.041661 |
| Autoencoder | 16 | **0.033670** | 5,264 | 25,027 | 5.305 | 0.842 | Best ep 30 (val 0.036584) |
| PCA | 16 | **0.011161** | N/A | 5,210 | 0.025 | 0.828 | 85.01% explained variance |
| VAE | 16 | **0.037167** | 5,792 | 27,669 | 6.575 | 1.815 | Stochastic MSE: 0.043810 |

- **Key Figures:** `outputs/figures/all_methods_mse_comparison.png`, `outputs/figures/learning_curves.png`, `outputs/figures/vae_learning_curves.png`, `outputs/figures/all_methods_reconstructions.png`, `outputs/figures/figure_b_failure_reconstructions.png`.

## 6. Comparative Analysis
1. **Why PCA Won on L2 Pixel MSE:** By the Eckart–Young–Mirsky theorem, PCA computes the globally optimal rank-$d$ linear subspace under $L_2$ error analytically. A 30-epoch MLP with 32 hidden units and Sigmoid saturation has not yet exceeded that linear bound on 64-D digits.
2. **AE vs. VAE:** The VAE incurs a modest reconstruction penalty (`~0.003–0.004` MSE) due to KL regularization ($\beta = 0.002$), which prevents posterior collapse (KL stabilizes at `2.72`, `5.29`, `4.99` nats) and enables prior sampling $z \sim \mathcal{N}(0, I)$.
3. **Failure Cases (`ID 1572`, `ID 732`):** The 2D bottleneck loses off-center upper-right strokes (`ID 1572`: `0.121558`) and horizontal crossbars (`ID 732`: `0.108579`); 8D and 16D recover these structures.

## 7. Interactive Streamlit Demonstration & Testing
- **Streamlit App (`app/streamlit_app.py`):** Supports test-sample selection, PNG/JPG upload with explicit `8×8` grayscale preprocessing and optional intensity inversion, side-by-side AE/PCA/VAE comparison, VAE prior sampling, and a live metrics dashboard reading saved JSONs.
- **Automated Verification (`tests/`):** **22 passed** across 8 test modules covering data, AE, PCA, VAE, and the Streamlit inference pipeline.

## 8. Limitations & Reproducibility
- **Limitations:** Fixed 30-epoch budget, 32-unit MLP capacity, MSE blurring bias, and no downstream supervised classification evaluation (cannot claim latent vectors improve classification without a separate labeled probe). Arbitrary uploaded photographs are out-of-distribution for an $8 \times 8$ digit model.
- **Reproduction:** `.venv/bin/pytest -v`, `.venv/bin/python -m src.run_experiments`, `.venv/bin/python -m src.vae`, `.venv/bin/python -m src.compare_all`, `.venv/bin/streamlit run app/streamlit_app.py`.
