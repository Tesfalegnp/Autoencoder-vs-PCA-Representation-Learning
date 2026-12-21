# Learning Without Labels: Handwritten-Digit Autoencoder Report

## 1. Introduction & Research Objective
This report investigates unsupervised representation learning on unlabeled handwritten digits (`digits_autoencoder.csv`). Using a fully connected autoencoder, we address the core research question: **How small can the latent representation be before reconstruction quality degrades noticeably?** We compare bottleneck dimensions $d \in \{2, 8, 16\}$ under identical training conditions.

## 2. Dataset & Preprocessing
The supplied dataset contains **1,797** $8 \times 8$ grayscale digit images across three fixed partitions: **1,257** `train`, **270** `validation`, and **270** `test`. Each row provides `sample_id`, `split`, and 64 integer pixels (`pixel_00`–`pixel_63`) in `[0, 16]` in row-major order, with zero missing values and zero duplicate IDs. Digit labels are omitted.

Preprocessing separates `sample_id` and `split` metadata from the 64 pixel features, casts pixels to `float32`, and normalizes them to $[0, 1]$ via $x_{\text{norm}} = x_{\text{orig}} / 16.0$. Metadata is never passed to the neural network.

## 3. Model Architecture & Parameter Counts
All three models share the symmetric architecture `64 -> 32 -> z_dim -> 32 -> 64`:
- **Encoder:** `Linear(64, 32)` $\to$ `ReLU` $\to$ `Linear(32, z_dim)`
- **Decoder:** `Linear(z_dim, 32)` $\to$ `ReLU` $\to$ `Linear(32, 64)` $\to$ `Sigmoid`

Total trainable parameters follow $4224 + 65 \cdot z_{\text{dim}}$:
- **2D:** **4,354** parameters
- **8D:** **4,744** parameters
- **16D:** **5,264** parameters

## 4. Mathematical Objective & Training Methodology
Because labels are absent, the normalized input $\mathbf{x}$ is the target, minimizing pixel-wise Mean Squared Error:
$$\text{MSE} = \frac{1}{64N} \sum_{n=1}^{N} \sum_{k=1}^{64} (x_{n,k} - \hat{x}_{n,k})^2$$
Each model was trained independently from scratch on CPU using **Adam** (`lr = 0.001`), **30 epochs**, **batch size 64**, and **random seed 42**. Training batches executed `zero_grad() -> forward -> loss -> backward() -> step()`, while validation ran under `model.eval()` and `torch.no_grad()`. The checkpoint with the lowest validation MSE (earliest epoch on ties) was selected before touching the test set.

## 5. Official Experimental Results

| Model | Params | Best Val Epoch | Best Val MSE | Test MSE | Per-Image Std | Min / Max Test MSE |
|---|---:|---:|---:|---:|---:|---:|
| **2D** | 4,354 | 30 | 0.056460 | **0.053107** | 0.019675 | 0.006290 / 0.121558 |
| **8D** | 4,744 | 30 | 0.035463 | **0.032514** | 0.013726 | 0.007474 / 0.091784 |
| **16D** | 5,264 | 30 | 0.036584 | **0.033670** | 0.014341 | 0.008444 / 0.087953 |

- **Learning Curves (`outputs/figures/learning_curves.png`):** All three models converged smoothly over 30 epochs without overfitting; epoch 30 was selected for every model.
- **Fixed Reference Digits (`outputs/figures/figure_a_reference_reconstructions.png`):** On the two smallest test IDs (`5` and `13`), 2D blurs stroke loops (`0.0790` / `0.0487`), whereas 8D (`0.0412` / `0.0196`) and 16D (`0.0461` / `0.0251`) preserve stroke geometry.
- **Two Failure Analyses (`outputs/figures/figure_b_failure_reconstructions.png`):**
  1. **`sample_id = 1572`** (`2D MSE = 0.1216`, `8D = 0.0805`, `16D = 0.0737`): Features bright strokes shifted into the upper-right corner and a sharp lower tail. The 2D bottleneck collapses toward a centered average, losing upper-right intensity (`max |error| = 0.87`).
  2. **`sample_id = 732`** (`2D MSE = 0.1086`, `8D = 0.0494`, `16D = 0.0375`): Contains a prominent horizontal crossbar and upper-right stroke that 2D smears out, while 8D and 16D recover the crossbar.

Interestingly, **8D slightly outperformed 16D** (`0.032514` vs `0.033670`) under the fixed 30-epoch budget, showing that a larger bottleneck does not automatically yield lower error without sufficient optimization steps or capacity.

## 6. Bonus Extensions
1. **Linear PCA vs. Nonlinear Autoencoder (`outputs/figures/bonus1_pca_vs_autoencoder.png`):** Fitting `PCA` on the training split only yielded test MSEs of **0.052502 (2D)**, **0.023802 (8D)**, and **0.011161 (16D)**. Under this 30-epoch, 32-hidden-unit protocol, linear PCA outperformed the autoencoder because PCA solves the $L_2$ projection problem analytically (Eckart–Young–Mirsky theorem), whereas the MLP autoencoder is limited by 30 epochs of gradient descent and Sigmoid/32-unit capacity.
2. **Representation Efficiency (`outputs/figures/bonus2_efficiency_tradeoff.png`):** Moving from 2D (`32:1` ratio, `21,301` B) to 8D (`8:1` ratio, `22,837` B) cuts test MSE by **38.8%** for only `390` extra parameters; 16D (`4:1` ratio, `24,963` B) adds `520` more parameters with no 30-epoch MSE gain.

## 7. Limitations & Downstream Claims
- **Limitations:** 30-epoch training ceiling, 32-unit hidden layers, MSE blurring bias, and no spatial convolutions.
- **Downstream Tasks:** Low reconstruction MSE alone does **not** prove latent vectors improve digit classification or retrieval; that would require a separate labeled evaluation (e.g., training a linear probe on frozen latent codes or measuring k-NN retrieval precision).

## 8. References & AI Assistance Disclosure
- **References:** `data/Autoencoder_Intern_Assignment.pdf`, `data/Autoencoder_Training.pptx`, scikit-learn Digits dataset, PyTorch optimization documentation.
- **AI Assistance Disclosure:** Implementation, testing, notebook construction, and report drafting were assisted by an AI coding agent (Antigravity / Gemini) under human direction, with all metrics and figures generated by executing the project code on `digits_autoencoder.csv`.
