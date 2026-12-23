# Presentation Slide Blueprint: Autoencoder vs. PCA vs. VAE

This document provides a complete, evidence-based 17-slide blueprint for presenting the project. Every metric and figure path corresponds directly to verified files in this repository.

---

## Slide 1 — Research Problem: How Small Can a Representation Be?
- **Main Objective:** Introduce the central research question and real-world motivation for compact representations.
- **Key Content:**
  - Can an 8×8 handwritten digit (64 pixel values) be compressed into **2, 8, or 16 numbers** and still be reconstructed faithfully?
  - Trade-off between **representation compactness** (`32:1`, `8:1`, `4:1` dimensional ratios) and **reconstruction fidelity**.
  - Unsupervised setting: **no digit class labels** are provided.
- **Recommended Visual:** `assets/cover_image_autoencoder.gif` or `outputs/figures/dataset_samples.png`.
- **Speaker Notes:** Open with the core question from the assignment: if we can only keep a handful of numbers per image, what information survives and what breaks? Emphasize that no digit labels (`0–9`) are used anywhere.
- **Transition:** Let's look at the concrete objectives that guide our experiments.

---

## Slide 2 — Motivation and Objectives
- **Main Objective:** Separate the mandatory official assignment from the bonus/extended research.
- **Key Content:**
  - **Official Assignment:** Build and compare three independent fully connected Autoencoders (`2D`, `8D`, `16D`) under identical frozen settings.
  - **Bonus 1 (Linear Baseline):** Benchmark against analytical Linear PCA at `2D`, `8D`, `16D`.
  - **Bonus 2 (Efficiency):** Quantify parameter count, checkpoint size, and CPU inference latency.
  - **Extended Research:** Implement a genuine Variational Autoencoder (`VAE-2`, `VAE-8`, `VAE-16`) and an interactive **Streamlit** demonstration.
- **Speaker Notes:** Be transparent about scope: first we satisfy 100% of the official assignment under strict protocol, then we extend the study to linear vs. nonlinear vs. probabilistic representation learning.
- **Transition:** Next, let's examine the dataset and how it is prepared.

---

## Slide 3 — Dataset and Preprocessing
- **Main Objective:** Establish data integrity, partitioning, and normalization.
- **Key Content:**
  - Source: `data/digits_autoencoder.csv` (**1,797** images, **66** columns).
  - Metadata: `sample_id` (unique `0–1796`) and `split` (`train`: `1,257`, `validation`: `270`, `test`: `270`) — **never fed to the model**.
  - Features: `pixel_00`–`pixel_63` in row-major order ($8 \times 8$), integer `[0, 16]`, `0` missing values, `0` duplicate IDs.
  - Preprocessing: cast to `float32`, normalize via $x_{\text{norm}} = x_{\text{orig}} / 16.0 \in [0, 1]$.
- **Recommended Figure:** `outputs/figures/dataset_samples.png`.
- **Important Metrics:** Mean raw pixel `4.884`, std `6.017`, zero-pixel fraction `48.93%`.
- **Speaker Notes:** Highlight that row-major flattening is a lossless bijection for pixel values, and dividing by 16 aligns the inputs with the decoder's `Sigmoid` output range.
- **Transition:** Without class labels, how does the model know what to learn?

---

## Slide 4 — Learning Without Labels
- **Main Objective:** Explain self-supervised reconstruction and MSE loss.
- **Key Content:**
  - The normalized input vector $\mathbf{x} \in [0, 1]^{64}$ itself serves as the target.
  - The bottleneck $z \in \mathbb{R}^d$ ($d < 64$) prevents an identity copy, forcing the network to capture recurring stroke structure.
  - **Objective (MSE):**
    $$\text{MSE} = \frac{1}{64N} \sum_{n=1}^{N} \sum_{k=1}^{64} (x_{n,k} - \hat{x}_{n,k})^2$$
- **Speaker Notes:** Walk through the Slide 6 intuition: compare input and reconstruction pixel-by-pixel, square the differences, and average over all 64 pixels and all images.
- **Transition:** Let's see the exact neural architecture that implements this bottleneck.

---

## Slide 5 — Fully Connected Autoencoder Architecture
- **Main Objective:** Present layer dimensions, activations, and parameter counts.
- **Key Content:**
  - Symmetric MLP: `64 -> 32 (ReLU) -> z_dim -> 32 (ReLU) -> 64 (Sigmoid)`.
  - Encoder: `Linear(64, 32)` + `ReLU` + `Linear(32, z_dim)`.
  - Decoder: `Linear(z_dim, 32)` + `ReLU` + `Linear(32, 64)` + `Sigmoid`.
  - Analytical parameter formula: $4224 + 65 \cdot z_{\text{dim}}$.
- **Important Metrics:** `2D = 4,354` params | `8D = 4,744` params | `16D = 5,264` params.
- **Speaker Notes:** Explain why hidden layers use `ReLU` (nonlinearity without upper bound), the bottleneck is linear (allows positive and negative coordinates), and the output uses `Sigmoid` (bounds pixels to `(0, 1)`).
- **Transition:** To compare `2D`, `8D`, and `16D` fairly, we must hold all other factors constant.

---

## Slide 6 — Experimental Design and Reproducibility
- **Main Objective:** Show strict experimental control and zero test-set leakage.
- **Key Content:**
  - Controlled settings: `30` epochs, batch size `64`, `Adam` (`lr = 0.001`), `MSELoss`, `CPU`, random seed `42`.
  - Each model initialized independently from scratch (`set_seed(42)`).
  - `validation` split (`270` images) selects the best checkpoint (earliest epoch on exact ties) under `model.eval()` + `torch.no_grad()`.
  - `test` split (`270` images) remains strictly held out until all models are frozen; both `best` and `last` checkpoints saved.
- **Speaker Notes:** Emphasize that changing only `z_dim` isolates bottleneck capacity as the sole independent variable, and saving `best` vs. `last` prevents test leakage.
- **Transition:** Let's inspect how the three bottlenecks behave across 30 epochs.

---

## Slide 7 — Bottleneck Comparison: 2D, 8D, and 16D Learning Curves
- **Main Objective:** Compare convergence and validation selection across the three runs.
- **Key Content:**
  - All three models decrease smoothly in train and validation MSE across all 30 epochs; **Epoch 30** is selected as best for all three.
  - `2D` plateaus around `0.0565` validation MSE; `8D` drops sharply to `0.0355`; `16D` reaches `0.0366`.
- **Recommended Figure:** `outputs/figures/learning_curves.png`.
- **Important Metrics:** Best Val MSE: `2D = 0.056460`, `8D = 0.035463`, `16D = 0.036584`.
- **Speaker Notes:** Point out that there is no overfitting divergence in any run, and note the surprising empirical finding: `8D` slightly beats `16D` at epoch 30.
- **Transition:** Let's check whether this pattern holds on the held-out test set.

---

## Slide 8 — Quantitative Reconstruction Results (Official Test Split)
- **Main Objective:** Report held-out test MSE and per-image error statistics.
- **Key Content:**

| Model | Params | Best Epoch | Test MSE | Per-Img Mean | Per-Img Median | Min / Max |
|---|---:|---:|---:|---:|---:|---:|
| **AE-2D** | 4,354 | 30 | **0.053107** | 0.053107 | 0.052518 | 0.006290 / 0.121558 |
| **AE-8D** | 4,744 | 30 | **0.032514** | 0.032514 | 0.030306 | 0.007474 / 0.091784 |
| **AE-16D** | 5,264 | 30 | **0.033670** | 0.033670 | 0.031523 | 0.008444 / 0.087953 |

- **Recommended Figure:** `outputs/figures/test_mse_by_dimension.png`.
- **Speaker Notes:** Moving from `2D` to `8D` reduces test MSE by **38.8%**. Under a fixed 30-epoch, 32-hidden-unit budget, `16D` does not outperform `8D`—demonstrating that larger bottlenecks require matched optimization capacity.
- **Transition:** Numbers tell only half the story; let's inspect the actual reconstructed digits.

---

## Slide 9 — Qualitative Reconstruction and Failure Analysis
- **Main Objective:** Visualize reference reconstructions and diagnose the two worst `2D` failures.
- **Key Content:**
  - **Figure A (Fixed Reference IDs `5` and `13`):** `2D` blurs stroke loops (`ID 5`: `0.0790`, `ID 13`: `0.0487`); `8D` (`0.0412`, `0.0196`) and `16D` (`0.0461`, `0.0251`) sharpen strokes.
  - **Figure B (Worst 2D Failures — IDs `1572` and `732`):**
    - `ID 1572` (`2D = 0.1216`, `8D = 0.0805`, `16D = 0.0737`): bright upper-right strokes lost by `2D` (`max |error| = 0.87`).
    - `ID 732` (`2D = 0.1086`, `8D = 0.0494`, `16D = 0.0375`): prominent horizontal crossbar smeared by `2D`, recovered by `8D`/`16D`.
- **Recommended Figures:** `outputs/figures/figure_a_reference_reconstructions.png` and `outputs/figures/figure_b_failure_reconstructions.png`.
- **Speaker Notes:** Explain *why* `2D` fails on `1572` and `732`: with only two numbers, it preserves central average ink density and discards off-center or sharp local strokes.
- **Transition:** Next, how does a nonlinear Autoencoder compare against classical linear PCA?

---

## Slide 10 — Bonus 1: PCA Methodology and Comparison
- **Main Objective:** Compare nonlinear Autoencoders against analytical Linear PCA at `2D`, `8D`, `16D`.
- **Key Content:**
  - PCA is **not** a neural network and does **not** train for 30 epochs—it computes an exact orthogonal linear projection $\mathbf{z} = (\mathbf{x} - \bar{\mathbf{x}})W_d^\top$, $\hat{\mathbf{x}} = \mathbf{z} W_d + \bar{\mathbf{x}}$ fitted **strictly on `train`**.
  - **Test MSE Comparison:** `2D` (`PCA 0.052502` vs `AE 0.053107`), `8D` (`PCA 0.023802` vs `AE 0.032514`), `16D` (`PCA 0.011161` vs `AE 0.033670`).
  - PCA explained variance: `29.07%` (2D), `67.55%` (8D), `85.01%` (16D).
- **Recommended Figures:** `outputs/figures/bonus1_pca_vs_autoencoder.png` and `outputs/figures/ae_vs_pca_reconstructions.png`.
- **Speaker Notes:** Explain via the **Eckart–Young–Mirsky theorem** why PCA wins on $L_2$ MSE here: SVD finds the exact rank-$d$ linear optimum, whereas a 30-epoch, 32-unit MLP has not surpassed it. Carefully note this does *not* prove PCA is universally better for deeper/convolutional or longer-trained networks.
- **Transition:** Beyond MSE, how do representation size, parameters, and latency trade off?

---

## Slide 11 — Bonus 2: Representation Efficiency and Trade-offs
- **Main Objective:** Quantify dimensional ratio (`64 / z_dim`), model size, and CPU latency.
- **Key Content:**
  - `2D` (`32:1` ratio): `4,354` params, `21,365 B`, `0.053107` MSE, `0.89 ms` batch (`3.31 µs/img`, 200 runs).
  - `8D` (`8:1` ratio): `4,744` params, `22,901 B`, `0.032514` MSE, `0.84 ms` batch (`3.10 µs/img`, 200 runs).
  - `16D` (`4:1` ratio): `5,264` params, `25,027 B`, `0.033670` MSE, `1.01 ms` batch (`3.76 µs/img`, 200 runs).
  - Note: `64 / z_dim` is a **dimensional ratio**, not disk file compression (decoder weights are still required).
- **Recommended Figure:** `outputs/figures/bonus2_efficiency_tradeoff.png`.
- **Speaker Notes:** Emphasize that `8D` is the clear sweet spot for this architecture: `+390` parameters (`+9%`) buys a `38.8%` MSE reduction with sub-millisecond batch inference.
- **Transition:** Now let's extend from deterministic compression to probabilistic generative modeling with a VAE.

---

## Slide 12 — Variational Autoencoder (VAE) Architecture
- **Main Objective:** Explain the probabilistic encoder, reparameterization trick, and KL-regularized loss.
- **Key Content:**
  - Encoder outputs Gaussian posterior parameters: $\mu = f_\mu(\mathbf{x})$ and $\log \sigma^2 = f_{\log \sigma^2}(\mathbf{x})$.
  - **Reparameterization Trick:** $z = \mu + \sigma \odot \epsilon$, where $\sigma = \exp(0.5 \log \sigma^2)$ and $\epsilon \sim \mathcal{N}(0, I)$, enabling backpropagation through sampling.
  - **VAE Objective:** $L_{\text{VAE}} = L_{\text{MSE}}(\mathbf{x}, \hat{\mathbf{x}}) + \beta \cdot D_{\text{KL}}(q(z|x) \parallel \mathcal{N}(0, I))$ with $\beta = 0.002$ fixed a priori.
  - Parameters: `4,420` (2D), `5,008` (8D), `5,792` (16D).
- **Recommended Figure:** `outputs/figures/vae_learning_curves.png`.
- **Speaker Notes:** Contrast deterministic AE (`x -> z`) with probabilistic VAE (`x -> distribution`). Explain $\beta$: larger $\beta$ enforces a smoother standard-normal latent space at the cost of higher reconstruction MSE.
- **Transition:** Let's examine how the VAE behaves in reconstruction and generation.

---

## Slide 13 — VAE Reconstruction and Generative Capabilities
- **Main Objective:** Distinguish deterministic (`mu`) vs. stochastic (`z`) evaluation and prior sampling.
- **Key Content:**
  - Deterministic posterior mean ($z = \mu$) test MSE: `VAE-2D = 0.057406`, `VAE-8D = 0.035752`, `VAE-16D = 0.037167`.
  - Stochastic sampling ($z = \mu + \sigma \odot \epsilon$) test MSE: `0.059418` (2D), `0.041661` (8D), `0.043810` (16D).
  - Healthy KL divergence (`2.72`, `5.29`, `4.99` nats) confirms no posterior collapse.
  - Prior sampling $z \sim \mathcal{N}(0, I) \to D(z)$ generates novel digit-like patterns (stochastic, not guaranteed crisp).
- **Recommended Figure:** `outputs/figures/all_methods_reconstructions.png`.
- **Speaker Notes:** Explain why deterministic `mu` has lower MSE than stochastic `z`, and why KL regularization trades ~0.003–0.004 MSE for generative structure.
- **Transition:** Let's see all nine configurations side by side—and demonstrate them live.

---

## Slide 14 — Streamlit Interactive Demonstration
- **Main Objective:** Showcase the live interactive demonstration built in `app/streamlit_app.py`.
- **Key Content:**
  - Launch command: `.venv/bin/streamlit run app/streamlit_app.py`.
  - Features: PNG/JPG upload with explicit `8×8` grayscale preprocessing & intensity inversion, test-sample selector, side-by-side AE/PCA/VAE comparison, VAE `mu` vs. stochastic `z` toggle, prior sampling, 9-way gallery, and saved-metrics dashboard.
  - Clear out-of-distribution notice for arbitrary uploaded photos.
- **Speaker Notes:** During the live demo (8–12 min slot), select a held-out test digit (`ID 5` or `ID 1572`), compare `2D` vs `8D` across AE, PCA, and VAE, and draw stochastic prior samples from `VAE-8D`.
- **Transition:** Stepping back, what are our overall scientific findings?

---

## Slide 15 — Overall Findings and Research Interpretation
- **Main Objective:** Synthesize the 9-way comparison across Linear, Nonlinear Deterministic, and Probabilistic models.
- **Key Content:**

| Method | 2D Test MSE | 8D Test MSE | 16D Test MSE | Primary Strength |
|---|---:|---:|---:|---|
| **PCA (Linear)** | **0.052502** | **0.023802** | **0.011161** | Exact analytical $L_2$ optimality & tiny size (`1.5–5.2 KB`) |
| **Autoencoder (MLP)** | 0.053107 | 0.032514 | 0.033670 | Nonlinear mapping; `8D` cuts `2D` error by `38.8%` |
| **VAE ($\beta=0.002$)** | 0.057406 | 0.035752 | 0.037167 | Regularized Gaussian latent space + generative sampling |

- **Recommended Figure:** `outputs/figures/all_methods_mse_comparison.png`.
- **Speaker Notes:** Let the evidence speak: PCA wins on $L_2$ MSE in this regime; `8D` is the best neural bottleneck; VAE enables generation at a small MSE cost.
- **Transition:** Let's be candid about what this study does *not* establish.

---

## Slide 16 — Limitations and Future Directions
- **Main Objective:** State methodological boundaries and next research steps.
- **Key Content:**
  - **Training budget:** Fixed 30 epochs and 32-unit hidden layers limit MLP convergence relative to analytical PCA.
  - **Loss & architecture:** Pixel-wise MSE favors blurry averages; convolutional layers could exploit 2D spatial locality.
  - **Downstream utility:** Low reconstruction MSE does **not** prove latent vectors improve digit classification or retrieval—that requires a separate labeled evaluation (linear probe or k-NN retrieval).
  - **OOD inputs:** Uploaded photos outside $8 \times 8$ centered digits are out-of-distribution.
- **Speaker Notes:** Anticipate Q&A by explicitly stating that without digit labels, we cannot claim classification accuracy—we would need a separate supervised probe on frozen latent codes.
- **Transition:** Let's conclude and open the floor for questions.

---

## Slide 17 — Conclusion and Questions
- **Main Objective:** Deliver a crisp takeaway and invite technical Q&A.
- **Key Content:**
  - **Answer to Research Question:** For this MLP architecture, `2D` (`32:1`) is overly restrictive and loses off-center/crossbar strokes, while **`8D` (`8:1`)** captures most digit structure cleanly (`0.032514` AE MSE).
  - **Reproducibility:** `22/22` automated `pytest` checks pass; 37-cell notebook executes cleanly from a fresh kernel; Streamlit demo verified.
  - **Artifacts:** `notebooks/autoencoder_research_walkthrough.ipynb`, `app/streamlit_app.py`, `report/final_research_report.md`.
- **Speaker Notes:** Summarize in two sentences, thank the evaluators, and transition to live demo / Q&A using `docs/evaluation_qa.md`.
