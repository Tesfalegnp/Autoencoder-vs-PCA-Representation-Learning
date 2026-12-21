# Technical Evaluation & Defense Q&A (21 Questions)

Prepared for the 12–18 minute technical Q&A session. Each answer includes a concise speaking summary, deeper technical context, mathematical framing where relevant, and concrete evidence from our actual runs.

---

### 1. Why can an autoencoder train without digit labels?
- **Speaking:** Because the normalized input image itself serves as the target; the network learns by minimizing how much its reconstruction differs from the original pixels.
- **Technical:** This is self-supervised/unsupervised learning. By forcing a 64-D input through a smaller bottleneck $d < 64$, the model must discover recurring stroke patterns to reconstruct the input.
- **Math:** $\mathcal{L}(\mathbf{x}, \hat{\mathbf{x}}) = \frac{1}{64}\sum_{k=1}^{64}(x_k - \hat{x}_k)^2$ — no class label $y$ appears anywhere.
- **Implementation:** `src/data.py` separates `sample_id` and `split` into metadata and passes only `TensorDataset(features)` to `DataLoader`.

### 2. What is the difference between the encoder and the decoder?
- **Speaking:** The encoder compresses 64 pixels into a compact $d$-dimensional latent code, and the decoder expands that $d$-dimensional code back into 64 reconstructed pixels.
- **Technical:** In `DigitAutoencoder`, `encoder` maps $\mathbb{R}^{64} \to \mathbb{R}^{32} \to \mathbb{R}^d$, while `decoder` mirrors it: $\mathbb{R}^d \to \mathbb{R}^{32} \to (0,1)^{64}$.
- **Math:** $\mathbf{z} = E_\theta(\mathbf{x})$, $\hat{\mathbf{x}} = D_\phi(\mathbf{z})$.
- **Implementation:** `src/model.py` exposes `encode(x)` and `decode(z)` separately, called sequentially in `forward(x)`.

### 3. Why do we flatten an $8 \times 8$ image into a 64-D vector, and does it lose information?
- **Speaking:** Fully connected layers expect 1D vectors, and row-major flattening preserves all 64 pixel intensities without loss because the index mapping is fixed and reversible.
- **Technical:** Pixel $(r, c)$ maps to $8r + c$. What is *not* explicitly modeled by an MLP (unlike a CNN) is 2D spatial translation invariance, though all pixel values remain intact.
- **Math:** Bijection $f: \{0,\dots,7\}^2 \to \{0,\dots,63\}$, $f(r,c) = 8r+c$.
- **Implementation:** `src/data.py` loads `pixel_00`..`pixel_63` in order and `src/visualization.py` reshapes back to `(8, 8)`.

### 4. Why divide pixels by 16.0?
- **Speaking:** Raw pixels range from 0 to 16, so dividing by 16.0 scales them to `[0, 1]`, matching the decoder's Sigmoid output range.
- **Technical:** Casting to `float32` and dividing by `16.0` prevents Sigmoid saturation mismatch and keeps MSE gradients well-scaled.
- **Math:** $x_k = p_k / 16.0 \in [0, 1]$.
- **Implementation:** `PIXEL_SCALE = 16.0` in `src/config.py`, applied in `src/data.py`.

### 5. What do weights and biases do in a Linear layer?
- **Speaking:** Weights scale the importance of each input feature, and biases shift the weighted sum before the activation function.
- **Technical:** Each neuron computes an affine transformation of its inputs, allowing decision boundaries and feature detectors to be offset from the origin.
- **Math:** $\mathbf{y} = W\mathbf{x} + \mathbf{b}$ (`nn.Linear(d_in, d_out)` has $d_{\text{in}} \cdot d_{\text{out}} + d_{\text{out}}$ parameters).
- **Implementation:** Four `nn.Linear` layers in `DigitAutoencoder` (`src/model.py`).

### 6. Why use ReLU in the hidden layers?
- **Speaking:** ReLU sets negative values to zero and keeps positive values unchanged, which adds nonlinearity so the network can learn curved, non-linear digit features.
- **Technical:** Without a nonlinear activation, stacked linear layers collapse into a single linear matrix multiplication. ReLU also avoids vanishing gradients for positive activations.
- **Math:** $\text{ReLU}(a) = \max(0, a)$.
- **Implementation:** Placed after `Linear(64, 32)` in the encoder and `Linear(z_dim, 32)` in the decoder.

### 7. Why use Sigmoid at the decoder output instead of ReLU?
- **Speaking:** Sigmoid squashes outputs into `(0, 1)`, which matches our normalized pixel range `[0, 1]`, whereas ReLU is unbounded above.
- **Technical:** Bounding predictions to `(0, 1)` prevents impossible negative or `>1` pixel intensities during reconstruction.
- **Math:** $\sigma(a) = 1 / (1 + e^{-a}) \in (0, 1)$.
- **Implementation:** Final layer of `self.decoder` in `src/model.py`.

### 8. Why is there no activation after the bottleneck `Linear(32, z_dim)`?
- **Speaking:** Leaving the latent layer linear allows latent coordinates to take both positive and negative values freely without clipping information.
- **Technical:** Applying ReLU at the bottleneck would zero out half the latent space; keeping it linear gives full real-valued expressivity in $\mathbb{R}^d$.
- **Math:** $\mathbf{z} = W_2 \mathbf{h}_1 + \mathbf{b}_2 \in \mathbb{R}^d$.
- **Implementation:** `self.encoder` ends with `nn.Linear(hidden_dim, latent_dim)`.

### 9. How are the exact parameter counts (4,354; 4,744; 5,264) calculated?
- **Speaking:** We sum `in_features * out_features + out_features` across all four linear layers, which simplifies to `4224 + 65 * z_dim`.
- **Technical:** `encoder.0` (`2,080`) and `decoder.2` (`2,112`) are fixed (`4,192`), plus `32` biases in `decoder.0` = `4,224`, plus `(32+1 + 32) * d = 65d`.
- **Math:** $4224 + 65(2) = 4354$, $4224 + 65(8) = 4744$, $4224 + 65(16) = 5264$.
- **Implementation:** Verified programmatically by `count_parameters()` in `src/model.py` and `tests/test_model.py`.

### 10. What happens during `zero_grad -> forward -> loss -> backward -> step`?
- **Speaking:** We clear old gradients, compute the reconstruction, measure MSE, backpropagate error gradients through decoder and encoder, and let Adam update the weights.
- **Technical:** PyTorch accumulates gradients by default, so `zero_grad()` is mandatory each batch; `loss.backward()` populates `.grad` via reverse-mode autodiff; `optimizer.step()` updates weights.
- **Math:** $\theta_{t+1} = \theta_t - \eta \cdot \text{Adam}(\nabla_\theta \mathcal{L})$.
- **Implementation:** `train_one_epoch()` in `src/training.py`.

### 11. Why does Adam often converge faster than plain SGD here?
- **Speaking:** Adam tracks moving averages of both the gradient and its squared magnitude to adapt the step size for each parameter individually.
- **Technical:** Combining momentum (first moment) with RMSProp-style scaling (second moment) stabilizes updates across layers with different gradient scales.
- **Math:** $\hat{m}_t = m_t/(1-\beta_1^t)$, $\hat{v}_t = v_t/(1-\beta_2^t)$, $\theta_{t+1} = \theta_t - \eta \hat{m}_t / (\sqrt{\hat{v}_t} + \epsilon)$.
- **Implementation:** `torch.optim.Adam(model.parameters(), lr=0.001)` in `src/training.py`.

### 12. What is the difference between a batch and an epoch?
- **Speaking:** A batch is one subset of 64 images used for a single weight update, while an epoch is one complete pass through all 1,257 training images.
- **Technical:** With 1,257 training images and batch size 64, each epoch performs 20 weight updates (19 full batches of 64 + 1 final batch of 41).
- **Math:** $\lceil 1257 / 64 \rceil = 20$ steps/epoch $\times 30$ epochs $= 600$ total updates.
- **Implementation:** `DataLoader(..., batch_size=64, shuffle=True)` in `src/data.py`.

### 13. Why do we use sample-weighted aggregation for epoch loss?
- **Speaking:** Because the last batch has 41 images instead of 64, averaging batch losses directly would overweight the smaller final batch.
- **Technical:** Multiplying each batch's mean MSE by `batch_size` and dividing the sum by `total_samples` yields the exact pixel-and-sample average MSE.
- **Math:** $\text{Epoch MSE} = \frac{1}{N} \sum_b |B_b| \cdot \text{MSE}_b$.
- **Implementation:** `train_one_epoch()` and `evaluate_epoch()` in `src/training.py`.

### 14. Why must validation run with `model.eval()` and `torch.no_grad()`?
- **Speaking:** Validation measures generalization on unseen images and must never update weights or build unnecessary gradient graphs.
- **Technical:** `torch.no_grad()` disables autograd tracking (saving memory/time), and `model.eval()` ensures deterministic inference behavior.
- **Implementation:** `evaluate_epoch()` in `src/training.py`, verified by `test_training_updates_and_validation_does_not` in `tests/test_training.py`.

### 15. How does checkpoint selection work, and why never use test loss?
- **Speaking:** We save the checkpoint with the lowest validation MSE (choosing the earliest epoch on ties) and touch the test set only once at the very end.
- **Technical:** Using test loss for model or epoch selection would leak test information into the model choice, yielding an optimistically biased estimate.
- **Implementation:** Strict `<` comparison in `train_autoencoder()` (`src/training.py`). All three models selected epoch 30 (`2D: 0.056460`, `8D: 0.035463`, `16D: 0.036584`).

### 16. Why did 8D outperform 16D slightly in our 30-epoch run (`0.032514` vs `0.033670`)?
- **Speaking:** Even though 16D has a wider bottleneck, it also has more bottleneck parameters (`5,264` vs `4,744`) and did not surpass 8D within the fixed 30-epoch, `lr=0.001` budget.
- **Technical:** Bottleneck capacity only helps if the optimizer and hidden layers (`32` units) can utilize it within the training horizon.
- **Implementation:** Observed in `outputs/metrics/official_test_results.json` and `outputs/figures/learning_curves.png`.

### 17. What did the two 2D failure cases (`sample_id` 1572 and 732) reveal?
- **Speaking:** The 2D bottleneck lost off-center upper-right strokes (`1572`, MSE `0.1216`) and horizontal crossbars (`732`, MSE `0.1086`), collapsing toward a blurry centered average.
- **Technical:** With only 2 latent numbers, the model prioritizes common central ink density over rare or asymmetric stroke positions; 8D and 16D cut those errors sharply (`1572`: `0.0805`/`0.0737`; `732`: `0.0494`/`0.0375`).
- **Implementation:** `outputs/figures/figure_b_failure_reconstructions.png`.

### 18. Why did linear PCA beat our autoencoder on test MSE in Bonus 1?
- **Speaking:** PCA finds the exact mathematical optimum for linear MSE reconstruction in one step, whereas our MLP autoencoder used only 30 epochs of gradient descent through 32-unit layers.
- **Technical:** By the Eckart–Young–Mirsky theorem, SVD/PCA is optimal among all rank-$d$ linear reconstructions. Our result (`PCA: 0.0525, 0.0238, 0.0112` vs `AE: 0.0531, 0.0325, 0.0337`) shows nonlinear AEs need sufficient capacity/epochs to beat PCA.
- **Implementation:** `src/bonus.py` (`run_bonus1_pca_comparison`).

### 19. What is the difference between representation ratio (`64 / z_dim`) and file compression?
- **Speaking:** `64 / z_dim` (e.g., `32:1` for 2D) is a dimensional ratio of vector lengths, not actual disk file compression, because the decoder weights (`~21–25 KB`) are still needed to reconstruct.
- **Technical:** True storage savings only occur when amortizing the fixed decoder size across many stored latent vectors.
- **Implementation:** `src/bonus.py` (`run_bonus2_efficiency_tradeoff`).

### 20. Can we claim our latent vectors help digit classification or retrieval?
- **Speaking:** No—low reconstruction MSE only shows pixel recovery; proving classification or retrieval utility requires a separate labeled evaluation.
- **Technical:** We would need to freeze `encode(x)`, extract latent vectors on a labeled split, and evaluate a linear classifier (probe accuracy) or cosine/Euclidean k-NN retrieval precision.
- **Implementation:** Discussed in `report/final_report.md` §7 and Notebook Part 10.

### 21. Are results guaranteed to be bitwise identical across different machines?
- **Speaking:** No—seeding Python, NumPy, and PyTorch (`seed=42`) makes runs reproducible on the same machine and software stack, but different CPUs or PyTorch versions can differ slightly in floating-point order.
- **Implementation:** Documented in `src/reproducibility.py`.
