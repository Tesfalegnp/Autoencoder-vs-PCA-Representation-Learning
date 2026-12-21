# Mathematical Foundations of the Handwritten-Digit Autoencoder

This document formalizes the mathematics of our `64 -> 32 -> z_dim -> 32 -> 64` autoencoder using the notation and worked concepts from `data/Autoencoder_Training.pptx` and `data/Autoencoder_Intern_Assignment.pdf`.

---

## 1. Input Representation and Normalization

Each handwritten digit is an $8 \times 8$ grayscale image with integer pixel intensities $p_{r,c} \in \{0, 1, \dots, 16\}$ stored in row-major order as `pixel_00` through `pixel_63`.

1. **Row-major flattening**: Pixel $(r, c)$ for $r, c \in \{0, \dots, 7\}$ maps deterministically to index $k = 8r + c \in \{0, \dots, 63\}$. Because the mapping is bijective and identical for every image, no spatial pixel value is lost—only explicit 2D neighborhood inductive bias (which a convolutional layer would use) is omitted.
2. **Normalization**:
   $$x_k = \frac{p_k}{16.0} \in [0, 1], \quad \mathbf{x} \in [0, 1]^{64}$$
   Scaling to $[0, 1]$ matches the range of the decoder's final `Sigmoid` activation.

---

## 2. Linear Layers, Weights, and Biases

A fully connected (`Linear`) layer transforms an input vector $\mathbf{u} \in \mathbb{R}^{d_{\text{in}}}$ into $\mathbf{v} \in \mathbb{R}^{d_{\text{out}}}$:
$$\mathbf{v} = W\mathbf{u} + \mathbf{b}, \quad W \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}, \quad \mathbf{b} \in \mathbb{R}^{d_{\text{out}}}$$
For a single neuron $j$, $v_j = \sum_{i=1}^{d_{\text{in}}} W_{j,i} u_i + b_j$: each input feature is multiplied by its weight, summed, and shifted by a bias (PPTX Slide 4).

In batched matrix form for a batch $U \in \mathbb{R}^{B \times d_{\text{in}}}$ (e.g., $B=64$):
$$V = U W^\top + \mathbf{1}_B \mathbf{b}^\top \in \mathbb{R}^{B \times d_{\text{out}}}$$

---

## 3. Activation Functions

### ReLU (Hidden Layers)
$$\text{ReLU}(a) = \max(0, a)$$
Applied element-wise after the first encoder linear layer and the first decoder linear layer. Positive pre-activations pass unchanged; negative pre-activations become $0$, introducing nonlinearity so the network is not limited to a linear subspace.

### Sigmoid (Output Layer)
$$\sigma(a) = \frac{1}{1 + e^{-a}} \in (0, 1)$$
Applied element-wise at the final decoder layer so predicted pixel intensities lie in $(0, 1)$, matching the normalized $[0, 1]$ target range.

---

## 4. Encoder, Bottleneck, and Decoder

Let $d \in \{2, 8, 16\}$ be the bottleneck dimension:

- **Encoder** $E_\theta: \mathbb{R}^{64} \to \mathbb{R}^d$:
  $$\mathbf{h}_1 = \text{ReLU}(W_1 \mathbf{x} + \mathbf{b}_1) \in \mathbb{R}^{32}, \qquad \mathbf{z} = W_2 \mathbf{h}_1 + \mathbf{b}_2 \in \mathbb{R}^d$$
- **Decoder** $D_\phi: \mathbb{R}^d \to (0, 1)^{64}$:
  $$\mathbf{h}_2 = \text{ReLU}(W_3 \mathbf{z} + \mathbf{b}_3) \in \mathbb{R}^{32}, \qquad \hat{\mathbf{x}} = \sigma(W_4 \mathbf{h}_2 + \mathbf{b}_4) \in (0, 1)^{64}$$

The latent vector $\mathbf{z}$ is the **bottleneck**: because $d < 64$, the model cannot simply copy $\mathbf{x}$ directly and must compress recurring digit structure into $d$ numbers.

---

## 5. Parameter Count Derivation

Each `Linear(d_in, d_out)` layer has $d_{\text{in}} \times d_{\text{out}}$ weights and $d_{\text{out}}$ biases:

| Layer | Formula | $d = 2$ | $d = 8$ | $d = 16$ |
|---|---|---:|---:|---:|
| `encoder.0`: Linear(64, 32) | $64 \times 32 + 32$ | 2,080 | 2,080 | 2,080 |
| `encoder.2`: Linear(32, d) | $32 \times d + d$ | 66 | 264 | 528 |
| `decoder.0`: Linear(d, 32) | $d \times 32 + 32$ | 96 | 288 | 544 |
| `decoder.2`: Linear(32, 64) | $32 \times 64 + 64$ | 2,112 | 2,112 | 2,112 |
| **Total Parameters** | $4224 + 65d$ | **4,354** | **4,744** | **5,264** |

---

## 6. Reconstruction Objective (Mean Squared Error)

Because digit labels are omitted, the normalized input $\mathbf{x}$ itself serves as the target (unsupervised / self-supervised reconstruction):
$$\mathcal{L}_{\text{MSE}}(\mathbf{x}, \hat{\mathbf{x}}) = \frac{1}{64} \sum_{k=1}^{64} (x_k - \hat{x}_k)^2$$
Across a dataset or batch of $N$ images, overall MSE averages across all $N \times 64$ pixel predictions:
$$\text{MSE} = \frac{1}{64N} \sum_{n=1}^{N} \sum_{k=1}^{64} (x_{n,k} - \hat{x}_{n,k})^2$$

---

## 7. Backpropagation and Adam Optimization

During each training batch:
1. `optimizer.zero_grad()`: clears accumulated gradients from the previous step.
2. `reconstruction = model(inputs)`: forward pass through encoder and decoder.
3. `loss = criterion(reconstruction, inputs)`: computes batch MSE.
4. `loss.backward()`: applies the chain rule backward from the output MSE, through `Sigmoid`, `Linear(32, 64)`, `ReLU`, `Linear(d, 32)` (decoder), across the bottleneck $\mathbf{z}$, and through `Linear(32, d)`, `ReLU`, `Linear(64, 32)` (encoder).
5. `optimizer.step()`: updates all parameters using **Adam** (Adaptive Moment Estimation), which maintains exponential moving averages of first moments (mean gradient) and second moments (uncentered gradient variance) to scale per-parameter step sizes around $\eta = 0.001$.
