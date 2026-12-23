# Autoencoder vs. PCA Representation Learning — Project Documentation

## 1. Project Overview

This project investigates how bottleneck size affects the reconstruction quality of an autoencoder for handwritten digits. It compares latent dimensions $d \in \{2, 8, 16\}$ under a controlled, reproducible protocol.

The primary implementation and interactive presentation are in:

- `notebooks/autoencoder_research_walkthrough.ipynb`
- `src/run_experiments.py`
- `src/model.py`
- `src/training.py`
- `src/evaluation.py`
- `src/bonus.py`
- `docs/Autoencoder_Assignment_5_Slide_Presentation.pptx`

## 2. Dataset and Preprocessing

- Dataset: `data/digits_autoencoder.csv`
- 1,797 samples, 64 pixel features, and 64 normalized pixel values per sample
- Pixels are stored as integers in the range $[0,16]$
- Pixel vectors are normalized by $16.0$ and converted to `float32` in $[0,1]$
- `sample_id` and `split` are metadata and are never supplied to the model
- The dataset has no digit labels and is treated as an unsupervised reconstruction problem

### Fixed splits

| Split | Samples |
|---|---:|
| Train | 1,257 |
| Validation | 270 |
| Test | 270 |
| Total | 1,797 |

## 3. Experimental Design

### Research question

How small can the latent representation become before handwritten-digit reconstruction quality degrades noticeably?

### Independent variable

Bottleneck dimension:

$$d \in \{2,8,16\}$$

### Controlled variables

- Dataset and fixed train/validation/test partitions
- Pixel normalization without per-feature standardization
- Architecture: `64 -> 32 -> d -> 32 -> 64`
- Hidden activations: `ReLU`
- Output activation: `Sigmoid`
- Loss: mean squared error
- Optimizer: Adam
- Learning rate: `0.001`
- Batch size: `64`
- Training length: `30` epochs
- Random seed: `42`
- CPU execution
- Independent initialization for each model

### Data isolation

1. The **training split** updates model weights through backpropagation.
2. The **validation split** is evaluated after each epoch and is used only to select the lowest-validation-MSE checkpoint.
3. If validation MSE ties, the earliest epoch is selected.
4. The **test split** is not used during training or checkpoint selection and is evaluated once after all settings are frozen.

## 4. Model Architecture

Each row in the dataset is flattened in row-major order from an $8 \times 8$ image into $\mathbf{x} \in \mathbb{R}^{64}$.

### Encoder

$$\mathbf{h}_1 = \operatorname{ReLU}(W_1\mathbf{x}+\mathbf{b}_1), \quad \mathbf{h}_1 \in \mathbb{R}^{32}$$

$$\mathbf{z} = W_2\mathbf{h}_1+\mathbf{b}_2, \quad \mathbf{z} \in \mathbb{R}^{d}$$

### Decoder

$$\mathbf{h}_2 = \operatorname{ReLU}(W_3\mathbf{z}+\mathbf{b}_3), \quad \mathbf{h}_2 \in \mathbb{R}^{32}$$

$$\hat{\mathbf{x}} = \sigma(W_4\mathbf{h}_2+\mathbf{b}_4), \quad \hat{\mathbf{x}} \in (0,1)^{64}$$

Here:

$$\operatorname{ReLU}(a)=\max(0,a)$$

and

$$\sigma(a)=\frac{1}{1+e^{-a}}$$

The bottleneck must compress the recurring structure of handwritten digits because $d<64$.

## 5. Reconstruction Objective

The input itself is the reconstruction target:

$$\mathcal{L}_{\text{MSE}}(\mathbf{x},\hat{\mathbf{x}})
=\frac{1}{64}\sum_{k=1}^{64}(x_k-\hat{x}_k)^2$$

For $N$ images:

$$\operatorname{MSE}=\frac{1}{64N}\sum_{n=1}^{N}\sum_{k=1}^{64}(x_{n,k}-\hat{x}_{n,k})^2$$

Training applies backpropagation from MSE through the decoder, bottleneck, and encoder, followed by an Adam parameter update.

## 6. Model Parameter Counts

A `Linear(d_in, d_out)` layer contains $d_{in}\times d_{out}$ weights and $d_{out}$ biases.

| Layer | Formula | 2D | 8D | 16D |
|---|---|---:|---:|---:|
| Encoder: `64 -> 32` | $64\times32+32$ | 2,080 | 2,080 | 2,080 |
| Encoder: `32 -> d` | $32d+d$ | 66 | 264 | 528 |
| Decoder: `d -> 32` | $32d+32$ | 96 | 288 | 544 |
| Decoder: `32 -> 64` | $32\times64+64$ | 2,112 | 2,112 | 2,112 |
| **Total** | $4224+65d$ | **4,354** | **4,744** | **5,264** |

## 7. Evaluation and Outputs

For each latent dimension, the pipeline reports:

- Best training and validation MSE per epoch
- Best-checkpoint epoch
- Test MSE
- Per-image reconstruction error statistics
- Training/validation learning curves
- Original and reconstructed digit images
- Bottleneck representation visualizations
- Parameter count and model size
- CPU inference timing

The test checkpoint is selected only by validation MSE; test MSE is calculated after checkpoint selection.

## 8. Bonus Experiments

### Bonus 1: Autoencoder vs. PCA

PCA is fitted on the normalized training split only, then used to transform the test split. Reconstruction MSE is compared with the nonlinear autoencoder for $d \in \{2,8,16\}$.

### Bonus 2: Efficiency Trade-off

The models are compared using:

- Input-to-latent ratio
- Parameter count
- Checkpoint file size
- Test MSE
- CPU inference latency
- Warm-up and repeated timing

## 9. Requirements Traceability

| Requirement | Implementation | Verification |
|---|---|---|
| Dataset counts and pixel range | `src/data.py` | `tests/test_data.py` |
| Metadata and labels excluded from network input | `src/data.py` | `tests/test_data.py` |
| Float32 normalization by `16.0` | `src/data.py` | `tests/test_data.py` |
| Reusable `64 -> 32 -> d -> 32 -> 64` model | `src/model.py` | `tests/test_model.py` |
| Independent 2D, 8D, and 16D models | `src/training.py` | `tests/test_training.py` |
| Exact parameter counts | `src/model.py`, `outputs/metrics/` | `tests/test_model.py` |
| Shared 30-epoch protocol and seed 42 | `src/config.py`, `src/reproducibility.py` | `tests/test_training.py` |
| Epoch-wise weighted train/validation MSE | `src/training.py` | `tests/test_training.py` |
| Lowest-validation-MSE checkpoint policy | `src/training.py` | `tests/test_training.py` |
| Test MSE and per-image statistics | `src/evaluation.py`, `src/metrics.py` | `tests/test_metrics.py` |
| Learning curves and reconstruction figures | `src/visualization.py`, `outputs/figures/` | File and visual checks |
| End-to-end runnable pipeline | `src/run_experiments.py`, notebook | End-to-end execution |
| Automated tests | `tests/test_*.py` | `pytest` |
| Reproducibility documentation | `README.md`, `src/reproducibility.py` | Command and seed checks |
| PCA and efficiency comparisons | `src/bonus.py`, `outputs/metrics/` | End-to-end execution |

## 10. Running the Project

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pytest
python src/run_experiments.py
jupyter notebook notebooks/autoencoder_research_walkthrough.ipynb
```

A current presentation deck is available at:

`docs/Autoencoder_Assignment_5_Slide_Presentation.pptx`
