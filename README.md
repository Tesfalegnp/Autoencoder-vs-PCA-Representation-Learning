# Learning Without Labels: Handwritten-Digit Autoencoder

An unsupervised PyTorch representation learning project comparing `2D`, `8D`, and `16D` bottleneck autoencoders on $8 \times 8$ handwritten digits (`digits_autoencoder.csv`), including two bonus research extensions (Linear PCA comparison and Representation Efficiency trade-off).

## Research Question
**How small can the latent representation be before handwritten-digit reconstruction quality degrades noticeably?**

## Dataset & Architecture
- **Dataset:** `data/digits_autoencoder.csv` — 1,797 unlabeled $8 \times 8$ grayscale digits (`train`: 1,257, `validation`: 270, `test`: 270), pixel integers `0–16` normalized to `[0, 1]` (`float32 / 16.0`).
- **Architecture:** `64 -> 32 (ReLU) -> z_dim -> 32 (ReLU) -> 64 (Sigmoid)` with `z_dim` $\in \{2, 8, 16\}$.
- **Frozen Protocol:** 30 epochs, batch size 64, Adam (`lr = 0.001`), MSE loss, random seed 42, CPU execution, earliest-tie lowest-validation-loss checkpointing.

## Setup (Ubuntu Linux)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

## Reproduction Commands

```bash
# 1. Run all automated unit & integration tests
.venv/bin/pytest -v

# 2. Train 2D, 8D, 16D models, evaluate test split, and generate official figures
.venv/bin/python -m src.run_experiments

# 3. Run Bonus 1 (PCA comparison) and Bonus 2 (Efficiency trade-off)
.venv/bin/python -m src.bonus

# 4. Execute the interactive walkthrough notebook from a fresh kernel
.venv/bin/jupyter nbconvert --to notebook --execute --inplace notebooks/autoencoder_research_walkthrough.ipynb
```

## Key Results Summary

| Model | Parameters | Best Epoch | Val MSE | Test MSE |
|---|---:|---:|---:|---:|
| **Autoencoder 2D** | 4,354 | 30 | 0.056460 | **0.053107** |
| **Autoencoder 8D** | 4,744 | 30 | 0.035463 | **0.032514** |
| **Autoencoder 16D** | 5,264 | 30 | 0.036584 | **0.033670** |

- **Bonus 1 (Linear PCA Test MSE):** `2D = 0.052502`, `8D = 0.023802`, `16D = 0.011161`.
- **Main Presentation Artifact:** `notebooks/autoencoder_research_walkthrough.ipynb`
- **Technical Report:** `report/final_report.md`

## Project Structure

```text
Autoencoder-assignment/
├── data/                # Original PDF, PPTX, and digits_autoencoder.csv (unmodified)
├── src/                 # Modular Python package (data, model, training, evaluation, bonus)
├── tests/               # Pytest suite (10 automated checks)
├── notebooks/           # Executed presentation walkthrough notebook
├── outputs/             # Checkpoints, histories, metrics JSONs, and PNG figures
├── docs/                # Traceability, plan, completion gate, math, design, and Q&A
├── report/              # Technical report (final_report.md)
├── pyproject.toml       # Pytest configuration
└── requirements.txt     # Python dependencies
```
