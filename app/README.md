# Streamlit Interactive Demonstration

Interactive web interface comparing **Autoencoder**, **Linear PCA**, and **Variational Autoencoder (VAE)** across `2D`, `8D`, and `16D` representations.

## Launch Command (from project root)

```bash
.venv/bin/streamlit run app/streamlit_app.py
```

## Features
1. **Interactive Reconstruction:** Upload PNG/JPG images (with optional light/dark inversion and 8x8 preprocessing preview) or select held-out test digits (`ID 5`, `ID 13`, `ID 1572`, `ID 732`, etc.).
2. **All-Method Side-by-Side View:** Compare Autoencoder, PCA, and VAE (posterior mean vs. stochastic sampling) reconstructions, error heatmaps, and MSE.
3. **VAE Latent Sampling:** Draw samples from $z \sim \mathcal{N}(0, I)$ and decode them into $8 \times 8$ outputs.
4. **Live Experiment Dashboard:** Dynamically reads saved metrics and figures from `outputs/metrics/` and `outputs/figures/`.
