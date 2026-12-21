# Project Glossary

- **Autoencoder:** Neural network trained without external labels to compress inputs into a latent vector and reconstruct them.
- **Bottleneck (`z_dim`):** Lowest-dimensional hidden layer (`2`, `8`, or `16`) constraining information flow between encoder and decoder.
- **Checkpoint:** Saved model state (`autoencoder_z*_best.pt`) captured at the lowest validation MSE epoch (earliest epoch on ties).
- **Mean Squared Error (MSE):** Average squared pixel difference $\frac{1}{64N}\sum (x - \hat{x})^2$ between normalized input and reconstruction.
- **PCA (Principal Component Analysis):** Linear orthogonal projection maximizing variance / minimizing $L_2$ reconstruction error.
- **Representation Ratio:** Dimensional ratio `64 / z_dim` (e.g., `32:1` for 2D), distinct from disk file compression.
- **Row-Major Flattening:** Mapping an $8 \times 8$ image to a 64-D vector via index $8r + c$.
