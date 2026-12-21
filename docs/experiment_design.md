# Experiment Design and Protocol

## 1. Research Question
**How small can the latent representation be before handwritten-digit reconstruction quality degrades noticeably?**

We compare three bottleneck dimensions ($d \in \{2, 8, 16\}$) under a strictly controlled experimental protocol.

## 2. Controlled Variables (Held Constant Across All Runs)
- **Dataset**: `data/digits_autoencoder.csv` (1,797 unlabeled $8 \times 8$ digits).
- **Fixed Partitions**: `train` (1,257), `validation` (270), `test` (270).
- **Preprocessing**: `float32` division by `16.0` (no per-feature standardization, no label usage).
- **Hidden Architecture**: `64 -> 32 (ReLU) -> z_dim -> 32 (ReLU) -> 64 (Sigmoid)`.
- **Loss Function**: Mean Squared Error (`nn.MSELoss(reduction="mean")`).
- **Optimizer & Learning Rate**: Adam with `lr = 0.001`.
- **Training Schedule**: 30 epochs, batch size 64, random seed 42, CPU execution.
- **Initialization**: Each model is initialized independently from scratch after resetting the seed to 42.

## 3. Independent Variable
- **Bottleneck dimension**: $d \in \{2, 8, 16\}$.

## 4. Data Isolation & Checkpoint Selection Policy
1. **Training (`train`)**: Updates model weights via backpropagation.
2. **Validation (`validation`)**: Evaluated at the end of every epoch under `model.eval()` and `torch.no_grad()`. Used solely to select the best checkpoint (lowest validation MSE; earliest epoch on exact ties).
3. **Test (`test`)**: Never accessed during training or checkpoint selection. Evaluated once after all experimental settings and checkpoints are frozen.

## 5. Bonus Extensions (Isolated from Official Runs)
- **Bonus 1 (Nonlinear AE vs. Linear PCA)**: Fit `PCA(n_components=d)` on normalized `train` split only; transform `test` split without refitting; compare test MSE against the trained autoencoders at $d \in \{2, 8, 16\}$.
- **Bonus 2 (Representation Efficiency Trade-off)**: Compare $d \in \{2, 8, 16\}$ across input-to-latent ratio (`64 / d`), parameter count, checkpoint byte size, test MSE, and CPU inference latency (with warm-up and repeated timing).
