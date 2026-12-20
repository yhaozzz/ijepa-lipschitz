# I-JEPA with Matrix-Free Latent World-Model Bi-Lipschitz Regularization (`ijepa-lipschitz`)

[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

This repository extends [Meta AI's I-JEPA](https://github.com/facebookresearch/ijepa) with **Latent World-Model First-Order Metric Consistency (`LWM-JVP`)** — a lightweight, matrix-free Bi-Lipschitz geometric regularizer computed via `torch.func.jvp` directly in the semantic latent space of the I-JEPA predictor.

## Method: LWM-JVP

Standard I-JEPA optimizes only zero-order point prediction between the predictor output $g_\phi(f_\theta(x, m_{\text{enc}}); c)$ and the EMA target encoder $f_{\bar{\theta}}(x)[m_{\text{pred}}]$. Directly applying pixel-space Jacobian constraints to the high-dimensional encoder conflicts with semantic invariance and `LayerNorm` scaling.

**LWM-JVP** operates purely in semantic latent space with **zero extra encoder forward passes**:
1. Retrieve each sample's semantic nearest neighbor $j$ within the mini-batch using the already-computed `target_encoder` global pooled embeddings.
2. Align both samples $(i, j)$ to the **exact same spatial mask** $c_i = (m_{\text{enc}}^{(i)}, m_{\text{pred}}^{(i)})$ to form context displacement $\Delta s_c = \mathrm{sg}(s_c^{(j)}) - s_c^{(i)}$ (carrying direct first-order gradient $\nabla_\theta$ to the context encoder) and target displacement $\Delta s_t = \mathrm{sg}(s_t^{(j)} - s_t^{(i)})$.
3. Compute a single forward-mode JVP through the lightweight 6-layer predictor $g_\phi$ and enforce a scale-consistent log bi-Lipschitz band $[1/\kappa, \kappa]$:

$$\mathcal{L}_{\text{LWM}}(\theta, \phi) = \mathbb{E}\!\left[\mathrm{ReLU}\!\left(\left|\log\frac{\|J_{s_c} g_\phi(s_c^{(i)}; c_i)\,\Delta s_c\|_{\mathrm{rms}}}{\|\Delta s_t\|_{\mathrm{rms}} + \varepsilon}\right| - \log \kappa\right)^2\right]$$

$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{I-JEPA}} + \lambda_{\text{lwm}} \mathcal{L}_{\text{LWM}}$$

## Results on CIFAR-10 (ViT-Small/16, 30 Epochs, Single RTX 5060)

| Method | Step Time | Effective Rank (eRank $\uparrow$) | Cosine k-NN Top-1 ($\uparrow$) | Raw Linear Probe ($\uparrow$) | Z-Score Linear Probe ($\uparrow$) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| I-JEPA Baseline (30 ep) | 158.8 ms | 26.97 | 39.19% | 52.51% | **55.98%** |
| Naive Pixel-Space JVP v1 (21 ep) | 185.0 ms | — (spike) | — | 32.10% | — |
| **I-JEPA + LWM-JVP (30 ep)** | 183.5 ms | **35.47 (+31.5%)** | **40.71% (+1.52%)** | **52.55%** | 55.84% |

## Quick Start (Single GPU / WSL2 + `uv`)

```bash
# 1. Setup environment (CUDA 12.8 for RTX 50-series)
uv venv
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
uv pip install pyyaml numpy pillow

# 2. Download & prepare CIFAR-10 in ImageFolder format
uv run python prepare_cifar10.py

# 3. Pretrain I-JEPA + LWM-JVP (30 epochs)
uv run python main.py --fname configs/rtx5060_vits16_lwm.yaml --devices cuda:0

# 4. Pretrain Vanilla I-JEPA Baseline (30 epochs)
uv run python main.py --fname configs/rtx5060_vits16.yaml --devices cuda:0

# 5. Evaluate (eRank, Cosine k-NN, Raw & Z-Score Linear Probing)
uv run python eval_linear.py --ckpt logs/vits16_rtx5060_lwm/jepa-latest.pth.tar
```

## Key Files

- `src/train.py` — I-JEPA training loop with integrated `LWM-JVP` (`use_lwm: true`) and decoupled CSV logging (`pred_loss`, `lwm_loss`, `lwm_ratio`).
- `configs/rtx5060_vits16_lwm.yaml` — Single-GPU RTX 5060 config for `I-JEPA + LWM-JVP`.
- `configs/rtx5060_vits16.yaml` — Matched single-GPU baseline config.
- `prepare_cifar10.py` — Automatic CIFAR-10 download and export script.
- `eval_linear.py` — Unified evaluation script reporting Effective Rank (eRank), Cosine k-NN, Raw Linear Probe, and Z-Score Linear Probe.

## Acknowledgement

Built on top of the official [Meta AI I-JEPA](https://github.com/facebookresearch/ijepa) codebase (Assran et al., CVPR 2023).
