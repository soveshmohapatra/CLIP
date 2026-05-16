# CLIP from Scratch

A 3-part "Build in Public" series implementing CLIP in pure PyTorch and training it from scratch on a synthetic colored-shapes dataset.

## Series Overview

1. **Part 1: Contrastive Learning of Image-Text Pairs** -- InfoNCE in detail, the learnable temperature, why batch size is the most important hyperparameter, how "zero-shot" classification actually works.
2. **Part 2: Eighty Lines of PyTorch** -- ImageEncoder (CNN), TextEncoder (token-embed + mean-pool), full CLIP wrapper, symmetric InfoNCE loss.
3. **Part 3: 100% Zero-Shot in 14 Seconds** -- 16-way classification on synthetic shapes, training trajectory, t-SNE of the learned embedding space.

## Files

- `dataset.py` -- synthetic colored shapes (4 shapes × 4 colors × 200 = 3,200 examples) with templated captions
- `clip.py` -- ImageEncoder, TextEncoder, CLIP, InfoNCE loss
- `train.py` -- training loop, zero-shot evaluation, similarity matrix and t-SNE plotting

## Key Results

| Metric | Value |
|--------|-------|
| Total parameters | 74,913 |
| Training samples | 2,720 |
| Held-out samples | 480 |
| Classes (4 colors × 4 shapes) | 16 (random baseline 6.25%) |
| Final zero-shot accuracy | **100.0%** |
| Epoch reaching 100% | 17 |
| Training time on MPS | 13.9s |

**Key insight #1:** The model never sees explicit "class" labels. It only sees (image, caption) pairs. The 16-class structure emerges entirely from the InfoNCE objective.

**Key insight #2:** "Zero-shot classification" is the natural-language structure of captions surfacing at inference. CLIP-style models that look magical at zero-shot are exploiting structure that was already in the captions during training.

## The Whole Algorithm

```
batch of B (image, caption) pairs
  →  encode all images   →  L2-normalise  →  U  (B × d)
  →  encode all captions →  L2-normalise  →  V  (B × d)
  S = (1/τ) · U Vᵀ      (B × B similarity matrix)
  L_img = cross_entropy(S,    diag)   "which caption matches this image?"
  L_txt = cross_entropy(Sᵀ,   diag)   "which image matches this caption?"
  L = (L_img + L_txt) / 2
```

That is the whole training signal. No labels. No classifier head. The pairing is the supervision; the batch provides the negatives.

## Requirements

- Python 3.10+
- PyTorch (MPS / CUDA / CPU)
- numpy
- matplotlib
- scikit-learn (only for t-SNE in the embedding-space plot; the model itself does not need it)

## Usage

```bash
python train.py
```

Outputs: `train.log`, `samples.png`, `similarity_matrix.png`, `training_curves.png`, `embedding_space.png`.
