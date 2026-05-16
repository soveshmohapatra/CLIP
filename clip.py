"""
CLIP from Scratch — Pure PyTorch
==================================
Image encoder + text encoder + InfoNCE contrastive loss.

Both encoders project to a shared latent space of dimension *embed_dim*.
Embeddings are L2-normalized so the dot product is the cosine similarity.

The InfoNCE loss:
    s_{ij}  = cos(image_i, text_j) / tau
    L_image = - mean_i log( exp(s_ii) / sum_j exp(s_ij) )
    L_text  = - mean_i log( exp(s_ii) / sum_j exp(s_ji) )
    L = (L_image + L_text) / 2

Each batch is a "self-supervised" classification problem: given the i-th
image's embedding, identify which of the B text embeddings is its
matching caption. Same problem in reverse for text→image.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
class ImageEncoder(nn.Module):
    """Small CNN: 3×32×32 → embed_dim."""

    def __init__(self, embed_dim: int = 64):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1), nn.GELU(),    # 32×32
            nn.Conv2d(32, 32, kernel_size=3, padding=1), nn.GELU(),
            nn.MaxPool2d(2),                                          # 16×16
            nn.Conv2d(32, 64, kernel_size=3, padding=1), nn.GELU(),
            nn.MaxPool2d(2),                                          # 8×8
            nn.Conv2d(64, 64, kernel_size=3, padding=1), nn.GELU(),
            nn.AdaptiveAvgPool2d(1),                                  # 1×1
        )
        self.proj = nn.Linear(64, embed_dim)

    def forward(self, x):
        h = self.conv(x).flatten(1)
        return self.proj(h)


# ---------------------------------------------------------------------------
class TextEncoder(nn.Module):
    """Token embed → mean-pool → linear projection."""

    def __init__(self, vocab_size: int, max_len: int, embed_dim: int = 64,
                 hidden: int = 64):
        super().__init__()
        self.tok = nn.Embedding(vocab_size, hidden, padding_idx=0)
        self.pos = nn.Embedding(max_len, hidden)
        self.norm = nn.LayerNorm(hidden)
        self.proj = nn.Linear(hidden, embed_dim)

    def forward(self, captions):
        B, T = captions.shape
        pos = torch.arange(T, device=captions.device).unsqueeze(0)
        h = self.tok(captions) + self.pos(pos)
        # mask out padding (id 0) from the mean
        mask = (captions != 0).float().unsqueeze(-1)
        h = (h * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        h = self.norm(h)
        return self.proj(h)


# ---------------------------------------------------------------------------
class CLIP(nn.Module):
    """
    Wraps image encoder, text encoder, and the learnable temperature.

    The temperature is parameterized via a log so it stays positive after
    gradient updates. Clamped to prevent runaway during training.
    """

    def __init__(self, vocab_size, max_len, embed_dim=64):
        super().__init__()
        self.image_encoder = ImageEncoder(embed_dim=embed_dim)
        self.text_encoder = TextEncoder(vocab_size, max_len, embed_dim=embed_dim)
        # logit_scale = 1/tau; standard CLIP init is log(1/0.07) ≈ 2.659
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1.0 / 0.07)))

    def encode_image(self, images):
        return F.normalize(self.image_encoder(images), dim=-1)

    def encode_text(self, captions):
        return F.normalize(self.text_encoder(captions), dim=-1)

    def forward(self, images, captions):
        img_emb = self.encode_image(images)
        txt_emb = self.encode_text(captions)
        # clamp scale to keep training stable
        scale = self.logit_scale.clamp(0, math.log(100.0)).exp()
        logits = scale * img_emb @ txt_emb.T          # (B, B)
        return logits, img_emb, txt_emb


def info_nce_loss(logits: torch.Tensor) -> torch.Tensor:
    """
    Symmetric InfoNCE. The targets are the matching index for each row/col.
    """
    B = logits.size(0)
    targets = torch.arange(B, device=logits.device)
    loss_i = F.cross_entropy(logits, targets)
    loss_t = F.cross_entropy(logits.T, targets)
    return (loss_i + loss_t) / 2
