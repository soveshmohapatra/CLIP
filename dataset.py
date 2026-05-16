"""
Synthetic Shapes + Captions Dataset for CLIP
=============================================
Generates colored geometric shapes paired with natural-language captions.

  4 shapes  × 4 colors  = 16 classes
  Caption template: "a {color} {shape}"

Each image is a 32×32 RGB tensor with a shape drawn on a near-black
background. Captions are tokenized at word level (vocab = 10 tokens:
4 colors + 4 shapes + "a" + "<pad>").

The dataset is small enough that the CLIP model can train end-to-end
in under two minutes on CPU/MPS, and the held-out task (zero-shot
classification) has a clean ground-truth.
"""

import numpy as np
import torch


# ---------------------------------------------------------------------------
SHAPES = ["circle", "square", "triangle", "cross"]
COLORS = ["red", "blue", "green", "yellow"]

COLOR_RGB = {
    "red":    (1.0, 0.1, 0.1),
    "blue":   (0.1, 0.3, 1.0),
    "green":  (0.1, 0.9, 0.2),
    "yellow": (1.0, 0.9, 0.1),
}

# Caption vocabulary
WORDS = ["<pad>", "a"] + COLORS + SHAPES
WORD2IDX = {w: i for i, w in enumerate(WORDS)}
IDX2WORD = {i: w for w, i in WORD2IDX.items()}
VOCAB_SIZE = len(WORDS)
MAX_LEN = 4   # "a", "<color>", "<shape>", maybe a pad slot


def encode_caption(color: str, shape: str) -> list:
    """Return [a, color, shape, <pad>] as integer ids."""
    tokens = ["a", color, shape, "<pad>"]
    return [WORD2IDX[t] for t in tokens]


# ---------------------------------------------------------------------------
def _draw_circle(img, color_rgb, rng):
    H, W = img.shape[1], img.shape[2]
    cy, cx = rng.integers(8, H - 8), rng.integers(8, W - 8)
    r = rng.integers(4, 7)
    yy, xx = np.ogrid[:H, :W]
    mask = (yy - cy) ** 2 + (xx - cx) ** 2 <= r ** 2
    for c in range(3):
        img[c][mask] = color_rgb[c]


def _draw_square(img, color_rgb, rng):
    H, W = img.shape[1], img.shape[2]
    cy, cx = rng.integers(8, H - 8), rng.integers(8, W - 8)
    s = rng.integers(4, 7)
    y0, y1 = max(cy - s, 0), min(cy + s, H)
    x0, x1 = max(cx - s, 0), min(cx + s, W)
    for c in range(3):
        img[c, y0:y1, x0:x1] = color_rgb[c]


def _draw_triangle(img, color_rgb, rng):
    H, W = img.shape[1], img.shape[2]
    cy, cx = rng.integers(8, H - 8), rng.integers(8, W - 8)
    s = rng.integers(5, 8)
    # Upward-pointing triangle with apex at (cy - s, cx)
    for dy in range(-s, s + 1):
        y = cy + dy
        if y < 0 or y >= H:
            continue
        # half-width at row y
        hw = int(s - abs(dy))
        x0, x1 = max(cx - hw, 0), min(cx + hw + 1, W)
        for c in range(3):
            img[c, y, x0:x1] = color_rgb[c]


def _draw_cross(img, color_rgb, rng):
    H, W = img.shape[1], img.shape[2]
    cy, cx = rng.integers(8, H - 8), rng.integers(8, W - 8)
    arm = rng.integers(4, 7)
    thick = 2
    # vertical bar
    y0, y1 = max(cy - arm, 0), min(cy + arm + 1, H)
    x0, x1 = max(cx - thick, 0), min(cx + thick + 1, W)
    for c in range(3):
        img[c, y0:y1, x0:x1] = color_rgb[c]
    # horizontal bar
    y0, y1 = max(cy - thick, 0), min(cy + thick + 1, H)
    x0, x1 = max(cx - arm, 0), min(cx + arm + 1, W)
    for c in range(3):
        img[c, y0:y1, x0:x1] = color_rgb[c]


SHAPE_DRAWERS = {
    "circle": _draw_circle,
    "square": _draw_square,
    "triangle": _draw_triangle,
    "cross": _draw_cross,
}


# ---------------------------------------------------------------------------
def generate_example(color, shape, rng, size=32, noise=0.05):
    """Generate one (image, caption_ids, class_idx) triple."""
    img = np.zeros((3, size, size), dtype=np.float32)
    SHAPE_DRAWERS[shape](img, COLOR_RGB[color], rng)
    img += rng.normal(0, noise, size=img.shape).astype(np.float32)
    img = np.clip(img, 0, 1)
    caption = encode_caption(color, shape)
    class_idx = COLORS.index(color) * len(SHAPES) + SHAPES.index(shape)
    return img, caption, class_idx


def build_dataset(n_per_class=200, seed=42, size=32):
    """Build the full balanced dataset as tensors."""
    rng = np.random.default_rng(seed)
    images, captions, classes = [], [], []
    for color in COLORS:
        for shape in SHAPES:
            for _ in range(n_per_class):
                img, cap, cls = generate_example(color, shape, rng, size=size)
                images.append(img)
                captions.append(cap)
                classes.append(cls)

    X = torch.tensor(np.stack(images), dtype=torch.float32)
    C = torch.tensor(captions, dtype=torch.long)
    Y = torch.tensor(classes, dtype=torch.long)
    perm = torch.randperm(X.size(0))
    return X[perm], C[perm], Y[perm]


def class_captions_tensor():
    """All 16 (color, shape) captions, in canonical class order, as a tensor."""
    rows = []
    for color in COLORS:
        for shape in SHAPES:
            rows.append(encode_caption(color, shape))
    return torch.tensor(rows, dtype=torch.long)


def class_label(idx: int) -> str:
    color = COLORS[idx // len(SHAPES)]
    shape = SHAPES[idx % len(SHAPES)]
    return f"a {color} {shape}"
