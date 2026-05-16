"""
Train CLIP from Scratch on Synthetic Colored Shapes
====================================================
Produces:
    train.log
    samples.png                  — example training images with captions
    similarity_matrix.png        — image↔caption similarity on a held-out batch
    training_curves.png          — loss + zero-shot accuracy per epoch
    embedding_space.png          — t-SNE projection of image and text embeddings
"""

import matplotlib
matplotlib.use("Agg")

import sys
import time
import logging
import numpy as np
import torch
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE

from dataset import (
    build_dataset, class_captions_tensor, class_label,
    VOCAB_SIZE, MAX_LEN, COLORS, SHAPES,
)
from clip import CLIP, info_nce_loss

# ── reproducibility ──────────────────────────────────────────────────────────
SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)

# ── device ───────────────────────────────────────────────────────────────────
if torch.backends.mps.is_available():
    device = torch.device("mps")
elif torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")

# ── logging ──────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(message)s",
    handlers=[
        logging.FileHandler("train.log", mode="w"),
        logging.StreamHandler(sys.stdout),
    ],
)
log = logging.getLogger(__name__)


# ============================================================================
def zero_shot_accuracy(model: CLIP, X, Y, class_captions):
    """Classify each image by its most-similar class caption."""
    model.eval()
    with torch.no_grad():
        img_emb = model.encode_image(X.to(device))
        txt_emb = model.encode_text(class_captions.to(device))
        sims = img_emb @ txt_emb.T          # (N_img, 16 classes)
        preds = sims.argmax(dim=1).cpu()
    return (preds == Y).float().mean().item()


# ============================================================================
def plot_samples(X, captions_text, filename, n=16):
    """Grid of n example images with their captions underneath."""
    fig, axes = plt.subplots(4, 4, figsize=(8, 9))
    for ax, img, cap in zip(axes.flat, X[:n], captions_text[:n]):
        ax.imshow(img.permute(1, 2, 0).numpy())
        ax.set_title(cap, fontsize=8)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(filename, dpi=150)
    plt.close(fig)
    log.info(f"Saved {filename}")


def plot_similarity_matrix(model, X, class_captions, filename, k=16):
    """Image↔caption similarity matrix on a small held-out batch."""
    model.eval()
    with torch.no_grad():
        img_emb = model.encode_image(X[:k].to(device))
        txt_emb = model.encode_text(class_captions.to(device))
        sims = (img_emb @ txt_emb.T).cpu().numpy()

    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(sims, cmap="viridis", aspect="auto")
    ax.set_xlabel("Class caption")
    ax.set_ylabel("Image")
    class_names = [class_label(i) for i in range(len(class_captions))]
    ax.set_xticks(range(len(class_names)))
    ax.set_xticklabels(class_names, rotation=60, ha="right", fontsize=7)
    fig.colorbar(im, ax=ax, label="cosine similarity")
    ax.set_title("CLIP image↔caption similarity (held-out images)")
    fig.tight_layout()
    fig.savefig(filename, dpi=150)
    plt.close(fig)
    log.info(f"Saved {filename}")


def plot_curves(losses, zs_accs, filename):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].plot(losses, color="#4C72B0", linewidth=2)
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("InfoNCE loss")
    axes[0].set_title("Contrastive training loss")
    axes[1].plot(zs_accs, color="#DD8452", linewidth=2)
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Zero-shot accuracy")
    axes[1].set_ylim(0, 1.05)
    axes[1].set_title("Zero-shot classification accuracy (16-way)")
    fig.tight_layout()
    fig.savefig(filename, dpi=150)
    plt.close(fig)
    log.info(f"Saved {filename}")


def plot_embedding_space(model, X, Y, class_captions, filename, n_per_class=20):
    """t-SNE of image and text embeddings together."""
    model.eval()
    with torch.no_grad():
        # take a balanced subset of images
        idx_subset = []
        for c in range(16):
            ids = (Y == c).nonzero(as_tuple=True)[0][:n_per_class]
            idx_subset.append(ids)
        idx_subset = torch.cat(idx_subset)
        img_emb = model.encode_image(X[idx_subset].to(device)).cpu().numpy()
        txt_emb = model.encode_text(class_captions.to(device)).cpu().numpy()

    all_emb = np.concatenate([img_emb, txt_emb], axis=0)
    tsne = TSNE(n_components=2, perplexity=20, random_state=SEED, init="pca")
    coords = tsne.fit_transform(all_emb)
    img_coords = coords[: len(img_emb)]
    txt_coords = coords[len(img_emb):]

    fig, ax = plt.subplots(figsize=(8, 8))
    cmap = plt.get_cmap("tab20")
    Y_sub = Y[idx_subset].cpu().numpy()
    for c in range(16):
        mask = Y_sub == c
        ax.scatter(img_coords[mask, 0], img_coords[mask, 1],
                   color=cmap(c % 20), s=14, alpha=0.6,
                   label=class_label(c) if mask.sum() else None)
    for c in range(16):
        ax.scatter(txt_coords[c, 0], txt_coords[c, 1],
                   color=cmap(c % 20), s=200, marker="*",
                   edgecolor="black", linewidth=1)
    ax.set_title("t-SNE of image embeddings (dots) and text embeddings (stars)")
    fig.tight_layout()
    fig.savefig(filename, dpi=150)
    plt.close(fig)
    log.info(f"Saved {filename}")


# ============================================================================
def main():
    log.info("=" * 70)
    log.info("CLIP from Scratch — colored shapes synthetic dataset")
    log.info("=" * 70)
    log.info(f"Device: {device}")

    # ── Dataset ──────────────────────────────────────────────────────────────
    X, C, Y = build_dataset(n_per_class=200, seed=SEED)
    log.info(f"Dataset: {X.size(0)} samples, "
             f"{len(COLORS) * len(SHAPES)} classes, image {tuple(X.shape[1:])}")
    # train / test split
    n_train = int(0.85 * X.size(0))
    X_tr, X_te = X[:n_train], X[n_train:]
    C_tr = C[:n_train]
    Y_tr, Y_te = Y[:n_train], Y[n_train:]
    log.info(f"  train {X_tr.size(0)}  test {X_te.size(0)}")

    captions_text = [class_label(int(y)) for y in Y_tr[:16]]
    plot_samples(X_tr, captions_text, "samples.png", n=16)

    # ── Model ────────────────────────────────────────────────────────────────
    model = CLIP(vocab_size=VOCAB_SIZE, max_len=MAX_LEN, embed_dim=64).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    log.info(f"Model parameters: {n_params:,}")

    # ── Training ────────────────────────────────────────────────────────────
    EPOCHS = 30
    BATCH = 64
    LR = 5e-4
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)

    losses, zs_accs = [], []
    class_caps = class_captions_tensor()

    t0 = time.time()
    for epoch in range(1, EPOCHS + 1):
        model.train()
        perm = torch.randperm(X_tr.size(0))
        epoch_loss = 0.0
        n_batches = 0
        for i in range(0, X_tr.size(0), BATCH):
            idx = perm[i:i + BATCH]
            xb = X_tr[idx].to(device)
            cb = C_tr[idx].to(device)
            logits, _, _ = model(xb, cb)
            loss = info_nce_loss(logits)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            epoch_loss += loss.item()
            n_batches += 1
        sched.step()

        zs_acc = zero_shot_accuracy(model, X_te, Y_te, class_caps)
        losses.append(epoch_loss / n_batches)
        zs_accs.append(zs_acc)
        log.info(f"Epoch {epoch:2d}/{EPOCHS}  loss={losses[-1]:.4f}  "
                 f"zero_shot_acc={zs_acc:.4f}")
    train_time = time.time() - t0
    log.info(f"\nTraining took {train_time:.1f}s on {device}")

    # ── Plots ────────────────────────────────────────────────────────────────
    plot_curves(losses, zs_accs, "training_curves.png")
    plot_similarity_matrix(model, X_te, class_caps, "similarity_matrix.png")
    try:
        plot_embedding_space(model, X_te, Y_te, class_caps, "embedding_space.png")
    except Exception as e:
        log.info(f"(t-SNE plot skipped: {e})")

    # ── Final eval ───────────────────────────────────────────────────────────
    final_zs = zero_shot_accuracy(model, X_te, Y_te, class_caps)
    log.info("\n" + "=" * 70)
    log.info("SUMMARY")
    log.info("=" * 70)
    log.info(f"Parameters       : {n_params:,}")
    log.info(f"Train samples    : {X_tr.size(0)}")
    log.info(f"Test samples     : {X_te.size(0)}")
    log.info(f"Training time    : {train_time:.1f}s on {device}")
    log.info(f"Final zero-shot acc on 16-way classification: {final_zs:.4f}")
    log.info("=" * 70)


if __name__ == "__main__":
    main()
