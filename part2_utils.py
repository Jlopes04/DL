"""Shared utilities for Part 2 (evaluation, shifts, pixel permutations, statistics, plotting).

Strict compliance with project rules: NO numpy imports; all tensor math uses PyTorch.
"""

import json
import os
import torch
import torch.nn.functional as F

from load_data import CLASSES, SPLITS
from metrics import accuracy


DEFAULT_SEEDS = (0, 1, 2)
FIGURES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def ensure_dirs():
    os.makedirs(FIGURES_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)


def save_json(obj, filename: str):
    ensure_dirs()
    path = os.path.join(RESULTS_DIR, filename)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
    return path


def load_json(filename: str):
    path = os.path.join(RESULTS_DIR, filename)
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def cross_entropy_loss(model, batch):
    """Standard cross-entropy loss function compatible with train.train()."""
    images, labels = batch
    return F.cross_entropy(model(images), labels)


@torch.no_grad()
def predict(model, loader, device=None) -> torch.Tensor:
    """Return predicted class indices (long tensor on CPU) for all items in `loader`."""
    was_training = model.training
    model.eval()
    if device is None:
        device = next(model.parameters()).device
    preds = [model(x.to(device)).argmax(dim=-1).cpu() for x, _ in loader]
    if was_training:
        model.train()
    return torch.cat(preds, dim=0)


@torch.no_grad()
def evaluate_accuracy(model, loader, device=None) -> float:
    """Compute classification accuracy of `model` over `loader` (safe for shuffled loaders)."""
    was_training = model.training
    model.eval()
    if device is None:
        device = next(model.parameters()).device
    preds, labels = [], []
    for x, y in loader:
        preds.append(model(x.to(device)).argmax(dim=-1).cpu())
        labels.append(y.cpu())
    if was_training:
        model.train()
    return accuracy(torch.cat(preds, dim=0), torch.cat(labels, dim=0))


def mean_std(values) -> tuple[float, float]:
    """Compute sample mean and standard deviation using PyTorch tensors only."""
    t = torch.tensor(list(values), dtype=torch.float64)
    mean = t.mean().item()
    std = t.std(correction=1).item() if len(t) > 1 else 0.0
    return mean, std


def format_mean_std(values, pct: bool = True, decimals: int = 2) -> str:
    """Format a sequence of metrics as 'mean ± std'."""
    m, s = mean_std(values)
    if pct:
        return f"{100.0 * m:.{decimals}f} ± {100.0 * s:.{decimals}f}%"
    return f"{m:.{decimals}f} ± {s:.{decimals}f}"


def shift_images(images: torch.Tensor, dx: int, dy: int = 0, mode: str = "zero") -> torch.Tensor:
    """Shift a batch of images (B, C, H, W) by (dx, dy) pixels.

    Positive `dx` shifts right; positive `dy` shifts down.
    Args:
        images: tensor of shape (B, C, H, W).
        dx: horizontal shift in pixels.
        dy: vertical shift in pixels.
        mode:
            - "zero": fill exposed border with 0.0 (equal to the per-channel mean after
              standardization).
            - "circular": wrap pixels around cyclically via torch.roll (as in Q1.1).
    """
    if dx == 0 and dy == 0:
        return images
    if mode == "circular":
        return torch.roll(images, shifts=(dy, dx), dims=(-2, -1))
    if mode != "zero":
        raise ValueError(f"Unsupported shift mode '{mode}'. Use 'zero' or 'circular'.")

    out = torch.zeros_like(images)
    _, _, h, w = images.shape

    src_y0 = max(0, -dy)
    src_y1 = min(h, h - dy)
    dst_y0 = max(0, dy)
    dst_y1 = min(h, h + dy)

    src_x0 = max(0, -dx)
    src_x1 = min(w, w - dx)
    dst_x0 = max(0, dx)
    dst_x1 = min(w, w + dx)

    if src_y1 > src_y0 and src_x1 > src_x0:
        out[:, :, dst_y0:dst_y1, dst_x0:dst_x1] = images[:, :, src_y0:src_y1, src_x0:src_x1]
    return out


@torch.no_grad()
def evaluate_shifted_accuracy(model, loader, shifts, mode: str = "zero", device=None) -> dict[int, float]:
    """Evaluate classification accuracy when test images are shifted horizontally by each s in `shifts`."""
    was_training = model.training
    model.eval()
    if device is None:
        device = next(model.parameters()).device
    results = {}
    for s in shifts:
        preds, labels = [], []
        for x, y in loader:
            x_shifted = shift_images(x, dx=s, dy=0, mode=mode).to(device)
            preds.append(model(x_shifted).argmax(dim=-1).cpu())
            labels.append(y.cpu())
        results[int(s)] = accuracy(torch.cat(preds, dim=0), torch.cat(labels, dim=0))
    if was_training:
        model.train()
    return results


def make_pixel_permutation(height: int = 64, width: int = 64, seed: int = 42) -> torch.Tensor:
    """Create one fixed random permutation of the H*W spatial pixel positions."""
    gen = torch.Generator().manual_seed(seed)
    return torch.randperm(height * width, generator=gen)


def apply_pixel_permutation(images: torch.Tensor, perm: torch.Tensor) -> torch.Tensor:
    """Apply spatial permutation `perm` (H*W,) to images of shape (N, C, H, W)."""
    n, c, h, w = images.shape
    assert perm.numel() == h * w, f"perm length {perm.numel()} != {h * w}"
    return images.reshape(n, c, h * w)[:, :, perm].reshape(n, c, h, w).contiguous()


def make_permuted_data(data: dict, perm: torch.Tensor) -> dict:
    """Return a copy of the dataset dict with identical spatial permutation applied to all splits."""
    permuted = {}
    for split in SPLITS:
        permuted[split] = {
            "images": apply_pixel_permutation(data[split]["images"], perm),
            "labels": data[split]["labels"],
            "captions": data[split]["captions"],
            "metadata": data[split]["metadata"],
        }
    return permuted


def normalize_weight_image(w_3hw: torch.Tensor, clip_quantile: float = 0.02) -> list:
    """Normalize a (3, H, W) weight tensor to [0, 1] (H, W, 3) nested list for matplotlib.imshow."""
    w = w_3hw.detach().cpu().float()
    lo = torch.quantile(w, clip_quantile)
    hi = torch.quantile(w, 1.0 - clip_quantile)
    if (hi - lo).item() < 1e-8:
        normed = torch.full_like(w, 0.5)
    else:
        normed = ((w - lo) / (hi - lo)).clamp(0.0, 1.0)
    return normed.permute(1, 2, 0).tolist()


def print_confusion_matrix(cm: torch.Tensor, class_names=CLASSES):
    """Pretty-print a confusion matrix tensor to stdout."""
    header = " " * 12 + " ".join(f"{c[:6]:>6}" for c in class_names)
    print(header)
    for i, c in enumerate(class_names):
        row = " ".join(f"{int(cm[i, j]):6d}" for j in range(len(class_names)))
        print(f"{c:>11} {row}")
