"""Part 2.1: Data exploration and Linear Baseline (multinomial logistic regression).

Loads COCO-Dominant10-64, computes training-set-only per-channel normalization statistics,
reports dataset splits/class counts/stats, trains a linear classifier with mini-batch SGD
over 3 random seeds, plots training loss and validation accuracy curves, and evaluates
the best-validation checkpoint on the test set.
"""

import os
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from load_data import load_coco_dominant10, CLASSES, SPLITS
from data import channel_stats, image_loaders
from train import set_seed, train, count_parameters, get_device
from models import LinearClassifier
from part2_utils import (
    DEFAULT_SEEDS,
    FIGURES_DIR,
    RESULTS_DIR,
    cross_entropy_loss,
    ensure_dirs,
    evaluate_accuracy,
    format_mean_std,
    mean_std,
    save_json,
)


def plot_linear_curves(histories, save_path):
    """Plot training loss and validation accuracy per epoch across seeds."""
    epochs = list(range(1, len(histories[0]["train_loss"]) + 1))
    train_losses = torch.tensor([h["train_loss"] for h in histories], dtype=torch.float32)
    val_accs = torch.tensor([h["val_score"] for h in histories], dtype=torch.float32)

    tl_mean, tl_std = train_losses.mean(dim=0), train_losses.std(dim=0, correction=1)
    va_mean, va_std = val_accs.mean(dim=0), val_accs.std(dim=0, correction=1)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))

    # Training loss
    ax = axes[0]
    for idx, h in enumerate(histories):
        ax.plot(epochs, h["train_loss"], alpha=0.35, linewidth=1.0, label=f"Seed {DEFAULT_SEEDS[idx]}")
    ax.plot(epochs, tl_mean.tolist(), color="tab:blue", linewidth=2.2, label="Mean")
    ax.fill_between(
        epochs,
        (tl_mean - tl_std).tolist(),
        (tl_mean + tl_std).tolist(),
        color="tab:blue",
        alpha=0.18,
    )
    ax.set_title("Linear Baseline: Training Loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Cross-Entropy Loss")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    # Validation accuracy
    ax = axes[1]
    for idx, h in enumerate(histories):
        ax.plot(epochs, [100.0 * v for v in h["val_score"]], alpha=0.35, linewidth=1.0, label=f"Seed {DEFAULT_SEEDS[idx]}")
    ax.plot(epochs, (100.0 * va_mean).tolist(), color="tab:orange", linewidth=2.2, label="Mean")
    ax.fill_between(
        epochs,
        (100.0 * (va_mean - va_std)).tolist(),
        (100.0 * (va_mean + va_std)).tolist(),
        color="tab:orange",
        alpha=0.18,
    )
    best_ep = int(va_mean.argmax().item()) + 1
    ax.axvline(best_ep, color="gray", linestyle="--", linewidth=1.0, label=f"Best mean ep ({best_ep})")
    ax.set_title("Linear Baseline: Validation Accuracy")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation Accuracy (%)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def run_q2_1(seeds=DEFAULT_SEEDS, batch_size=64, lr=1e-3, epochs=30, verbose=True):
    ensure_dirs()
    device = get_device()
    data = load_coco_dominant10()

    # 1. Dataset statistics (computed on training set only for normalization)
    mean, std = channel_stats(data["train"]["images"])

    print("=" * 72)
    print("Q2.1: Dataset Summary & Per-Channel Normalization Statistics")
    print("=" * 72)
    split_summary = {}
    for split in SPLITS:
        labels = data[split]["labels"]
        counts = torch.bincount(labels, minlength=len(CLASSES)).tolist()
        split_summary[split] = {
            "num_examples": int(len(labels)),
            "class_counts": {c: int(n) for c, n in zip(CLASSES, counts)},
        }
        print(f"{split:>10}: {len(labels):5d} images | per-class counts: {counts}")

    print("\nTraining-set channel statistics (pixels scaled to [0, 1]):")
    for ch_name, m, s in zip(("R", "G", "B"), mean.tolist(), std.tolist()):
        print(f"  Channel {ch_name}: mean = {m:.6f}, std = {s:.6f}")

    # 2. Train linear classifier with mini-batch SGD across seeds
    print("\n" + "=" * 72)
    print(f"Q2.1: Training Linear Classifier (SGD, lr={lr}, batch_size={batch_size}, epochs={epochs})")
    print(f"Device: {device} | Seeds: {list(seeds)}")
    print("=" * 72)

    histories = []
    val_accs = []
    test_accs = []
    best_epochs = []
    num_params = None

    for seed in seeds:
        set_seed(seed)
        train_loader, val_loader, test_loader = image_loaders(
            data, batch_size=batch_size, mean=mean, std=std, flip=False
        )
        model = LinearClassifier(input_dim=3 * 64 * 64, num_classes=len(CLASSES))
        num_params = count_parameters(model)
        optimizer = torch.optim.SGD(model.parameters(), lr=lr)

        if verbose:
            print(f"\n--- Linear Baseline | Seed {seed} (params: {num_params:,}) ---")
        history = train(
            model,
            optimizer,
            loss_fn=cross_entropy_loss,
            train_loader=train_loader,
            val_score_fn=lambda m: evaluate_accuracy(m, val_loader, device=device),
            epochs=epochs,
            device=device,
            verbose=verbose,
        )
        best_val = max(history["val_score"])
        test_acc = evaluate_accuracy(model, test_loader, device=device)

        histories.append(history)
        val_accs.append(best_val)
        test_accs.append(test_acc)
        best_epochs.append(history["best_epoch"])

        print(f"Seed {seed}: best_epoch={history['best_epoch']:2d} | val_acc={100*best_val:.2f}% | test_acc={100*test_acc:.2f}%")

        # Save seed-0 checkpoint for Q2.4 class template visualization
        if seed == seeds[0]:
            ckpt_path = os.path.join(RESULTS_DIR, "linear_seed0.pt")
            torch.save(model.state_dict(), ckpt_path)

    fig_path = os.path.join(FIGURES_DIR, "q2_1_linear_learning_curves.png")
    plot_linear_curves(histories, fig_path)

    val_m, val_s = mean_std(val_accs)
    test_m, test_s = mean_std(test_accs)
    print("\n" + "-" * 72)
    print(f"Linear Baseline Summary (seeds={list(seeds)}, params={num_params:,}):")
    print(f"  Best Val Accuracy : {format_mean_std(val_accs)}")
    print(f"  Test Accuracy     : {format_mean_std(test_accs)}")
    print(f"  Saved figure      : {fig_path}")
    print("-" * 72)

    result = {
        "seeds": list(seeds),
        "config": {"optimizer": "SGD", "lr": lr, "batch_size": batch_size, "epochs": epochs},
        "num_params": num_params,
        "dataset": split_summary,
        "normalization": {"mean": mean.tolist(), "std": std.tolist()},
        "per_seed": [
            {
                "seed": int(s),
                "best_epoch": int(be),
                "best_val_acc": float(va),
                "test_acc": float(ta),
                "train_loss": [float(v) for v in h["train_loss"]],
                "val_score": [float(v) for v in h["val_score"]],
            }
            for s, be, va, ta, h in zip(seeds, best_epochs, val_accs, test_accs, histories)
        ],
        "val_acc_mean": val_m,
        "val_acc_std": val_s,
        "test_acc_mean": test_m,
        "test_acc_std": test_s,
    }
    save_json(result, "q2_1_linear.json")
    return result


if __name__ == "__main__":
    run_q2_1()
