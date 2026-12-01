"""Part 2.3: Rigorous One-Factor-At-A-Time (OFAT) Empirical Study & Error Analysis.

Studies four design choices relative to the best MLP configuration from Q2.2 under a fixed
training budget (same number of epochs and updates for every run, 3 seeds each):
  1. Depth (number of hidden layers)
  2. Regularization (dropout probability)
  3. Optimizer & learning rate
  4. Input normalization & horizontal flip augmentation

Also computes per-class test accuracies (mean ± std over 3 seeds) and the test confusion
matrix for the best MLP model.
"""

import copy
import os
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from load_data import load_coco_dominant10, CLASSES
from data import channel_stats, image_loaders
from metrics import confusion_matrix, per_class_accuracy
from train import count_parameters, get_device
from models import MLP
from part2_utils import (
    DEFAULT_SEEDS,
    FIGURES_DIR,
    RESULTS_DIR,
    ensure_dirs,
    format_mean_std,
    load_json,
    mean_std,
    predict,
    print_confusion_matrix,
    save_json,
)
from q2_2_mlp_tuning import train_mlp_once


def _config_key(cfg):
    """Canonical hashable key to avoid re-running identical configs across OFAT tables."""
    keys = (
        "depth", "width", "activation", "dropout", "norm",
        "optimizer", "lr", "weight_decay", "momentum",
        "scheduler", "batch_size", "epochs", "patience",
        "normalize", "flip",
    )
    return tuple((k, cfg.get(k, None)) for k in keys)


def evaluate_config_3seeds(data, mean, std, cfg, seeds, cache, device):
    """Run one configuration across all seeds under a fixed budget (caching identical configs)."""
    key = _config_key(cfg)
    if key in cache:
        return cache[key]

    val_accs, train_accs, best_epochs, final_train_losses = [], [], [], []
    n_params = None
    for seed in seeds:
        model, history, best_val, train_acc, _ = train_mlp_once(
            data, mean, std, cfg, seed=seed, device=device, verbose=False
        )
        n_params = count_parameters(model)
        val_accs.append(float(best_val))
        train_accs.append(float(train_acc))
        best_epochs.append(int(history["best_epoch"]))
        final_train_losses.append(float(history["train_loss"][-1]))

    vm, vs = mean_std(val_accs)
    tm, ts = mean_std(train_accs)
    em, es = mean_std(best_epochs)
    lm, ls = mean_std(final_train_losses)

    res = {
        "num_params": int(n_params),
        "val_accs": val_accs,
        "train_accs": train_accs,
        "best_epochs": best_epochs,
        "val_mean": vm,
        "val_std": vs,
        "train_mean": tm,
        "train_std": ts,
        "gap_mean": tm - vm,
        "best_epoch_mean": em,
        "final_loss_mean": lm,
        "final_loss_std": ls,
    }
    cache[key] = res
    return res


def plot_empirical_study(studies_data, save_path):
    """Plot a 2x2 grid showing Train and Validation accuracy (mean ± std) for all 4 studies."""
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.8))
    axes = axes.flatten()

    for ax, study in zip(axes, studies_data):
        labels = [row["label"] for row in study["rows"]]
        x = list(range(len(labels)))
        val_m = [100.0 * row["val_mean"] for row in study["rows"]]
        val_s = [100.0 * row["val_std"] for row in study["rows"]]
        tr_m = [100.0 * row["train_mean"] for row in study["rows"]]
        tr_s = [100.0 * row["train_std"] for row in study["rows"]]

        ax.errorbar(x, val_m, yerr=val_s, marker="o", capsize=4, linewidth=2.0, color="tab:blue", label="Validation Acc")
        ax.errorbar(x, tr_m, yerr=tr_s, marker="s", capsize=4, linewidth=1.6, linestyle="--", color="tab:orange", alpha=0.85, label="Train Acc (at best ep)")

        # Highlight base configuration
        for idx, row in enumerate(study["rows"]):
            if row.get("is_base", False):
                ax.scatter([idx], [val_m[idx]], color="tab:red", s=70, zorder=6, label="Base config")

        ax.set_title(study["title"], fontsize=11)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=18, ha="right", fontsize=8.5)
        ax.set_ylabel("Accuracy (%)")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8, loc="best")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_and_per_class(cm_avg, per_class_mean, per_class_std, save_path):
    """Plot annotated 10x10 confusion matrix alongside per-class test accuracies."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.4), gridspec_kw={"width_ratios": [1.25, 1.0]})

    # Confusion matrix (averaged across 3 seeds, out of 100 test images per class)
    im = ax1.imshow(cm_avg.tolist(), cmap="Blues", aspect="auto")
    ax1.set_title("Best MLP: Test Confusion Matrix (Mean over 3 Seeds)")
    ax1.set_xlabel("Predicted Class")
    ax1.set_ylabel("True Class")
    ax1.set_xticks(range(len(CLASSES)))
    ax1.set_yticks(range(len(CLASSES)))
    ax1.set_xticklabels(CLASSES, rotation=40, ha="right", fontsize=9)
    ax1.set_yticklabels(CLASSES, fontsize=9)
    thresh = cm_avg.max().item() * 0.5
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            val = cm_avg[i, j].item()
            color = "white" if val > thresh else "black"
            ax1.text(j, i, f"{val:.1f}", ha="center", va="center", color=color, fontsize=8)
    fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.04)

    # Per-class test accuracy bar chart
    order = torch.argsort(per_class_mean, descending=False).tolist()
    y_pos = list(range(len(CLASSES)))
    ordered_names = [CLASSES[i] for i in order]
    ordered_m = [100.0 * per_class_mean[i].item() for i in order]
    ordered_s = [100.0 * per_class_std[i].item() for i in order]

    ax2.barh(y_pos, ordered_m, xerr=ordered_s, capsize=3, color="tab:blue", alpha=0.82)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(ordered_names, fontsize=9)
    ax2.set_xlabel("Test Accuracy (%)")
    ax2.set_title("Best MLP: Per-Class Test Accuracy (Mean ± Std)")
    ax2.set_xlim(0, 100)
    ax2.grid(True, axis="x", alpha=0.3)
    for y, m, s in zip(y_pos, ordered_m, ordered_s):
        ax2.text(m + s + 1.2, y, f"{m:.1f}%", va="center", fontsize=8.5)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def run_q2_3(seeds=DEFAULT_SEEDS, budget_epochs=30):
    ensure_dirs()
    device = get_device()
    data = load_coco_dominant10()
    mean, std = channel_stats(data["train"]["images"])

    # Load best MLP config from Q2.2
    q2_2 = load_json("q2_2_mlp.json")
    base_cfg = copy.deepcopy(q2_2["best_config"])
    # Fixed budget for every single run in Q2.3 (no early stopping so all runs have identical updates)
    base_cfg["epochs"] = budget_epochs
    base_cfg["patience"] = None
    base_cfg["normalize"] = True
    if "momentum" not in base_cfg:
        base_cfg["momentum"] = 0.9

    print("=" * 84)
    print(f"Q2.3: Rigorous Empirical Study (Fixed budget: {budget_epochs} epochs, seeds={list(seeds)})")
    print(f"Base config: {base_cfg['name']}")
    print("=" * 84)

    def variant(overrides):
        c = copy.deepcopy(base_cfg)
        c.update(overrides)
        return c

    # Construct 4 OFAT studies relative to base_cfg
    studies_spec = [
        {
            "id": "depth",
            "title": "Design Choice 1: Network Depth (Hidden Layers)",
            "variants": [
                (f"depth={d}", variant({"depth": d}), d == base_cfg["depth"])
                for d in (1, 2, 3, 4)
            ],
        },
        {
            "id": "dropout",
            "title": "Design Choice 2: Dropout Regularization",
            "variants": [
                (f"dropout={p}", variant({"dropout": p}), abs(p - base_cfg["dropout"]) < 1e-9)
                for p in (0.0, 0.2, 0.4, 0.6)
            ],
        },
        {
            "id": "optimizer_lr",
            "title": "Design Choice 3: Optimizer & Learning Rate",
            "variants": [
                (
                    "AdamW lr=1e-4",
                    variant({"optimizer": "adamw", "lr": 1e-4, "weight_decay": 1e-2}),
                    base_cfg["optimizer"] == "adamw" and abs(base_cfg["lr"] - 1e-4) < 1e-9,
                ),
                (
                    "AdamW lr=3e-4",
                    variant({"optimizer": "adamw", "lr": 3e-4, "weight_decay": 1e-2}),
                    base_cfg["optimizer"] == "adamw" and abs(base_cfg["lr"] - 3e-4) < 1e-9,
                ),
                (
                    "AdamW lr=1e-3",
                    variant({"optimizer": "adamw", "lr": 1e-3, "weight_decay": 1e-2}),
                    base_cfg["optimizer"] == "adamw" and abs(base_cfg["lr"] - 1e-3) < 1e-9,
                ),
                (
                    "AdamW lr=3e-3",
                    variant({"optimizer": "adamw", "lr": 3e-3, "weight_decay": 1e-2}),
                    base_cfg["optimizer"] == "adamw" and abs(base_cfg["lr"] - 3e-3) < 1e-9,
                ),
                (
                    "SGD+m lr=1e-2",
                    variant({"optimizer": "sgd", "lr": 1e-2, "momentum": 0.9, "weight_decay": 1e-3}),
                    base_cfg["optimizer"] == "sgd" and abs(base_cfg["lr"] - 1e-2) < 1e-9,
                ),
            ],
        },
        {
            "id": "norm_aug",
            "title": "Design Choice 4: Input Normalization & Horizontal Flip",
            "variants": [
                (
                    "[0,1] only, no flip",
                    variant({"normalize": False, "flip": False}),
                    False,
                ),
                (
                    "Standardized, no flip",
                    variant({"normalize": True, "flip": False}),
                    not base_cfg.get("flip", False),
                ),
                (
                    "Standardized + flip",
                    variant({"normalize": True, "flip": True}),
                    bool(base_cfg.get("flip", False)),
                ),
            ],
        },
    ]

    cache = {}
    base_res = evaluate_config_3seeds(data, mean, std, base_cfg, seeds, cache, device)
    studies_output = []

    for spec in studies_spec:
        print(f"\n--- {spec['title']} ---")
        print(f"{'Variant':<24} | {'Params':>9} | {'Train Acc':>14} | {'Val Acc':>14} | {'Gap(pp)':>7} | {'dVal(pp)':>8}")
        print("-" * 86)
        rows = []
        for label, cfg, is_base in spec["variants"]:
            res = evaluate_config_3seeds(data, mean, std, cfg, seeds, cache, device)
            dval = 100.0 * (res["val_mean"] - base_res["val_mean"])
            gap = 100.0 * res["gap_mean"]
            tag = " *" if is_base else ""
            print(
                f"{(label + tag):<24} | {res['num_params']:>9,} | "
                f"{format_mean_std(res['train_accs']):>14} | {format_mean_std(res['val_accs']):>14} | "
                f"{gap:+7.2f} | {dval:+8.2f}"
            )
            rows.append({
                "label": label,
                "is_base": is_base,
                **res,
                "delta_val_pp": dval,
            })
        studies_output.append({"id": spec["id"], "title": spec["title"], "rows": rows})

    study_fig_path = os.path.join(FIGURES_DIR, "q2_3_empirical_study.png")
    plot_empirical_study(studies_output, study_fig_path)

    # -------------------------------------------------------------------------
    # Per-class test accuracy & confusion matrix for the best MLP (Q2.2 checkpoints)
    # -------------------------------------------------------------------------
    print("\n" + "=" * 84)
    print("Q2.3: Best MLP Test Set Per-Class Accuracies & Confusion Matrix")
    print("=" * 84)

    _, _, test_loader = image_loaders(
        data, batch_size=q2_2["best_config"]["batch_size"], mean=mean, std=std, flip=False
    )
    test_labels = data["test"]["labels"]
    cms = []
    per_class_list = []

    for seed in seeds:
        ckpt_path = os.path.join(RESULTS_DIR, f"mlp_best_seed{seed}.pt")
        model = MLP(
            input_dim=3 * 64 * 64,
            num_classes=len(CLASSES),
            depth=q2_2["best_config"]["depth"],
            width=q2_2["best_config"]["width"],
            activation=q2_2["best_config"]["activation"],
            dropout=q2_2["best_config"]["dropout"],
            norm=q2_2["best_config"].get("norm", None),
        ).to(device)
        model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
        preds = predict(model, test_loader, device=device)
        cms.append(confusion_matrix(preds, test_labels, num_classes=len(CLASSES)))
        per_class_list.append(per_class_accuracy(preds, test_labels, num_classes=len(CLASSES)))

    per_class_stack = torch.stack(per_class_list, dim=0)  # (S, 10)
    pc_mean = per_class_stack.mean(dim=0)
    pc_std = per_class_stack.std(dim=0, correction=1)
    cm_avg = torch.stack([c.float() for c in cms], dim=0).mean(dim=0)

    print("\nPer-class test accuracy (mean ± std over 3 seeds):")
    for idx, cls in enumerate(CLASSES):
        print(f"  {cls:<12}: {100.0 * pc_mean[idx].item():5.2f} ± {100.0 * pc_std[idx].item():4.2f}%")

    print("\nSeed-0 Test Confusion Matrix (rows = true, cols = predicted):")
    print_confusion_matrix(cms[0], CLASSES)

    # Top off-diagonal confusions (averaged over 3 seeds)
    confusions = []
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            if i != j:
                confusions.append((cm_avg[i, j].item(), CLASSES[i], CLASSES[j]))
    confusions.sort(reverse=True)
    print("\nTop-8 Most Confused Pairs (True -> Predicted, mean count out of 100):")
    for count, t_cls, p_cls in confusions[:8]:
        print(f"  {t_cls:<11} -> {p_cls:<11}: {count:5.2f} / 100")

    cm_fig_path = os.path.join(FIGURES_DIR, "q2_3_confusion_matrix.png")
    plot_confusion_and_per_class(cm_avg, pc_mean, pc_std, cm_fig_path)
    print(f"\nSaved figures:\n  {study_fig_path}\n  {cm_fig_path}")

    out = {
        "seeds": list(seeds),
        "budget_epochs": budget_epochs,
        "base_config": base_cfg,
        "studies": studies_output,
        "per_class_test_accuracy": {
            cls: {"mean": float(pc_mean[i].item()), "std": float(pc_std[i].item())}
            for i, cls in enumerate(CLASSES)
        },
        "confusion_matrix_seed0": cms[0].tolist(),
        "confusion_matrix_mean": cm_avg.tolist(),
        "top_confusions": [
            {"true": t_cls, "pred": p_cls, "mean_count": float(cnt)}
            for cnt, t_cls, p_cls in confusions[:10]
        ],
    }
    save_json(out, "q2_3_empirical_study.json")
    return out


if __name__ == "__main__":
    run_q2_3()
