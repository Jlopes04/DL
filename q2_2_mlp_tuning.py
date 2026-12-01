"""Part 2.2: Configurable MLP implementation, validation tuning, and evaluation.

Searches systematically over MLP hyperparameters on the validation set (seed 0),
verifies the top-2 candidates over 3 seeds on validation, selects the best
configuration strictly by validation accuracy, evaluates it on the test set,
plots learning curves, and compares against the Q2.1 linear baseline.
"""

import os
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from load_data import load_coco_dominant10, CLASSES
from data import channel_stats, image_loaders
from train import set_seed, train, count_parameters, get_device
from models import MLP
from part2_utils import (
    DEFAULT_SEEDS,
    FIGURES_DIR,
    RESULTS_DIR,
    cross_entropy_loss,
    ensure_dirs,
    evaluate_accuracy,
    format_mean_std,
    load_json,
    mean_std,
    save_json,
)


def build_optimizer_and_scheduler(model, cfg):
    """Create optimizer and optional CosineAnnealingLR scheduler from a config dict."""
    opt_name = cfg["optimizer"].lower()
    if opt_name == "adamw":
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"]
        )
    elif opt_name == "sgd":
        optimizer = torch.optim.SGD(
            model.parameters(),
            lr=cfg["lr"],
            momentum=cfg.get("momentum", 0.9),
            weight_decay=cfg["weight_decay"],
        )
    else:
        raise ValueError(f"Unsupported optimizer: {opt_name}")

    scheduler = None
    if cfg.get("scheduler", "cosine") == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg["epochs"])
    return optimizer, scheduler


def train_mlp_once(data, mean, std, cfg, seed, device=None, verbose=False):
    """Train one MLP with the specified config and seed, returning (model, history, val_acc, train_acc)."""
    device = device or get_device()
    set_seed(seed)
    use_norm = cfg.get("normalize", True)
    train_loader, val_loader, test_loader = image_loaders(
        data,
        batch_size=cfg["batch_size"],
        mean=mean if use_norm else None,
        std=std if use_norm else None,
        flip=cfg.get("flip", False),
    )
    model = MLP(
        input_dim=3 * 64 * 64,
        num_classes=len(CLASSES),
        depth=cfg["depth"],
        width=cfg["width"],
        activation=cfg["activation"],
        dropout=cfg["dropout"],
        norm=cfg.get("norm", None),
    )
    optimizer, scheduler = build_optimizer_and_scheduler(model, cfg)
    history = train(
        model,
        optimizer,
        loss_fn=cross_entropy_loss,
        train_loader=train_loader,
        val_score_fn=lambda m: evaluate_accuracy(m, val_loader, device=device),
        epochs=cfg["epochs"],
        scheduler=scheduler,
        patience=cfg.get("patience", None),
        device=device,
        verbose=verbose,
    )
    # Evaluate training accuracy on the restored best checkpoint (deterministic, no flip)
    eval_train_loader, _, _ = image_loaders(
        data,
        batch_size=cfg["batch_size"],
        mean=mean if use_norm else None,
        std=std if use_norm else None,
        flip=False,
    )
    train_acc = evaluate_accuracy(model, eval_train_loader, device=device)
    best_val = max(history["val_score"])
    return model, history, best_val, train_acc, test_loader


def plot_mlp_curves(histories, seeds, title_suffix, save_path):
    """Plot training loss and validation accuracy learning curves across seeds."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    colors = ["tab:blue", "tab:orange", "tab:green", "tab:red"]

    for idx, (seed, h) in enumerate(zip(seeds, histories)):
        ep = list(range(1, len(h["train_loss"]) + 1))
        c = colors[idx % len(colors)]
        axes[0].plot(ep, h["train_loss"], color=c, linewidth=1.8, label=f"Seed {seed}")
        axes[1].plot(ep, [100.0 * v for v in h["val_score"]], color=c, linewidth=1.8, label=f"Seed {seed} (best ep {h['best_epoch']})")
        best_ep = h["best_epoch"]
        axes[1].scatter([best_ep], [100.0 * h["val_score"][best_ep - 1]], color=c, s=36, zorder=5)

    axes[0].set_title(f"Best MLP: Training Loss ({title_suffix})")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8)

    axes[1].set_title(f"Best MLP: Validation Accuracy ({title_suffix})")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Validation Accuracy (%)")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# Curated validation search grid exploring depth, width, activation, dropout, norm, optimizer, flip
CANDIDATE_CONFIGS = [
    {
        "name": "d2_w256_relu_do0.3_noBN_noFlip_adamw3e-4",
        "depth": 2, "width": 256, "activation": "relu", "dropout": 0.3,
        "norm": None, "optimizer": "adamw", "lr": 3e-4, "weight_decay": 1e-2,
        "scheduler": "cosine", "batch_size": 64, "epochs": 40, "patience": 10, "flip": False,
    },
    {
        "name": "d2_w256_relu_do0.3_noBN_flip_adamw3e-4",
        "depth": 2, "width": 256, "activation": "relu", "dropout": 0.3,
        "norm": None, "optimizer": "adamw", "lr": 3e-4, "weight_decay": 1e-2,
        "scheduler": "cosine", "batch_size": 64, "epochs": 40, "patience": 10, "flip": True,
    },
    {
        "name": "d2_w256_gelu_do0.3_noBN_flip_adamw3e-4",
        "depth": 2, "width": 256, "activation": "gelu", "dropout": 0.3,
        "norm": None, "optimizer": "adamw", "lr": 3e-4, "weight_decay": 1e-2,
        "scheduler": "cosine", "batch_size": 64, "epochs": 40, "patience": 10, "flip": True,
    },
    {
        "name": "d2_w256_relu_do0.3_BN_flip_adamw1e-3",
        "depth": 2, "width": 256, "activation": "relu", "dropout": 0.3,
        "norm": "batchnorm", "optimizer": "adamw", "lr": 1e-3, "weight_decay": 1e-2,
        "scheduler": "cosine", "batch_size": 64, "epochs": 40, "patience": 10, "flip": True,
    },
    {
        "name": "d2_w256_gelu_do0.4_BN_flip_adamw1e-3",
        "depth": 2, "width": 256, "activation": "gelu", "dropout": 0.4,
        "norm": "batchnorm", "optimizer": "adamw", "lr": 1e-3, "weight_decay": 1e-2,
        "scheduler": "cosine", "batch_size": 64, "epochs": 40, "patience": 10, "flip": True,
    },
    {
        "name": "d2_w512_gelu_do0.4_BN_flip_adamw1e-3",
        "depth": 2, "width": 512, "activation": "gelu", "dropout": 0.4,
        "norm": "batchnorm", "optimizer": "adamw", "lr": 1e-3, "weight_decay": 1e-2,
        "scheduler": "cosine", "batch_size": 64, "epochs": 40, "patience": 10, "flip": True,
    },
    {
        "name": "d3_w256_gelu_do0.4_BN_flip_adamw1e-3",
        "depth": 3, "width": 256, "activation": "gelu", "dropout": 0.4,
        "norm": "batchnorm", "optimizer": "adamw", "lr": 1e-3, "weight_decay": 1e-2,
        "scheduler": "cosine", "batch_size": 64, "epochs": 40, "patience": 10, "flip": True,
    },
    {
        "name": "d2_w256_gelu_do0.3_BN_flip_sgd1e-2",
        "depth": 2, "width": 256, "activation": "gelu", "dropout": 0.3,
        "norm": "batchnorm", "optimizer": "sgd", "lr": 1e-2, "momentum": 0.9, "weight_decay": 1e-3,
        "scheduler": "cosine", "batch_size": 64, "epochs": 40, "patience": 10, "flip": True,
    },
    {
        "name": "d2_w512_relu_do0.5_BN_flip_adamw5e-4",
        "depth": 2, "width": 512, "activation": "relu", "dropout": 0.5,
        "norm": "batchnorm", "optimizer": "adamw", "lr": 5e-4, "weight_decay": 1e-2,
        "scheduler": "cosine", "batch_size": 64, "epochs": 40, "patience": 10, "flip": True,
    },
    {
        "name": "d1_w512_gelu_do0.4_BN_flip_adamw1e-3",
        "depth": 1, "width": 512, "activation": "gelu", "dropout": 0.4,
        "norm": "batchnorm", "optimizer": "adamw", "lr": 1e-3, "weight_decay": 1e-2,
        "scheduler": "cosine", "batch_size": 64, "epochs": 40, "patience": 10, "flip": True,
    },
]


def run_q2_2(seeds=DEFAULT_SEEDS, verbose=False):
    ensure_dirs()
    device = get_device()
    data = load_coco_dominant10()
    mean, std = channel_stats(data["train"]["images"])

    print("=" * 78)
    print("Q2.2 Stage 1: MLP Validation Hyperparameter Search (Seed 0, val set only)")
    print(f"Device: {device}")
    print("=" * 78)

    search_results = []
    for cfg in CANDIDATE_CONFIGS:
        model, history, best_val, train_acc, _ = train_mlp_once(
            data, mean, std, cfg, seed=seeds[0], device=device, verbose=False
        )
        n_params = count_parameters(model)
        rec = {
            "name": cfg["name"],
            "config": cfg,
            "num_params": n_params,
            "best_val_acc": float(best_val),
            "train_acc_at_best": float(train_acc),
            "best_epoch": int(history["best_epoch"]),
            "epochs_run": len(history["train_loss"]),
        }
        search_results.append(rec)
        print(
            f"{cfg['name']:<44} | params={n_params:>9,} | "
            f"val={100*best_val:5.2f}% | train={100*train_acc:5.2f}% | ep={history['best_epoch']:2d}/{len(history['train_loss']):2d}"
        )

    # Sort candidates by validation accuracy (descending)
    ranked = sorted(search_results, key=lambda r: r["best_val_acc"], reverse=True)
    top2 = ranked[:2]

    print("\n" + "=" * 78)
    print("Q2.2 Stage 2: 3-Seed Validation Verification of Top-2 Candidates")
    print("=" * 78)

    top2_runs = {}
    for cand in top2:
        cfg = cand["config"]
        val_accs, train_accs, histories, models_by_seed = [], [], [], {}
        test_loader_ref = None
        for seed in seeds:
            model, history, best_val, train_acc, test_loader = train_mlp_once(
                data, mean, std, cfg, seed=seed, device=device, verbose=verbose
            )
            val_accs.append(best_val)
            train_accs.append(train_acc)
            histories.append(history)
            models_by_seed[seed] = model
            test_loader_ref = test_loader
        vm, vs = mean_std(val_accs)
        print(
            f"{cfg['name']:<44} | Val Acc (3 seeds): {format_mean_std(val_accs)} | "
            f"Train Acc: {format_mean_std(train_accs)}"
        )
        top2_runs[cfg["name"]] = {
            "config": cfg,
            "num_params": cand["num_params"],
            "val_accs": val_accs,
            "train_accs": train_accs,
            "val_mean": vm,
            "val_std": vs,
            "histories": histories,
            "models": models_by_seed,
            "test_loader": test_loader_ref,
        }

    # Select final best configuration strictly on 3-seed mean validation accuracy
    best_name = max(top2_runs, key=lambda k: top2_runs[k]["val_mean"])
    best_run = top2_runs[best_name]
    best_cfg = best_run["config"]

    # Evaluate ONLY the selected best configuration on the test set
    test_accs = []
    for seed in seeds:
        model = best_run["models"][seed]
        test_acc = evaluate_accuracy(model, best_run["test_loader"], device=device)
        test_accs.append(test_acc)
        ckpt_path = os.path.join(RESULTS_DIR, f"mlp_best_seed{seed}.pt")
        torch.save(model.state_dict(), ckpt_path)

    fig_path = os.path.join(FIGURES_DIR, "q2_2_mlp_learning_curves.png")
    title_suffix = f"d={best_cfg['depth']}, w={best_cfg['width']}, {best_cfg['activation'].upper()}, do={best_cfg['dropout']}"
    plot_mlp_curves(best_run["histories"], seeds, title_suffix, fig_path)

    val_m, val_s = mean_std(best_run["val_accs"])
    tr_m, tr_s = mean_std(best_run["train_accs"])
    test_m, test_s = mean_std(test_accs)

    print("\n" + "=" * 78)
    print("Q2.2 Selected Best MLP Summary")
    print("=" * 78)
    print(f"Selected config : {best_name}")
    print(f"Parameters      : {best_run['num_params']:,}")
    print(f"Train Accuracy  : {format_mean_std(best_run['train_accs'])}")
    print(f"Val Accuracy    : {format_mean_std(best_run['val_accs'])}")
    print(f"Test Accuracy   : {format_mean_std(test_accs)}")
    print(f"Saved figure    : {fig_path}")

    # Compare with Q2.1 linear baseline if available
    linear_path = os.path.join(RESULTS_DIR, "q2_1_linear.json")
    if os.path.exists(linear_path):
        lin = load_json("q2_1_linear.json")
        gain = 100.0 * (test_m - lin["test_acc_mean"])
        print(
            f"vs Linear Baseline ({100*lin['test_acc_mean']:.2f} ± {100*lin['test_acc_std']:.2f}%): "
            f"{gain:+.2f} percentage points on test set"
        )

    result = {
        "seeds": list(seeds),
        "stage1_search": search_results,
        "stage2_top2_val": {
            k: {
                "val_accs": [float(v) for v in r["val_accs"]],
                "train_accs": [float(v) for v in r["train_accs"]],
                "val_mean": float(r["val_mean"]),
                "val_std": float(r["val_std"]),
            }
            for k, r in top2_runs.items()
        },
        "best_config": best_cfg,
        "num_params": int(best_run["num_params"]),
        "per_seed": [
            {
                "seed": int(s),
                "best_epoch": int(h["best_epoch"]),
                "train_acc": float(tr),
                "val_acc": float(va),
                "test_acc": float(te),
                "train_loss": [float(v) for v in h["train_loss"]],
                "val_score": [float(v) for v in h["val_score"]],
            }
            for s, h, tr, va, te in zip(
                seeds, best_run["histories"], best_run["train_accs"], best_run["val_accs"], test_accs
            )
        ],
        "train_acc_mean": tr_m,
        "train_acc_std": tr_s,
        "val_acc_mean": val_m,
        "val_acc_std": val_s,
        "test_acc_mean": test_m,
        "test_acc_std": test_s,
    }
    save_json(result, "q2_2_mlp.json")
    return result


if __name__ == "__main__":
    run_q2_2()
