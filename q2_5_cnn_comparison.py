"""Part 2.5: From MLPs to CNNs — Architecture, Comparison, and Inductive Bias Tests.

1. Trains a compact SmallCNN (far fewer parameters than the best MLP) using the same
   training protocol as Q2.2 across 3 random seeds.
2. Compares Linear Baseline (Q2.1), Best MLP (Q2.2), and SmallCNN on validation and
   test accuracy (mean ± std over 3 seeds) and parameter count.
3. Repeats BOTH controlled experiments from Q2.4 with the CNN:
   (i)  Horizontal spatial shifts (s = 0, 1, 2, 3, 4, 6, 8, 12, 16 pixels)
   (ii) Fixed random pixel-position permutation (same permutation as Q2.4, retrained
        from scratch across 3 seeds).
"""

import copy
import os
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from load_data import load_coco_dominant10, CLASSES
from data import channel_stats, image_loaders
from train import set_seed, train, count_parameters, get_device
from models import SmallCNN
from part2_utils import (
    DEFAULT_SEEDS,
    FIGURES_DIR,
    RESULTS_DIR,
    cross_entropy_loss,
    ensure_dirs,
    evaluate_accuracy,
    evaluate_shifted_accuracy,
    format_mean_std,
    load_json,
    make_permuted_data,
    make_pixel_permutation,
    mean_std,
    save_json,
)
from q2_2_mlp_tuning import build_optimizer_and_scheduler
from q2_4_mlp_inductive_biases import PERM_SEED, SHIFTS


CNN_CHANNELS = (16, 32, 64, 128)
CNN_BLOCKS_PER_STAGE = 1
CNN_DROPOUT = 0.2


def train_cnn_once(data, mean, std, cfg, seed, channels=CNN_CHANNELS,
                   blocks_per_stage=CNN_BLOCKS_PER_STAGE, cnn_dropout=CNN_DROPOUT,
                   device=None, verbose=False):
    """Train one SmallCNN using the same protocol dictionary as the best MLP."""
    device = device or get_device()
    set_seed(seed)
    train_loader, val_loader, test_loader = image_loaders(
        data,
        batch_size=cfg["batch_size"],
        mean=mean,
        std=std,
        flip=cfg.get("flip", False),
    )
    model = SmallCNN(
        in_channels=3,
        num_classes=len(CLASSES),
        channels=channels,
        blocks_per_stage=blocks_per_stage,
        dropout=cnn_dropout,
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
    eval_train_loader, _, _ = image_loaders(
        data, batch_size=cfg["batch_size"], mean=mean, std=std, flip=False
    )
    train_acc = evaluate_accuracy(model, eval_train_loader, device=device)
    best_val = max(history["val_score"])
    return model, history, best_val, train_acc, test_loader


def plot_model_comparison(linear_res, mlp_res, cnn_histories, cnn_test_accs, cnn_params, seeds, save_path):
    """Plot CNN learning curves alongside a 3-model test accuracy & parameter comparison."""
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.3))
    colors = ["tab:blue", "tab:orange", "tab:green"]

    # Panel 1: CNN training loss
    for idx, (s, h) in enumerate(zip(seeds, cnn_histories)):
        ep = list(range(1, len(h["train_loss"]) + 1))
        axes[0].plot(ep, h["train_loss"], color=colors[idx % len(colors)], linewidth=1.8, label=f"Seed {s}")
    axes[0].set_title("SmallCNN: Training Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8)

    # Panel 2: CNN validation accuracy
    for idx, (s, h) in enumerate(zip(seeds, cnn_histories)):
        ep = list(range(1, len(h["val_score"]) + 1))
        axes[1].plot(ep, [100.0 * v for v in h["val_score"]], color=colors[idx % len(colors)], linewidth=1.8,
                     label=f"Seed {s} (best ep {h['best_epoch']})")
    axes[1].set_title("SmallCNN: Validation Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Validation Accuracy (%)")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=8)

    # Panel 3: Test accuracy comparison bar chart
    cnn_m, cnn_s = mean_std(cnn_test_accs)
    names = [
        f"Linear\n({linear_res['num_params']/1e3:.0f}K)",
        f"Best MLP\n({mlp_res['num_params']/1e6:.2f}M)",
        f"SmallCNN\n({cnn_params/1e3:.0f}K)",
    ]
    means = [100.0 * linear_res["test_acc_mean"], 100.0 * mlp_res["test_acc_mean"], 100.0 * cnn_m]
    stds = [100.0 * linear_res["test_acc_std"], 100.0 * mlp_res["test_acc_std"], 100.0 * cnn_s]
    bar_colors = ["tab:gray", "tab:orange", "tab:blue"]
    bars = axes[2].bar(names, means, yerr=stds, capsize=5, color=bar_colors, alpha=0.88)
    axes[2].set_title("Test Accuracy Comparison (Mean ± Std)")
    axes[2].set_ylabel("Test Accuracy (%)")
    axes[2].set_ylim(0, max(means) + 14)
    axes[2].grid(True, axis="y", alpha=0.3)
    for bar, m, s in zip(bars, means, stds):
        axes[2].text(bar.get_x() + bar.get_width() / 2, m + s + 1.5, f"{m:.1f}±{s:.1f}%",
                     ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_shift_comparison(shifts, mlp_zero, cnn_zero, mlp_circ, cnn_circ, save_path):
    """Compare MLP vs CNN under horizontal spatial shifts (absolute and relative accuracy)."""
    s_list = list(shifts)
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.5))

    # Absolute accuracy (zero-padded and circular)
    ax = axes[0]
    for label, stats, color, ls, mk in [
        ("CNN (zero-pad)", cnn_zero, "tab:blue", "-", "o"),
        ("CNN (circular)", cnn_circ, "tab:cyan", "--", "^"),
        ("MLP (zero-pad)", mlp_zero, "tab:orange", "-", "s"),
        ("MLP (circular)", mlp_circ, "tab:red", "--", "d"),
    ]:
        m = [100.0 * stats[s]["mean"] for s in s_list]
        sd = [100.0 * stats[s]["std"] for s in s_list]
        ax.errorbar(s_list, m, yerr=sd, marker=mk, linestyle=ls, color=color, capsize=3.5, linewidth=1.8, label=label)
    ax.axhline(10.0, color="gray", linestyle=":", linewidth=1.1, label="Random chance (10%)")
    ax.set_title("Test Accuracy vs Horizontal Shift")
    ax.set_xlabel("Horizontal Shift (pixels)")
    ax.set_ylabel("Test Accuracy (%)")
    ax.set_xticks(s_list)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    # Relative accuracy retention: acc(s) / acc(0)
    ax = axes[1]
    for label, stats, color, ls, mk in [
        ("CNN (zero-pad)", cnn_zero, "tab:blue", "-", "o"),
        ("CNN (circular)", cnn_circ, "tab:cyan", "--", "^"),
        ("MLP (zero-pad)", mlp_zero, "tab:orange", "-", "s"),
        ("MLP (circular)", mlp_circ, "tab:red", "--", "d"),
    ]:
        base = stats[0]["mean"]
        rel = [100.0 * stats[s]["mean"] / base for s in s_list]
        ax.plot(s_list, rel, marker=mk, linestyle=ls, color=color, linewidth=2.0, label=label)
    ax.set_title("Relative Accuracy Retention: Acc(s) / Acc(0)")
    ax.set_xlabel("Horizontal Shift (pixels)")
    ax.set_ylabel("Retained Accuracy (% of unshifted)")
    ax.set_xticks(s_list)
    ax.set_ylim(0, 110)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_permutation_comparison(mlp_orig, mlp_perm, cnn_orig, cnn_perm, save_path):
    """Grouped bar chart comparing Original vs Pixel-Permuted test accuracy for MLP and CNN."""
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    groups = ["Best MLP\n(flip=False)", "SmallCNN\n(flip=False)"]
    orig_m = [100.0 * mlp_orig["test_mean"], 100.0 * cnn_orig["test_mean"]]
    orig_s = [100.0 * mlp_orig["test_std"], 100.0 * cnn_orig["test_std"]]
    perm_m = [100.0 * mlp_perm["test_mean"], 100.0 * cnn_perm["test_mean"]]
    perm_s = [100.0 * mlp_perm["test_std"], 100.0 * cnn_perm["test_std"]]

    x0 = [0.0, 1.0]
    w = 0.32
    b1 = ax.bar([v - w / 2 for v in x0], orig_m, yerr=orig_s, width=w, capsize=5, color="tab:blue", label="Original Images")
    b2 = ax.bar([v + w / 2 for v in x0], perm_m, yerr=perm_s, width=w, capsize=5, color="tab:red", alpha=0.85, label="Fixed Pixel Permutation")

    for bars, ms, ss in [(b1, orig_m, orig_s), (b2, perm_m, perm_s)]:
        for bar, m, s in zip(bars, ms, ss):
            ax.text(bar.get_x() + bar.get_width() / 2, m + s + 1.2, f"{m:.1f}±{s:.1f}%",
                    ha="center", va="bottom", fontsize=9, fontweight="bold")

    ax.set_xticks(x0)
    ax.set_xticklabels(groups, fontsize=10)
    ax.set_ylabel("Test Accuracy (%)")
    ax.set_title("Effect of Fixed Random Pixel Permutation: MLP vs SmallCNN")
    ax.set_ylim(0, max(orig_m + perm_m) + 14)
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=9)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def run_q2_5(seeds=DEFAULT_SEEDS, shifts=SHIFTS, perm_seed=PERM_SEED, verbose=True):
    ensure_dirs()
    device = get_device()
    data = load_coco_dominant10()
    mean, std = channel_stats(data["train"]["images"])

    q2_1 = load_json("q2_1_linear.json")
    q2_2 = load_json("q2_2_mlp.json")
    q2_4 = load_json("q2_4_mlp_inductive_biases.json")

    # Use the EXACT same training protocol as the best MLP from Q2.2
    protocol_cfg = copy.deepcopy(q2_2["best_config"])

    print("=" * 80)
    print(f"Q2.5: Training SmallCNN (channels={CNN_CHANNELS}, blocks/stage={CNN_BLOCKS_PER_STAGE})")
    print(f"Protocol (matched to Q2.2 Best MLP): opt={protocol_cfg['optimizer']}, lr={protocol_cfg['lr']}, "
          f"wd={protocol_cfg['weight_decay']}, epochs={protocol_cfg['epochs']}, "
          f"patience={protocol_cfg['patience']}, flip={protocol_cfg['flip']}")
    print(f"Device: {device} | Seeds: {list(seeds)}")
    print("=" * 80)

    cnn_models = []
    cnn_histories = []
    cnn_train_accs, cnn_val_accs, cnn_test_accs = [], [], []
    cnn_params = None

    for seed in seeds:
        if verbose:
            print(f"\n--- SmallCNN | Seed {seed} ---")
        model, history, best_val, train_acc, test_loader = train_cnn_once(
            data, mean, std, protocol_cfg, seed=seed, device=device, verbose=verbose
        )
        cnn_params = count_parameters(model)
        test_acc = evaluate_accuracy(model, test_loader, device=device)

        cnn_models.append(model)
        cnn_histories.append(history)
        cnn_train_accs.append(float(train_acc))
        cnn_val_accs.append(float(best_val))
        cnn_test_accs.append(float(test_acc))

        ckpt_path = os.path.join(RESULTS_DIR, f"cnn_best_seed{seed}.pt")
        torch.save(model.state_dict(), ckpt_path)
        print(f"Seed {seed}: best_ep={history['best_epoch']:2d} | train={100*train_acc:.2f}% | "
              f"val={100*best_val:.2f}% | test={100*test_acc:.2f}%")

    # 3-Model Comparison Table
    cnn_val_m, cnn_val_s = mean_std(cnn_val_accs)
    cnn_test_m, cnn_test_s = mean_std(cnn_test_accs)
    cnn_tr_m, cnn_tr_s = mean_std(cnn_train_accs)

    print("\n" + "=" * 80)
    print("Q2.5 Model Comparison (Mean ± Std over 3 Seeds)")
    print("=" * 80)
    print(f"{'Model':<20} | {'Parameters':>11} | {'Val Accuracy':>15} | {'Test Accuracy':>15}")
    print("-" * 70)
    print(f"{'Linear Baseline':<20} | {q2_1['num_params']:>11,} | "
          f"{100*q2_1['val_acc_mean']:5.2f} ± {100*q2_1['val_acc_std']:4.2f}% | "
          f"{100*q2_1['test_acc_mean']:5.2f} ± {100*q2_1['test_acc_std']:4.2f}%")
    print(f"{'Best MLP':<20} | {q2_2['num_params']:>11,} | "
          f"{100*q2_2['val_acc_mean']:5.2f} ± {100*q2_2['val_acc_std']:4.2f}% | "
          f"{100*q2_2['test_acc_mean']:5.2f} ± {100*q2_2['test_acc_std']:4.2f}%")
    print(f"{'SmallCNN':<20} | {cnn_params:>11,} | "
          f"{100*cnn_val_m:5.2f} ± {100*cnn_val_s:4.2f}% | "
          f"{100*cnn_test_m:5.2f} ± {100*cnn_test_s:4.2f}%")
    print(f"\nParameter ratio (MLP / SmallCNN): {q2_2['num_params'] / cnn_params:.1f}x fewer parameters in SmallCNN!")

    comp_fig = os.path.join(FIGURES_DIR, "q2_5_model_comparison.png")
    plot_model_comparison(q2_1, q2_2, cnn_histories, cnn_test_accs, cnn_params, seeds, comp_fig)

    # -------------------------------------------------------------------------
    # Repeat Experiment (i): Spatial Shifts on Test Images
    # -------------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("Q2.5 Shift Experiment: SmallCNN vs Best MLP on Shifted Test Images")
    print("=" * 80)

    _, _, test_loader = image_loaders(
        data, batch_size=protocol_cfg["batch_size"], mean=mean, std=std, flip=False
    )
    cnn_zero_by_s = {s: [] for s in shifts}
    cnn_circ_by_s = {s: [] for s in shifts}
    for m in cnn_models:
        zr = evaluate_shifted_accuracy(m, test_loader, shifts=shifts, mode="zero", device=device)
        cr = evaluate_shifted_accuracy(m, test_loader, shifts=shifts, mode="circular", device=device)
        for s in shifts:
            cnn_zero_by_s[s].append(zr[s])
            cnn_circ_by_s[s].append(cr[s])

    cnn_zero_stats, cnn_circ_stats = {}, {}
    mlp_zero_stats = {int(k): v for k, v in q2_4["mlp_shifts_zero"].items()}
    mlp_circ_stats = {int(k): v for k, v in q2_4["mlp_shifts_circular"].items()}

    print(f"{'Shift':>5} | {'MLP (zero)':>14} | {'CNN (zero)':>14} | {'MLP (circ)':>14} | {'CNN (circ)':>14}")
    print("-" * 74)
    for s in shifts:
        zm, zs = mean_std(cnn_zero_by_s[s])
        cm, cs = mean_std(cnn_circ_by_s[s])
        cnn_zero_stats[s] = {"mean": zm, "std": zs, "per_seed": cnn_zero_by_s[s]}
        cnn_circ_stats[s] = {"mean": cm, "std": cs, "per_seed": cnn_circ_by_s[s]}
        print(
            f"{s:>5d} | "
            f"{100*mlp_zero_stats[s]['mean']:5.2f} ± {100*mlp_zero_stats[s]['std']:4.2f}% | "
            f"{100*zm:5.2f} ± {100*zs:4.2f}% | "
            f"{100*mlp_circ_stats[s]['mean']:5.2f} ± {100*mlp_circ_stats[s]['std']:4.2f}% | "
            f"{100*cm:5.2f} ± {100*cs:4.2f}%"
        )

    shift_fig = os.path.join(FIGURES_DIR, "q2_5_shift_comparison.png")
    plot_shift_comparison(shifts, mlp_zero_stats, cnn_zero_stats, mlp_circ_stats, cnn_circ_stats, shift_fig)

    # -------------------------------------------------------------------------
    # Repeat Experiment (ii): Fixed Random Pixel Permutation (same perm as Q2.4)
    # -------------------------------------------------------------------------
    print("\n" + "=" * 80)
    print(f"Q2.5 Pixel-Permutation Experiment (same perm_seed={perm_seed} as Q2.4, flip=False)")
    print("=" * 80)

    perm = make_pixel_permutation(64, 64, seed=perm_seed)
    perm_data = make_permuted_data(data, perm)
    perm_mean, perm_std = channel_stats(perm_data["train"]["images"])

    ctrl_cfg = copy.deepcopy(protocol_cfg)
    ctrl_cfg["flip"] = False

    cnn_orig_val, cnn_orig_test = [], []
    cnn_perm_val, cnn_perm_test = [], []

    for seed in seeds:
        m_o, _, v_o, _, tl_o = train_cnn_once(
            data, mean, std, ctrl_cfg, seed=seed, device=device, verbose=False
        )
        t_o = evaluate_accuracy(m_o, tl_o, device=device)
        cnn_orig_val.append(float(v_o))
        cnn_orig_test.append(float(t_o))

        m_p, _, v_p, _, tl_p = train_cnn_once(
            perm_data, perm_mean, perm_std, ctrl_cfg, seed=seed, device=device, verbose=False
        )
        t_p = evaluate_accuracy(m_p, tl_p, device=device)
        cnn_perm_val.append(float(v_p))
        cnn_perm_test.append(float(t_p))
        print(
            f"Seed {seed} | CNN Orig (no flip): val={100*v_o:.2f}%, test={100*t_o:.2f}% | "
            f"CNN Permuted (no flip): val={100*v_p:.2f}%, test={100*t_p:.2f}%"
        )

    com, cos_ = mean_std(cnn_orig_test)
    cpm, cps = mean_std(cnn_perm_test)
    covm, covs = mean_std(cnn_orig_val)
    cpvm, cpvs = mean_std(cnn_perm_val)

    mlp_orig = q2_4["permutation_experiment"]["original_noflip"]
    mlp_perm = q2_4["permutation_experiment"]["permuted_noflip"]
    cnn_orig = {"val_accs": cnn_orig_val, "test_accs": cnn_orig_test,
                "val_mean": covm, "val_std": covs, "test_mean": com, "test_std": cos_}
    cnn_perm = {"val_accs": cnn_perm_val, "test_accs": cnn_perm_test,
                "val_mean": cpvm, "val_std": cpvs, "test_mean": cpm, "test_std": cps}

    print("\nPixel-Permutation Comparison (Test Accuracy, 3 seeds, flip=False):")
    print(f"  MLP Original : {100*mlp_orig['test_mean']:.2f} ± {100*mlp_orig['test_std']:.2f}%  ->  "
          f"Permuted: {100*mlp_perm['test_mean']:.2f} ± {100*mlp_perm['test_std']:.2f}%  "
          f"(Δ = {100*(mlp_perm['test_mean'] - mlp_orig['test_mean']):+.2f} pp)")
    print(f"  CNN Original : {100*com:.2f} ± {100*cos_:.2f}%  ->  "
          f"Permuted: {100*cpm:.2f} ± {100*cps:.2f}%  "
          f"(Δ = {100*(cpm - com):+.2f} pp)")

    perm_fig = os.path.join(FIGURES_DIR, "q2_5_permutation_comparison.png")
    plot_permutation_comparison(mlp_orig, mlp_perm, cnn_orig, cnn_perm, perm_fig)
    print(f"\nSaved figures:\n  {comp_fig}\n  {shift_fig}\n  {perm_fig}")

    out = {
        "seeds": list(seeds),
        "cnn_arch": {
            "channels": list(CNN_CHANNELS),
            "blocks_per_stage": CNN_BLOCKS_PER_STAGE,
            "dropout": CNN_DROPOUT,
        },
        "protocol_config": protocol_cfg,
        "num_params": int(cnn_params),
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
            for s, h, tr, va, te in zip(seeds, cnn_histories, cnn_train_accs, cnn_val_accs, cnn_test_accs)
        ],
        "train_acc_mean": cnn_tr_m, "train_acc_std": cnn_tr_s,
        "val_acc_mean": cnn_val_m, "val_acc_std": cnn_val_s,
        "test_acc_mean": cnn_test_m, "test_acc_std": cnn_test_s,
        "cnn_shifts_zero": {str(k): v for k, v in cnn_zero_stats.items()},
        "cnn_shifts_circular": {str(k): v for k, v in cnn_circ_stats.items()},
        "permutation_experiment": {
            "original_noflip": cnn_orig,
            "permuted_noflip": cnn_perm,
        },
    }
    save_json(out, "q2_5_cnn.json")
    return out


if __name__ == "__main__":
    run_q2_5()
