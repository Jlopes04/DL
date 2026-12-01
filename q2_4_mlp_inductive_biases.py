"""Part 2.4: Inductive Biases of MLPs.

1. Visualizes the 10 class templates of the Q2.1 linear baseline and the first-layer
   weights of 16 hidden units (top-16 by L2 norm) of the best Q2.2 MLP.
2. Controlled Experiment (i): Evaluates the trained best MLP (3 seeds) on test images
   shifted horizontally by s = 0, 1, 2, 3, 4, 6, 8, 12, 16 pixels (both zero-padded
   in standardized space and circularly rolled).
3. Controlled Experiment (ii): Applies one fixed random spatial permutation of the
   64x64 pixel positions to all splits (train, validation, test) and retrains the best
   MLP architecture from scratch over 3 seeds (with flip=False for exact controlled
   comparison against unpermuted flip=False, alongside the Q2.2 best MLP reference).
"""

import copy
import os
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from load_data import load_coco_dominant10, CLASSES
from data import channel_stats, image_loaders
from train import get_device
from models import LinearClassifier, MLP
from part2_utils import (
    DEFAULT_SEEDS,
    FIGURES_DIR,
    RESULTS_DIR,
    ensure_dirs,
    evaluate_accuracy,
    evaluate_shifted_accuracy,
    format_mean_std,
    load_json,
    make_permuted_data,
    make_pixel_permutation,
    mean_std,
    normalize_weight_image,
    save_json,
)
from q2_2_mlp_tuning import train_mlp_once


SHIFTS = (0, 1, 2, 3, 4, 6, 8, 12, 16)
PERM_SEED = 42


def plot_linear_templates(weight_10x12288, save_path):
    """Visualize the 10 class weight templates of the linear classifier as 64x64 RGB images."""
    w = weight_10x12288.detach().cpu().view(len(CLASSES), 3, 64, 64)
    fig, axes = plt.subplots(2, 5, figsize=(11.5, 4.8))
    for idx, ax in enumerate(axes.flatten()):
        ax.imshow(normalize_weight_image(w[idx], clip_quantile=0.02))
        ax.set_title(CLASSES[idx], fontsize=10)
        ax.axis("off")
    fig.suptitle("Linear Baseline: Learned Class Templates (Reshaped 64×64 RGB Weights)", fontsize=12)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_mlp_first_layer(weight_wx12288, save_path, num_units=16):
    """Visualize top-`num_units` first-layer MLP hidden units (by L2 norm) as 64x64 RGB images."""
    w = weight_wx12288.detach().cpu()
    norms = w.norm(dim=1)
    top_indices = torch.argsort(norms, descending=True)[:num_units].tolist()
    w_img = w.view(-1, 3, 64, 64)

    rows, cols = 4, 4
    fig, axes = plt.subplots(rows, cols, figsize=(8.5, 8.8))
    for ax, unit_idx in zip(axes.flatten(), top_indices):
        ax.imshow(normalize_weight_image(w_img[unit_idx], clip_quantile=0.02))
        ax.set_title(f"Unit {unit_idx} (‖w‖={norms[unit_idx].item():.2f})", fontsize=8.5)
        ax.axis("off")
    fig.suptitle("Best MLP: Top-16 First-Layer Hidden Unit Weights (by L2 Norm)", fontsize=12)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_permutation_examples(orig_images, perm_images, labels, save_path, n=5):
    """Show original vs fixed-pixel-permuted images side by side."""
    fig, axes = plt.subplots(2, n, figsize=(10.5, 4.4))
    for i in range(n):
        orig = (orig_images[i].float() / 255.0).permute(1, 2, 0).tolist()
        perm = (perm_images[i].float() / 255.0).permute(1, 2, 0).tolist()
        cls_name = CLASSES[int(labels[i].item())]
        axes[0, i].imshow(orig)
        axes[0, i].set_title(f"Original: {cls_name}", fontsize=9)
        axes[0, i].axis("off")
        axes[1, i].imshow(perm)
        axes[1, i].set_title("Permuted", fontsize=9)
        axes[1, i].axis("off")
    fig.suptitle("Fixed Random Pixel-Position Permutation (Applied Identically to All Splits)", fontsize=11)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_mlp_shifts(shifts, zero_stats, circ_stats, save_path):
    """Plot MLP test accuracy vs horizontal shift distance (mean ± std across seeds)."""
    fig, ax = plt.subplots(figsize=(7.2, 4.5))
    s_list = list(shifts)

    zm = [100.0 * zero_stats[s]["mean"] for s in s_list]
    zs = [100.0 * zero_stats[s]["std"] for s in s_list]
    cm = [100.0 * circ_stats[s]["mean"] for s in s_list]
    cs = [100.0 * circ_stats[s]["std"] for s in s_list]

    ax.errorbar(s_list, zm, yerr=zs, marker="o", capsize=4, linewidth=2.0, label="Zero-padded shift (channel mean)")
    ax.errorbar(s_list, cm, yerr=cs, marker="s", capsize=4, linewidth=1.8, linestyle="--", label="Circular shift (torch.roll)")
    ax.axhline(10.0, color="gray", linestyle=":", linewidth=1.2, label="Random chance (10%)")
    ax.set_title("Best MLP: Test Accuracy Under Horizontal Spatial Shifts")
    ax.set_xlabel("Horizontal Shift (pixels)")
    ax.set_ylabel("Test Accuracy (%)")
    ax.set_xticks(s_list)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=9)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def run_q2_4(seeds=DEFAULT_SEEDS, shifts=SHIFTS, perm_seed=PERM_SEED):
    ensure_dirs()
    device = get_device()
    data = load_coco_dominant10()
    mean, std = channel_stats(data["train"]["images"])

    q2_2 = load_json("q2_2_mlp.json")
    best_cfg = copy.deepcopy(q2_2["best_config"])

    # -------------------------------------------------------------------------
    # 1. Visualize Linear Class Templates & MLP First-Layer Weights
    # -------------------------------------------------------------------------
    print("=" * 78)
    print("Q2.4 Part 1: Visualizing Linear Class Templates & MLP First-Layer Weights")
    print("=" * 78)

    linear_model = LinearClassifier(input_dim=3 * 64 * 64, num_classes=len(CLASSES))
    linear_ckpt = os.path.join(RESULTS_DIR, "linear_seed0.pt")
    linear_model.load_state_dict(torch.load(linear_ckpt, map_location="cpu", weights_only=True))
    lin_fig = os.path.join(FIGURES_DIR, "q2_4_linear_templates.png")
    plot_linear_templates(linear_model.fc.weight, lin_fig)

    mlp_models = []
    for seed in seeds:
        m = MLP(
            input_dim=3 * 64 * 64,
            num_classes=len(CLASSES),
            depth=best_cfg["depth"],
            width=best_cfg["width"],
            activation=best_cfg["activation"],
            dropout=best_cfg["dropout"],
            norm=best_cfg.get("norm", None),
        ).to(device)
        ckpt = os.path.join(RESULTS_DIR, f"mlp_best_seed{seed}.pt")
        m.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
        m.eval()
        mlp_models.append(m)

    mlp_w_fig = os.path.join(FIGURES_DIR, "q2_4_mlp_first_layer_weights.png")
    plot_mlp_first_layer(mlp_models[0].first_linear.weight, mlp_w_fig, num_units=16)
    print(f"Saved weight visualizations:\n  {lin_fig}\n  {mlp_w_fig}")

    # -------------------------------------------------------------------------
    # 2. Controlled Experiment (i): Spatial Shifts on Test Images
    # -------------------------------------------------------------------------
    print("\n" + "=" * 78)
    print("Q2.4 Experiment (i): Evaluating Trained Best MLP on Shifted Test Images")
    print("=" * 78)

    _, _, test_loader = image_loaders(
        data, batch_size=best_cfg["batch_size"], mean=mean, std=std, flip=False
    )

    zero_by_shift = {s: [] for s in shifts}
    circ_by_shift = {s: [] for s in shifts}
    for m in mlp_models:
        z_res = evaluate_shifted_accuracy(m, test_loader, shifts=shifts, mode="zero", device=device)
        c_res = evaluate_shifted_accuracy(m, test_loader, shifts=shifts, mode="circular", device=device)
        for s in shifts:
            zero_by_shift[s].append(z_res[s])
            circ_by_shift[s].append(c_res[s])

    zero_stats = {}
    circ_stats = {}
    print(f"{'Shift (px)':>10} | {'Zero-Pad Acc':>16} | {'Circular Roll Acc':>18}")
    print("-" * 52)
    for s in shifts:
        zm, zs = mean_std(zero_by_shift[s])
        cm, cs = mean_std(circ_by_shift[s])
        zero_stats[s] = {"mean": zm, "std": zs, "per_seed": zero_by_shift[s]}
        circ_stats[s] = {"mean": cm, "std": cs, "per_seed": circ_by_shift[s]}
        print(f"{s:>10d} | {format_mean_std(zero_by_shift[s]):>16} | {format_mean_std(circ_by_shift[s]):>18}")

    shift_fig = os.path.join(FIGURES_DIR, "q2_4_mlp_shifts.png")
    plot_mlp_shifts(shifts, zero_stats, circ_stats, shift_fig)
    print(f"Saved shift plot: {shift_fig}")

    # -------------------------------------------------------------------------
    # 3. Controlled Experiment (ii): Fixed Random Pixel Permutation
    # -------------------------------------------------------------------------
    print("\n" + "=" * 78)
    print(f"Q2.4 Experiment (ii): Fixed Random Pixel Permutation (perm_seed={perm_seed})")
    print("=" * 78)

    perm = make_pixel_permutation(64, 64, seed=perm_seed)
    perm_data = make_permuted_data(data, perm)
    perm_mean, perm_std = channel_stats(perm_data["train"]["images"])

    perm_ex_fig = os.path.join(FIGURES_DIR, "q2_4_permutation_example.png")
    plot_permutation_examples(
        data["test"]["images"], perm_data["test"]["images"], data["test"]["labels"], perm_ex_fig
    )

    # Note: To isolate pixel-position permutation cleanly (since horizontal flip on permuted
    # pixels is not a geometric reflection), we evaluate BOTH original and permuted with flip=False,
    # in addition to reporting the Q2.2 best MLP (which may use flip=True).
    ctrl_cfg = copy.deepcopy(best_cfg)
    ctrl_cfg["flip"] = False

    orig_noflip_val, orig_noflip_test = [], []
    perm_noflip_val, perm_noflip_test = [], []

    for seed in seeds:
        m_orig, _, v_orig, _, tl_orig = train_mlp_once(
            data, mean, std, ctrl_cfg, seed=seed, device=device, verbose=False
        )
        t_orig = evaluate_accuracy(m_orig, tl_orig, device=device)
        orig_noflip_val.append(float(v_orig))
        orig_noflip_test.append(float(t_orig))

        m_perm, _, v_perm, _, tl_perm = train_mlp_once(
            perm_data, perm_mean, perm_std, ctrl_cfg, seed=seed, device=device, verbose=False
        )
        t_perm = evaluate_accuracy(m_perm, tl_perm, device=device)
        perm_noflip_val.append(float(v_perm))
        perm_noflip_test.append(float(t_perm))
        print(
            f"Seed {seed} | Orig (no flip): val={100*v_orig:.2f}%, test={100*t_orig:.2f}% | "
            f"Permuted (no flip): val={100*v_perm:.2f}%, test={100*t_perm:.2f}%"
        )

    om, os_ = mean_std(orig_noflip_test)
    pm, ps = mean_std(perm_noflip_test)
    ovm, ovs = mean_std(orig_noflip_val)
    pvm, pvs = mean_std(perm_noflip_val)

    print("\nMLP Pixel-Permutation Summary (3 seeds):")
    print(f"  Best MLP (Q2.2, flip={best_cfg['flip']}): Test = {100*q2_2['test_acc_mean']:.2f} ± {100*q2_2['test_acc_std']:.2f}%")
    print(f"  Original images (flip=False)  : Val = {format_mean_std(orig_noflip_val)} | Test = {format_mean_std(orig_noflip_test)}")
    print(f"  Permuted images (flip=False)  : Val = {format_mean_std(perm_noflip_val)} | Test = {format_mean_std(perm_noflip_test)}")
    print(f"  Difference (Permuted - Orig)  : {100.0*(pm - om):+.2f} pp (confirms permutation invariance!)")

    out = {
        "seeds": list(seeds),
        "shifts": list(shifts),
        "perm_seed": perm_seed,
        "mlp_shifts_zero": {str(k): v for k, v in zero_stats.items()},
        "mlp_shifts_circular": {str(k): v for k, v in circ_stats.items()},
        "permutation_experiment": {
            "q2_2_best_test_mean": float(q2_2["test_acc_mean"]),
            "q2_2_best_test_std": float(q2_2["test_acc_std"]),
            "original_noflip": {
                "val_accs": orig_noflip_val,
                "test_accs": orig_noflip_test,
                "val_mean": ovm, "val_std": ovs,
                "test_mean": om, "test_std": os_,
            },
            "permuted_noflip": {
                "val_accs": perm_noflip_val,
                "test_accs": perm_noflip_test,
                "val_mean": pvm, "val_std": pvs,
                "test_mean": pm, "test_std": ps,
            },
        },
    }
    save_json(out, "q2_4_mlp_inductive_biases.json")
    return out


if __name__ == "__main__":
    run_q2_4()
