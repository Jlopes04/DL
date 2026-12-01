# Part 2: Image Classification with MLPs and CNNs — Code Guide

All skeleton files (`load_data.py`, `data.py`, `train.py`, `metrics.py`, `README.md`, `requirements.txt`) are left **unmodified**. All Part 2 code uses **plain PyTorch only** (no `numpy`, no `scikit-learn`, no pretrained weights, no high-level training frameworks).

## Files Added for Part 2

| File | Purpose |
|---|---|
| `models.py` | `LinearClassifier`, configurable `MLP` (depth, width, activation, dropout, optional BatchNorm/LayerNorm), and `SmallCNN` (3×3 convs starting with 16 channels & padding 1 as in Q1.1(c), BatchNorm, ReLU, MaxPool, Global Average Pooling as in Q1.1(b)). |
| `part2_utils.py` | Pure-PyTorch helpers for evaluation, `mean ± std` statistics, spatial image shifting (`zero` & `circular`), fixed spatial pixel-position permutation, weight-image normalization, and JSON logging. |
| `q2_1_linear_baseline.py` | **Q2.1**: Dataset split/class statistics, training-only channel normalization stats, mini-batch SGD linear classifier across 3 seeds (`0, 1, 2`), learning curves, and test accuracy. |
| `q2_2_mlp_tuning.py` | **Q2.2**: Two-stage validation hyperparameter search (10 candidates on seed 0 + 3-seed verification of top-2), final test evaluation of the selected MLP, and learning curves. |
| `q2_3_empirical_study.py` | **Q2.3**: Four one-factor-at-a-time (OFAT) studies under a fixed 30-epoch budget (depth, dropout, optimizer/LR, normalization & horizontal flip) across 3 seeds, plus per-class test accuracies and test confusion matrix. |
| `q2_4_mlp_inductive_biases.py` | **Q2.4**: Linear class templates & MLP first-layer weight visualizations, horizontal shift evaluation (`0..16` px), and fixed random pixel-position permutation retraining (3 seeds). |
| `q2_5_cnn_comparison.py` | **Q2.5**: `SmallCNN` (98,970 params — 33× smaller than the best MLP) trained with the same protocol across 3 seeds, 3-model comparison (Linear vs MLP vs CNN), and repeated shift & pixel-permutation experiments. |
| `run_part2.py` | Master CLI runner to execute all of Q2.1–Q2.5 (or selected sub-questions). |
| `part2_colab.ipynb` | Self-contained Google Colab notebook running all of Q2.1–Q2.5 cell-by-cell with inline plots (only requires the 4 skeleton `.py` files in the working directory). |

## Running Locally

```bash
pip install -r requirements.txt
python load_data.py

# Run everything in order:
python run_part2.py

# Or run individual questions:
python q2_1_linear_baseline.py
python q2_2_mlp_tuning.py
python q2_3_empirical_study.py
python q2_4_mlp_inductive_biases.py
python q2_5_cnn_comparison.py
```

Figures are saved to `figures/` and structured numeric summaries to `results/`.

## Running on Google Colab

1. Upload `part2_colab.ipynb` together with the 4 skeleton files (`load_data.py`, `data.py`, `train.py`, `metrics.py`) to Colab (or place the folder in Google Drive and uncomment the `drive.mount` lines in Cell 1).
2. *(Recommended)* Select **Runtime → Change runtime type → T4 GPU** (completes all of Part 2 in ~1–2 minutes; CPU also works).
3. Select **Runtime → Run all**.

## Submission Reminder

Before creating the final Fenix zip archive, remember to **exclude** `data/` and saved model checkpoints (`results/*.pt`), as instructed in the project statement.
