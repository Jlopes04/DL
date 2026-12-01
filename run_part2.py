"""Master runner for Part 2: Image Classification with MLPs and CNNs (Q2.1 – Q2.5).

Usage:
    python run_part2.py                  # run all of Q2.1 through Q2.5 in order
    python run_part2.py 2.1 2.2          # run only selected sub-questions
"""

import sys
import time

from q2_1_linear_baseline import run_q2_1
from q2_2_mlp_tuning import run_q2_2
from q2_3_empirical_study import run_q2_3
from q2_4_mlp_inductive_biases import run_q2_4
from q2_5_cnn_comparison import run_q2_5


STEPS = {
    "2.1": ("Q2.1 Data & Linear Baseline", run_q2_1),
    "2.2": ("Q2.2 MLP Tuning & Evaluation", run_q2_2),
    "2.3": ("Q2.3 Empirical Study & Error Analysis", run_q2_3),
    "2.4": ("Q2.4 Inductive Biases of MLPs", run_q2_4),
    "2.5": ("Q2.5 From MLPs to CNNs", run_q2_5),
}


def main():
    selected = sys.argv[1:] if len(sys.argv) > 1 else list(STEPS.keys())
    for key in selected:
        if key not in STEPS:
            raise ValueError(f"Unknown step '{key}'. Valid options: {list(STEPS.keys())}")

    t_all = time.time()
    for key in selected:
        title, fn = STEPS[key]
        print(f"\n{'#' * 84}\n# Running {title}\n{'#' * 84}")
        t0 = time.time()
        fn()
        print(f"\n[Completed {title} in {time.time() - t0:.1f}s]")
    print(f"\nAll selected Part 2 steps completed in {time.time() - t_all:.1f}s.")


if __name__ == "__main__":
    main()
