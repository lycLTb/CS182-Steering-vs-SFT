"""Draw the three checkpoint validation-loss curves using the training-loss style."""
import argparse
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from jia.core.protocol import ROOT, TEAM, load_source
from jia.scripts.train_steering import CHECKPOINT_EXAMPLES

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator

RESULTS = ROOT / "results/validation_loss_2026-12-09/validation_loss.json"
LRS = (0.1, 0.03, 0.01)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=RESULTS)
    parser.add_argument("--output", type=Path, required=True, help="new PNG path")
    args = parser.parse_args()
    results = json.loads(args.results.read_text())
    plan, rows = results["protocol"], results["points"]
    budgets = CHECKPOINT_EXAMPLES
    by_checkpoint = {(row["lr"], row["training_examples"]): row for row in rows}
    if (len(rows) != 30 or set(by_checkpoint) != {(lr, n) for lr in LRS for n in budgets}
            or [row["id"] for row in rows] != [job["id"] for job in plan["jobs"]]):
        raise ValueError("Expected one validation result for each checkpoint in the complete grid")
    token_counts = {row["response_tokens"] for row in rows}
    if (len(token_counts) != 1 or min(token_counts) <= 0
            or any(row["n_examples"] != plan["dev_rows"] or row["response_tokens"] <= 0
                   or not math.isfinite(row["validation_loss"])
                   or not math.isclose(row["validation_loss"], row["neg_log_likelihood"] / row["response_tokens"])
                   for row in rows)):
        raise ValueError("Validation loss, example count or response-token denominator differs")

    style = load_source("validation_loss_figure_style", TEAM / "plot_results.py")
    style.style()
    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    for color, lr in zip(style.SERIES, LRS):
        scores = [by_checkpoint[lr, budget]["validation_loss"] for budget in budgets]
        ax.plot(budgets, scores, color=color, lw=2.6, marker="o", markersize=4.8,
                markeredgecolor=style.SURFACE, markeredgewidth=0.65, label=f"Peak LR {lr:g}", zorder=3)
    epoch = plan["train_rows_per_epoch"]
    ax.axvline(epoch, color=style.AXIS, lw=1.2, ls=(0, (4, 3)), zorder=1)
    ax.annotate("1 epoch", (epoch, 1.0), xycoords=("data", "axes fraction"),
                xytext=(-5, 3), textcoords="offset points", ha="right", va="bottom",
                fontsize=9, color=style.MUTED, annotation_clip=False)
    ax.set_xscale("log", base=2)
    ax.set_xlim(budgets[0] / 1.20, budgets[-1] * 1.20)
    ax.set_xticks(budgets, [f"{n:,}" for n in budgets])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlabel("Training examples seen")
    ax.set_ylabel("Validation loss (response tokens)")
    ax.set_title(f"Learned steering validation loss (layer {plan['layer']}, seed {plan['seed']})", pad=10)
    ax.legend(loc="best", handlelength=2.2)
    target = args.output
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    try:
        with target.open("xb") as image:
            fig.savefig(image, format="png")
    finally:
        plt.close(fig)
    print(target)


if __name__ == "__main__":
    main()
