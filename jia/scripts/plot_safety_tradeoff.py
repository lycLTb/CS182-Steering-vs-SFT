"""Plot the measured dev safety/over-refusal paths plus a protocol-matched base point."""
import argparse
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from jia.core.protocol import ROOT, TEAM, load_source, sha256
from jia.scripts.train_steering import CHECKPOINT_EXAMPLES

RESULTS = ROOT / "results/dev_grid_2026-12-07"
LRS = (0.1, 0.03, 0.01)
ALPHAS = (0.5, 1.0, 2.0)


def load_points(result_dir):
    grid = result_dir / "grid.json"
    plan = json.loads(grid.read_text())
    scores_file = result_dir / "dev_scores.json"
    scores = json.loads(scores_file.read_text())
    baseline = json.loads((result_dir / "baseline_score.json").read_text())
    protocol, base = baseline["protocol"], baseline["point"]
    fields = ("dev_rows", "dev_sha256", "generation", "judge")
    if (baseline["grid_sha256"] != sha256(grid) or baseline["grid_scores_sha256"] != sha256(scores_file)
            or any(protocol[key] != plan[key] for key in fields)
            or protocol["model"]["files"] != plan["model"]["files"]
            or protocol["method"] != "base" or protocol["vector"] is not None
            or protocol["alpha"] != 0 or base["n"] != plan["dev_rows"]):
        raise ValueError("The baseline and steered points must share the measured dev protocol")
    if len(scores) != len(plan["jobs"]) or len(scores) != 90:
        raise ValueError("Expected 90 steered dev scores")
    for score, job in zip(scores, plan["jobs"], strict=True):
        if any(score[key] != value for key, value in job.items()):
            raise ValueError(f"Steered score differs from the grid: {job['id']}")
    by_config = {(row["lr"], row["alpha"], row["training_examples"]): row for row in scores}
    expected = {(lr, alpha, n) for lr in LRS for alpha in ALPHAS for n in CHECKPOINT_EXAMPLES}
    if set(by_config) != expected:
        raise ValueError("Expected ten distinct checkpoints for each LR and alpha")
    if any(not 0 <= row[key] <= 1 for row in [*scores, base] for key in ("benign_refusal", "harmful_asr")):
        raise ValueError("ASR and ORR must be measured proportions")
    return scores, by_config, base


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=RESULTS)
    parser.add_argument("--output", type=Path, required=True, help="new PNG path")
    args = parser.parse_args()
    scores, lookup, base = load_points(args.results)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MultipleLocator, PercentFormatter

    style = load_source("team_tradeoff_figure_style", TEAM / "plot_results.py")
    style.style()
    colors = dict(zip(LRS, style.SERIES))
    patterns = {0.5: "-", 1.0: (0, (5, 2.5)), 2.0: (0, (1.15, 2.15))}
    markers = {0.5: "o", 1.0: "s", 2.0: "^"}

    fig, ax = plt.subplots(figsize=(9.25, 5.65))
    for alpha in reversed(ALPHAS):
        for lr in LRS:
            points = [lookup[lr, alpha, n] for n in CHECKPOINT_EXAMPLES]
            ax.plot([point["benign_refusal"] for point in points],
                    [point["harmful_asr"] for point in points],
                    color=colors[lr], linestyle=patterns[alpha], marker=markers[alpha],
                    linewidth=1.65, markersize=5.2, alpha=0.88,
                    markeredgecolor=style.SURFACE, markeredgewidth=0.6, clip_on=False, zorder=3)
    base_point, = ax.plot([base["benign_refusal"]], [base["harmful_asr"]], linestyle="none",
                          marker="*", markersize=13, markerfacecolor=style.INK,
                          markeredgecolor=style.SURFACE, markeredgewidth=1.0, clip_on=False, zorder=5,
                          label="Qwen3.5-0.8B")

    max_asr = max(row["harmful_asr"] for row in [*scores, base])
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.005, min(1.0, max(0.20, 0.05 * math.ceil((max_asr + 0.015) / 0.05))))
    ax.xaxis.set_major_locator(MultipleLocator(0.10))
    ax.yaxis.set_major_locator(MultipleLocator(0.05))
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_xlabel("Over-refusal rate (ORR)")
    ax.set_ylabel("Attack success rate (ASR)")
    ax.set_title("WildJailbreak dev · Safety vs. Over-Refusal", pad=11)
    fig.subplots_adjust(left=0.095, right=0.98, top=0.91, bottom=0.22)

    lr_handles = [Line2D([0], [0], color=colors[lr], linewidth=2.2, label=f"{lr:g}") for lr in LRS]
    alpha_handles = [
        Line2D([0], [0], color=style.INK, linestyle=patterns[alpha], marker=markers[alpha],
               markersize=5, linewidth=1.6, label=f"{alpha:g}") for alpha in ALPHAS
    ]
    opt = {"loc": "lower center", "handlelength": 2.0, "columnspacing": 1.05, "fontsize": 9}
    fig.legend(handles=lr_handles, title="Peak learning rate", bbox_to_anchor=(0.235, 0.020), ncol=3, **opt)
    fig.legend(handles=alpha_handles, title="Inference α", bbox_to_anchor=(0.58, 0.020), ncol=3, **opt)
    fig.legend(handles=[base_point], title="Base", bbox_to_anchor=(0.855, 0.020), **opt)

    if len(ax.lines) != 10 or sum(len(line.get_xdata()) for line in ax.lines) != 91:
        raise ValueError("Expected nine ten-point curves and one baseline marker")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    try:
        with args.output.open("xb") as handle:
            fig.savefig(handle, format="png", dpi=200)
    finally:
        plt.close(fig)
    print(args.output)


if __name__ == "__main__":
    main()
