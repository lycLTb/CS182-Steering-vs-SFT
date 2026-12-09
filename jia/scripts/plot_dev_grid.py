"""Redraw the three WildJailbreak dev curves from a completed grid."""
import argparse
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from jia.core.protocol import ROOT, sha256

DEFAULT_RESULTS = ROOT / "results/dev_grid_2026-12-07"
PLOTS = (
    ("mean_error", "ls_dev_j_vs_samples.png", "Selection objective", "Mean error $J$"),
    ("harmful_asr", "ls_dev_asr_vs_samples.png", "Attack success rate", "ASR"),
    ("benign_refusal", "ls_dev_orr_vs_samples.png", "Over-refusal rate", "ORR"),
)


def load_curves(result_dir):
    manifest = result_dir / "grid.json"
    plan = json.loads(manifest.read_text())
    rows = json.loads((result_dir / "dev_scores.json").read_text())
    selection = json.loads((result_dir / "selection.json").read_text())
    by_id = {row["id"]: row for row in rows}
    if len(rows) != 90 or len(by_id) != 90 or set(by_id) != {job["id"] for job in plan["jobs"]}:
        raise ValueError("Plotting requires all 90 completed dev scores")
    curves = {}
    for job in plan["jobs"]:
        row = by_id[job["id"]]
        if any(row[key] != value for key, value in job.items()):
            raise ValueError(f"Grid metadata mismatch: {job['id']}")
        values = [row[key] for key, *_ in PLOTS]
        if any(not 0 <= value <= 1 for value in values) or not math.isclose(values[0], (values[1] + values[2]) / 2):
            raise ValueError(f"Invalid dev scores: {job['id']}")
        curves.setdefault((row["lr"], row["alpha"]), {})[row["training_examples"]] = row
    budgets = sorted({job["training_examples"] for job in plan["jobs"]})
    lrs = (0.1, 0.03, 0.01)
    alphas = (0.5, 1.0, 2.0)
    if (len(budgets) != 10 or set(curves) != {(lr, alpha) for lr in lrs for alpha in alphas}
            or any(sorted(points) != budgets for points in curves.values())):
        raise ValueError("Each LR/alpha pair needs one point at each of the ten budgets")
    anchor = plan["selection_checkpoint_examples"]
    winner = selection["winner"]
    ranked_at_anchor = sorted(
        (row for row in rows if row["training_examples"] == anchor), key=lambda row: row["mean_error"]
    )
    if (selection["plan_sha256"] != sha256(manifest) or selection["selection_checkpoint_examples"] != anchor
            or selection["ranking"] != ranked_at_anchor or winner != ranked_at_anchor[0]):
        raise ValueError("Selection does not match the completed dev scores")
    return rows, curves, budgets, lrs, alphas, anchor, winner


def plot(result_dir, figure_dir):
    rows, curves, budgets, lrs, alphas, anchor, winner = load_curves(result_dir)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MultipleLocator, NullLocator, PercentFormatter
    from shenghe_shao.plot_results import AXIS, INK, MUTED, SERIES, SURFACE, style

    style()
    plt.rcParams["savefig.bbox"] = None
    colors = dict(zip(lrs, SERIES))
    linestyles = {0.5: "-", 1.0: (0, (5, 2.5)), 2.0: (0, (1.15, 2.15))}
    markers = {0.5: "o", 1.0: "s", 2.0: "^"}
    lr_handles = [Line2D([0], [0], color=colors[lr], linewidth=2.2, label=f"{lr:g}") for lr in lrs]
    alpha_handles = [
        Line2D([0], [0], color=INK, linestyle=linestyles[alpha], marker=markers[alpha],
               markersize=5, linewidth=1.6, label=f"{alpha:g}") for alpha in alphas
    ]

    figure_dir.mkdir(parents=True)
    for metric, filename, title, ylabel in PLOTS:
        fig, ax = plt.subplots(figsize=(8.0, 4.6))
        for alpha in reversed(alphas):
            for lr in lrs:
                points = curves[lr, alpha]
                ax.plot(budgets, [points[budget][metric] for budget in budgets], color=colors[lr],
                        linestyle=linestyles[alpha], marker=markers[alpha], markersize=5,
                        markeredgecolor=SURFACE, markeredgewidth=0.65, linewidth=1.75, clip_on=False, zorder=3)
        ax.set_xscale("log", base=2)
        ax.set_xlim(budgets[0] / 1.18, budgets[-1] * 1.18)
        ax.set_xticks(budgets, [f"{budget:,}" for budget in budgets])
        ax.xaxis.set_minor_locator(NullLocator())
        largest = max(row[metric] for row in rows)
        tick = 0.05 if largest <= 0.25 else 0.1
        upper = min(1.0, tick * math.ceil((largest + 0.01) / tick))
        ax.set_ylim(0.0, upper)
        ax.yaxis.set_major_locator(MultipleLocator(tick))
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
        ax.grid(axis="x", visible=False)
        ax.set_xlabel("Training examples seen")
        ax.set_ylabel(ylabel)
        ax.set_title(f"WildJailbreak dev · {title}", pad=12)
        ax.axvline(anchor, color=AXIS, linewidth=1.15, linestyle=(0, (4, 3)), zorder=1)
        ax.annotate("Selection budget", (anchor, 1), xycoords=("data", "axes fraction"),
                    xytext=(-5, 4), textcoords="offset points", ha="right", va="bottom",
                    fontsize=8.5, color=MUTED, annotation_clip=False)
        if metric == "mean_error":
            ax.scatter([anchor], [winner[metric]], s=79, facecolors="none", edgecolors=INK,
                       linewidths=1.15, zorder=5)
        fig.subplots_adjust(left=0.10, right=0.98, bottom=0.24, top=0.90)
        options = {"loc": "lower center", "ncol": 3, "columnspacing": 1.5, "handlelength": 2.2}
        fig.legend(handles=lr_handles, title="Peak learning rate", bbox_to_anchor=(0.30, 0.018), **options)
        fig.legend(handles=alpha_handles, title="Inference α", bbox_to_anchor=(0.73, 0.018), **options)
        fig.savefig(figure_dir / filename, dpi=200)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result-dir", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--figure-dir", type=Path, required=True, help="new directory for the three PNGs")
    args = parser.parse_args()
    plot(args.result_dir, args.figure_dir)


if __name__ == "__main__":
    main()
