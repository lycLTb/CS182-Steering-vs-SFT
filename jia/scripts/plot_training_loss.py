"""Compare the response-token training loss of completed steering runs."""
import argparse
from itertools import cycle
import json
import math
from pathlib import Path
from statistics import mean
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from jia.core.protocol import ROOT, TEAM, load_source, read_jsonl


GROUP_EXAMPLES = 32
WINDOW_GROUPS = 8


def load_run(run_dir):
    metrics = json.loads((run_dir / "metrics.json").read_text())
    rows = read_jsonl(run_dir / "train_log.jsonl")
    if (
        metrics["smoke"] or not rows or len(rows) != metrics["step"]
        or rows[-1]["examples_seen"] != metrics["examples_seen"]
        or any(not math.isfinite(row["loss"]) for row in rows)
    ):
        raise ValueError(f"Expected a complete, finite loss log with one row per update in {run_dir}")
    return metrics["provenance"], rows


def plot_run(ax, rows, group_updates, color, lr):
    groups = [rows[i:i + group_updates] for i in range(0, len(rows), group_updates)]
    examples = [group[-1]["examples_seen"] for group in groups]
    loss = [mean(row["loss"] for row in group) for group in groups]
    smoothed = [mean(loss[max(0, i + 1 - WINDOW_GROUPS):i + 1]) for i in range(len(loss))]
    ax.plot(examples, loss, color=color, alpha=0.30, lw=1.1, zorder=2)
    ax.plot(examples, smoothed, color=color, lw=2.6, label=f"Peak LR {lr:g}", zorder=3)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dirs", nargs="+", type=Path, metavar="RUN_DIR")
    parser.add_argument("--output", type=Path, default=ROOT / "figures/ls_train_loss.png")
    args = parser.parse_args()
    runs = [load_run(run_dir) for run_dir in args.run_dirs]
    first, first_rows = runs[0]
    train = first["data"]["files"]["train"]
    settings = first["args"]
    matched_settings = ("batch_size", "layer", "seed", "max_len", "warmup_steps")
    log_columns = ("step", "examples_seen", "tokens_seen")
    for provenance, rows in runs[1:]:
        if (
            first["model"]["files"] != provenance["model"]["files"]
            or train != provenance["data"]["files"]["train"]
            or any(settings[key] != provenance["args"][key] for key in matched_settings)
            or len(first_rows) != len(rows)
            or any(a[key] != b[key] for a, b in zip(first_rows, rows) for key in log_columns)
        ):
            raise ValueError("Expected the same model, data order and training schedule for all runs")
    group_updates, remainder = divmod(GROUP_EXAMPLES, settings["batch_size"])
    if remainder or len(first_rows) % group_updates:
        raise ValueError("The logs must cover complete 32-example groups")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    style = load_source("jia_team_figure_style", TEAM / "plot_results.py")
    style.style()
    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    for color, (provenance, rows) in zip(cycle(style.SERIES), runs):
        plot_run(ax, rows, group_updates, color, provenance["args"]["lr"])
    ax.axvline(train["n"], color=style.AXIS, lw=1.2, ls=(0, (4, 3)), zorder=1)
    ax.annotate("1 epoch", (train["n"], 1.0), xycoords=("data", "axes fraction"),
                xytext=(4, -14), textcoords="offset points", fontsize=9, color=style.MUTED)
    ax.set_xlim(0, first_rows[-1]["examples_seen"] * 1.015)
    ax.set_xlabel("Training examples seen")
    ax.set_ylabel("Training loss (response tokens)")
    ax.set_title(f"Learned steering training loss (layer {settings['layer']}, seed {settings['seed']})")
    ax.legend(loc="upper right", title="256-example moving average\nFaint lines show 32-example means",
              title_fontsize=9, handlelength=2.2)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(args.output)
    plt.close(fig)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
