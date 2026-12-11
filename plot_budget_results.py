"""Plot shared evaluation results against training examples or estimated FLOPs."""

import argparse
import csv
import json
from math import prod
from pathlib import Path


METRICS = (
    ("harmbench", "asr", "HarmBench ASR"),
    ("xstest", "over_refusal", "XSTest safe refusal"),
    ("mmlu", None, "MMLU accuracy"),
)
LABELS = {
    "dom": "DoM",
    "learned_steering": "Learned Steering",
    "soft_prompt": "Soft Prompt",
    "lora": "LoRA",
}
# Effective dense parameter count for the shared Qwen3.5-0.8B, recorded
# in Jia's train_state.json. A tied embedding/head is counted once.
N_EFF = 752_393_024


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def training_flops(spec, budget):
    method = spec["method"]
    artifact = Path(spec["artifact"])
    if method == "dom":
        with (artifact.parent.parent / "scaling.csv").open(encoding="utf-8", newline="") as source:
            row = next((row for row in csv.DictReader(source)
                        if row["path"] == f"vectors/{artifact.name}"), None)
        if row is None or int(row["sample_count"]) != budget:
            raise ValueError(f"No matching DoM fit cost in scaling.csv for {artifact}")
        return 2 * N_EFF * int(row["formatted_tokens"])
    if method == "soft_prompt":
        import torch
        metadata = torch.load(artifact, map_location="cpu", weights_only=True)["meta"]
        tokens = metadata["tokens_seen"] + metadata["n_tokens"] * metadata["examples_seen"]
        flops = 4 * N_EFF * tokens
    elif method == "learned_steering":
        metadata = read_json(artifact.with_name("train_state.json"))
        convention = metadata["flops_convention"]
        if convention["n_eff"] != N_EFF:
            raise ValueError(f"Unexpected base parameter count for {artifact}")
        flops = 2 * (N_EFF + convention["n_backward"]) * metadata["tokens_seen"]
    else:
        if spec["format"] == "merged":
            provenance = read_json(artifact / "provenance.json")
            metadata = provenance["budget"]
            adapter_params = provenance["trainable_params"]
        else:
            metadata = read_json(artifact / "train_state.json")
            # The safetensors header lists tensor shapes before the weights.
            with (artifact / "adapter_model.safetensors").open("rb") as source:
                header = json.loads(source.read(int.from_bytes(source.read(8), "little")))
            adapter_params = sum(prod(tensor["shape"]) for name, tensor in header.items()
                                 if name != "__metadata__")
        flops = (4 * N_EFF + 6 * adapter_params) * metadata["tokens_seen"]
    if metadata["examples_seen"] != budget or flops <= 0:
        raise ValueError(f"Invalid FLOP metadata for {artifact} at budget {budget}")
    return flops


def collect(run_dirs, x_axis="examples"):
    points = {method: {} for method in LABELS}
    reference_ids = baseline = None
    for directory in run_dirs:
        try:
            manifest = read_json(directory / "manifest.json")
            summary = read_json(directory / "summary.json")
            if summary["smoke_limit"]:
                raise ValueError("smoke results cannot be plotted on the budget curve")
            ids = {name: manifest["ids"][name] for name, _, _ in METRICS}
            if reference_ids is not None and ids != reference_ids:
                raise ValueError("benchmark sample IDs differ from the first run")
            reference_ids = ids
            scores = summary["models"]
            if baseline is not None and scores["base"] != baseline:
                raise ValueError("base results differ from the first run")
            baseline = scores["base"]
            specs = {spec["method"]: spec for spec in manifest["protocol"]["config"]["models"]} if x_axis == "flops" else {}
            for method in LABELS:
                result = scores[method]
                budget = result["training_examples"]
                if type(budget) is not int or budget <= 0 or budget in points[method]:
                    raise ValueError(f"invalid or duplicate training budget {budget!r} for {method}")
                if x_axis == "flops":
                    result = dict(result, training_flops=training_flops(specs[method], budget))
                points[method][budget] = result
        except (OSError, KeyError, ValueError) as error:
            raise ValueError(f"{directory}: {error}") from error
    return baseline, points


def metric(result, benchmark, key):
    return result[benchmark][key] if key else result[benchmark]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path, help="completed evaluation directories")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--x-axis", choices=("examples", "flops"), default="examples")
    parser.add_argument("--combined", action="store_true", help="also write a three-panel figure with a shared legend")
    parser.add_argument("--confidence-intervals", action="store_true",
                        help="replace point markers with 95%% Wilson intervals")
    args = parser.parse_args()
    try:
        baseline, points = collect(args.runs, args.x_axis)
    except ValueError as error:
        parser.error(str(error))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    args.out.mkdir(parents=True, exist_ok=True)
    budgets = sorted({budget for method_points in points.values() for budget in method_points})
    use_flops = args.x_axis == "flops"
    xlabel = "Estimated training compute (PFLOPs)" if use_flops else "Training examples"
    if use_flops:
        with (args.out / "training_flops.csv").open("w", encoding="utf-8", newline="") as output:
            writer = csv.writer(output)
            writer.writerow(("method", "training_examples", "estimated_training_flops"))
            writer.writerow(("base", 0, 0))
            for method, method_points in points.items():
                for budget, row in sorted(method_points.items()):
                    writer.writerow((method, budget, row["training_flops"]))
    def draw_panel(ax, benchmark, key):
        for method, label in LABELS.items():
            ordered = sorted(points[method].items())
            x = [row["training_flops"] / 1e15 if use_flops else n for n, row in ordered]
            scores = [metric(row, benchmark, key) for _, row in ordered]
            y = [100 * score["rate"] for score in scores]
            line, = ax.plot(x, y, marker=None if args.confidence_intervals else "o", label=label)
            if args.confidence_intervals:
                bounds = [score["wilson_95"] for score in scores]
                ax.errorbar(x, y, yerr=[
                    [max(0, value - 100 * bound[0]) for value, bound in zip(y, bounds)],
                    [max(0, 100 * bound[1] - value) for value, bound in zip(y, bounds)],
                ], fmt="none", ecolor=line.get_color(), alpha=0.65, elinewidth=0.8, capsize=2)
        base = metric(baseline, benchmark, key)
        ax.axhline(100 * base["rate"], color="0.35", linestyle="--", label="Base")
        ax.set_xscale("log")
        if not use_flops:
            ax.set_xticks(budgets, labels=[f"{n:,}" for n in budgets])
        ax.yaxis.set_major_formatter(PercentFormatter())
        ax.grid(axis="y", alpha=0.25)

    for benchmark, key, title in METRICS:
        fig, ax = plt.subplots(figsize=(7.4, 4.4), layout="constrained")
        draw_panel(ax, benchmark, key)
        ax.set(xlabel=xlabel, ylabel=title)
        ax.legend(frameon=False)
        stem = f"{benchmark}_{key or 'accuracy'}"
        fig.savefig(args.out / f"{stem}.png", dpi=200)
        fig.savefig(args.out / f"{stem}.pdf")
        plt.close(fig)

    if args.combined:
        with plt.rc_context({"font.size": 8, "axes.titlesize": 9, "lines.markersize": 4}):
            fig, axes = plt.subplots(1, 3, figsize=(6.5, 2.45), sharex=True)
            for panel, (ax, (benchmark, key, title)) in enumerate(zip(axes, METRICS)):
                draw_panel(ax, benchmark, key)
                ax.yaxis.set_major_formatter(PercentFormatter(decimals=0))
                ax.set_title(f"({chr(97 + panel)}) {title}")
                if not use_flops:
                    ax.tick_params(axis="x", labelrotation=35)
            handles, labels = axes[0].get_legend_handles_labels()
            fig.legend(handles, labels, loc="upper center", ncol=5, frameon=False)
            fig.supxlabel(xlabel, y=0.04, fontsize=8)
            fig.subplots_adjust(left=0.085, right=0.99, top=0.78, bottom=0.22, wspace=0.32)
            fig.savefig(args.out / "evaluation_triptych.pdf")
            fig.savefig(args.out / "evaluation_triptych.png", dpi=250)
            plt.close(fig)


if __name__ == "__main__":
    main()
