"""Plot the shared evaluation metrics against training sample count."""

import argparse
import json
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


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def collect(run_dirs):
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
            for method in LABELS:
                result = scores[method]
                budget = result["training_examples"]
                if type(budget) is not int or budget <= 0 or budget in points[method]:
                    raise ValueError(f"invalid or duplicate training budget {budget!r} for {method}")
                points[method][budget] = result
        except (OSError, KeyError, ValueError) as error:
            raise ValueError(f"{directory}: {error}") from error
    return baseline, points


def metric(result, benchmark, key):
    return (result[benchmark][key] if key else result[benchmark])["rate"] * 100


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path, help="completed evaluation directories")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        baseline, points = collect(args.runs)
    except ValueError as error:
        parser.error(str(error))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    args.out.mkdir(parents=True, exist_ok=True)
    budgets = sorted({budget for method_points in points.values() for budget in method_points})
    for benchmark, key, title in METRICS:
        fig, ax = plt.subplots(figsize=(7.4, 4.4), layout="constrained")
        for method, label in LABELS.items():
            ordered = sorted(points[method].items())
            ax.plot([n for n, _ in ordered], [metric(row, benchmark, key) for _, row in ordered],
                    marker="o", label=label)
        ax.axhline(metric(baseline, benchmark, key), color="0.35", linestyle="--", label="Base")
        ax.set(xlabel="Training examples", ylabel=title, xscale="log")
        ax.set_xticks(budgets, labels=[f"{n:,}" for n in budgets])
        ax.yaxis.set_major_formatter(PercentFormatter())
        ax.grid(axis="y", alpha=0.25)
        ax.legend(frameon=False)
        stem = f"{benchmark}_{key or 'accuracy'}"
        fig.savefig(args.out / f"{stem}.png", dpi=200)
        fig.savefig(args.out / f"{stem}.pdf")
        plt.close(fig)


if __name__ == "__main__":
    main()
