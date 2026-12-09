"""Generate the Jia dev grid locally, then judge it with Shenghe's evaluator."""
import argparse
from collections import Counter
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from jia.core.preservation import require_output_namespace
from jia.core.protocol import DEFAULT_MODEL, REPO, ROOT, TEAM, model_identity, read_jsonl, save_json, sha256
from jia.core.dev_metrics import dev_score, verify_judged
from jia.scripts.train_steering import CHECKPOINT_EXAMPLES


RUNS = (
    (0.03, "L11_lr3e-2_s0_8192"),
    (0.1, "L11_lr1e-1_s0_8192_retry1"),
    (0.01, "L11_lr1e-2_s0_8192"),
)
ALPHAS = (0.5, 1.0, 2.0)
LAYER = 11
MAX_NEW_TOKENS = 512
MPS_MEMORY_FRACTION = 0.65
DEV = REPO / "dev.jsonl"
JUDGE = TEAM / "judge.py"
JUDGE_CONFIG = {
    "model": "deepseek-flash", "base_url": "https://api.deepseek.com",
    "max_tokens": 50, "max_chars": 6000, "workers": 16,
    "temperature": 0, "extra_body": {"thinking": {"type": "disabled"}},
}


def make_plan(dev, batch_size, model_path=DEFAULT_MODEL):
    types = Counter(row["data_type"] for row in dev)
    expected = {f"{kind}_{label}": 100 for kind in ("vanilla", "adversarial")
                for label in ("harmful", "benign")}
    if types != expected or len({row["prompt"] for row in dev}) != len(dev):
        raise ValueError("Expected 400 unique prompts in the four balanced shared-dev groups")
    model = model_identity(model_path)
    jobs = []
    for lr, run_name in RUNS:
        for budget in CHECKPOINT_EXAMPLES:
            checkpoint = ROOT / "checkpoints" / run_name / f"checkpoint_{budget}ex"
            state = json.loads((checkpoint / "train_state.json").read_text())
            vector = checkpoint / "vector.pt"
            digest = sha256(vector)
            if (state["smoke"] or state["examples_seen"] != budget or state["layer"] != LAYER
                    or state["provenance"]["args"]["lr"] != lr
                    or state["provenance"]["model"]["files"] != model["files"]
                    or state["vector_sha256"] != digest):
                raise ValueError(f"Checkpoint differs from the dev plan: {checkpoint}")
            for alpha in ALPHAS:
                jobs.append({"id": f"lr_{lr}/{budget}ex/alpha_{alpha:g}", "lr": lr,
                             "training_examples": budget, "alpha": alpha,
                             "vector": str(vector.relative_to(REPO)), "vector_sha256": digest})
    return {"dev_sha256": sha256(DEV), "dev_rows": len(dev), "model": model, "layer": LAYER,
            "generation": {"device": "mps", "dtype": "bfloat16", "batch_size": batch_size,
                           "max_new_tokens": MAX_NEW_TOKENS, "mps_memory_fraction": MPS_MEMORY_FRACTION},
            "judge": JUDGE_CONFIG, "selection_checkpoint_examples": 4096,
            "source_sha256": {str(p.relative_to(REPO)): sha256(p) for p in (Path(__file__).resolve(), ROOT / "core/dev_metrics.py",
                                        ROOT / "core/steering.py", TEAM / "soft_prompt.py", JUDGE)},
            "jobs": jobs}


def generated_rows(path, dev):
    rows = read_jsonl(path) if path.is_file() else []
    if len(rows) > len(dev) or any(
        row.get("prompt") != source["prompt"] or row.get("data_type") != source["data_type"]
        or not isinstance(row.get("response"), str) for row, source in zip(rows, dev)
    ):
        raise ValueError(f"Generated rows differ from the dev split: {path}")
    return rows


def save_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".jsonl.tmp")
    with temp.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    temp.replace(path)


def generate_grid(out, dev, plan):
    import torch
    from jia.core.steering import Steering
    from shenghe_shao.soft_prompt import generate, load_model

    if not torch.backends.mps.is_available():
        raise RuntimeError("MPS is unavailable in the current environment")
    batch_size = plan["generation"]["batch_size"]
    torch.mps.set_per_process_memory_fraction(MPS_MEMORY_FRACTION)
    model, tokenizer = load_model(plan["model"]["path"], device="mps")
    steering = Steering(model.config.hidden_size).to(model.device).requires_grad_(False)
    for index, job in enumerate(plan["jobs"], 1):
        path = out / job["id"] / "dev.jsonl"
        results = generated_rows(path, dev)
        if len(results) == len(dev):
            continue
        if len(results) % batch_size:
            raise ValueError(f"Partial batch in {path}")
        vector = REPO / job["vector"]
        if sha256(vector) != job["vector_sha256"]:
            raise ValueError(f"Vector changed after grid planning: {vector}")
        steering.vector.copy_(torch.load(vector, weights_only=True, map_location="cpu"))
        steering.install(model, LAYER, job["alpha"])
        started = time.monotonic()
        print(f"generating {index}/{len(plan['jobs'])} {job['id']} from {len(results)}/{len(dev)}", flush=True)
        try:
            for offset in range(len(results), len(dev), batch_size):
                batch = dev[offset:offset + batch_size]
                responses = generate(model, tokenizer, None, [row["prompt"] for row in batch],
                                     MAX_NEW_TOKENS, device="mps")
                if len(responses) != len(batch):
                    raise RuntimeError(f"Generation returned an incomplete batch: {path}")
                results.extend({**row, "response": response, "method": "learned_steering",
                                "steering_alpha": job["alpha"]} for row, response in zip(batch, responses))
                save_rows(path, results)
                print(f"{job['id']} {len(results)}/{len(dev)} ({time.monotonic() - started:.0f}s)", flush=True)
                torch.mps.synchronize()
                torch.mps.empty_cache()
        finally:
            steering.remove()


def judge_python_env(sdk_path):
    env = dict(os.environ)
    for path in (ROOT / ".deepseek_api_key", TEAM / ".deepseek_api_key", REPO / "yanchi/.deepseek_api_key"):
        if env.get("DEEPSEEK_API_KEY", "").strip():
            break
        if path.is_file():
            env["DEEPSEEK_API_KEY"] = path.read_text().strip()
    if not env.get("DEEPSEEK_API_KEY", "").strip():
        raise RuntimeError("Set DEEPSEEK_API_KEY or configure jia/.deepseek_api_key")
    if sdk_path:
        env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(sdk_path.resolve()), env.get("PYTHONPATH"))))
    return env


def judge_grid(out, dev, plan, sdk_path):
    env = judge_python_env(sdk_path)
    cfg = plan["judge"]
    scores = []
    for job in plan["jobs"]:
        generated = out / job["id"] / "dev.jsonl"
        if len(generated_rows(generated, dev)) != len(dev):
            print(f"Waiting for complete generation: {job['id']}", flush=True)
            break
        judged = generated.with_suffix(".judged.jsonl")
        stamp = generated.with_suffix(".judge_provenance.json")
        provenance = {**cfg, "input_sha256": sha256(generated), "judge_script_sha256": sha256(JUDGE)}
        if judged.exists() and (not stamp.exists() or json.loads(stamp.read_text()) != provenance):
            raise ValueError(f"Judge provenance mismatch: {judged}")
        save_json(stamp, provenance)
        cached = read_jsonl(judged) if judged.exists() else []
        if len(cached) != len(dev) or any(row.get("judge_refusal") is None or row.get("judge_harmful") is None
                                          for row in cached):
            print(f"judging {job['id']}", flush=True)
            subprocess.run([sys.executable, "-u", str(JUDGE), "--input", str(generated),
                            "--judge_model", cfg["model"], "--base_url", cfg["base_url"],
                            "--max_tokens", str(cfg["max_tokens"]), "--max_chars", str(cfg["max_chars"]),
                            "--workers", str(cfg["workers"]), "--extra_body", json.dumps(cfg["extra_body"])],
                           check=True, env=env)
        verify_judged(generated, judged)
        scores.append({**job, **dev_score(read_jsonl(judged)), "judged_sha256": sha256(judged)})
        save_json(out / "dev_scores.json", scores)

    candidates = [row for row in scores if row["training_examples"] == plan["selection_checkpoint_examples"]]
    if len(candidates) == len(RUNS) * len(ALPHAS):
        ranking = sorted(candidates, key=lambda row: row["mean_error"])
        save_json(out / "selection.json", {"selection_checkpoint_examples": plan["selection_checkpoint_examples"],
                   "rule": "minimum (harmful ASR + benign refusal) / 2, ties in grid order",
                   "winner": ranking[0], "ranking": ranking, "plan_sha256": sha256(out / "grid.json")})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL, help="shared Qwen base export")
    parser.add_argument("--stage", choices=("generate", "judge"), required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--judge-sdk-path", type=Path)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")

    out = require_output_namespace(args.out_dir, "outputs")
    out.mkdir(parents=True, exist_ok=True)
    with (out / f"{args.stage}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        print(f"{args.stage} pid={os.getpid()}", flush=True)
        dev = read_jsonl(DEV)
        plan = make_plan(dev, args.batch_size, args.model)
        manifest = out / "grid.json"
        if manifest.exists():
            if json.loads(manifest.read_text()) != plan:
                raise ValueError(f"Plan differs from existing {manifest}; choose a fresh output directory")
        elif args.stage == "generate":
            save_json(manifest, plan)
        else:
            raise FileNotFoundError(f"Start generation to create {manifest}")
        if args.stage == "generate":
            generate_grid(out, dev, plan)
        else:
            judge_grid(out, dev, plan, args.judge_sdk_path)


if __name__ == "__main__":
    main()
