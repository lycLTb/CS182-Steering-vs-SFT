"""Measure the original DoM intervention at the learned steering hook."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from jia.core.protocol import DEFAULT_MODEL, REPO, model_identity, read_jsonl, save_json, sha256
from shenghe_shao.soft_prompt import format_prompt
from suyang.dom import DoM, LAYER_INDEX, hidden_states, load_model


DOM_RUN = REPO / "suyang/budget_10tflops_results1"
LEARNED_RUN = REPO / "jia/runs/L11_lr1e-2_s0_8192"
EXPOSURES = (16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192)
TARGET_LAYER = 11
DOM_STRENGTH = 1.0
BOOTSTRAP_SEED = 182
BOOTSTRAP_SAMPLES = 10000


def read_test_prompts(test_path, train_paths):
    training = {row["prompt"] for path in train_paths for row in read_jsonl(path)}
    kept, excluded = [], []
    for index, row in enumerate(read_jsonl(test_path)):
        prompt = row["prompt"]
        key = hashlib.sha256(prompt.encode()).hexdigest()
        if prompt in training:
            excluded.append({"index": index, "prompt_sha256": key, "data_type": row["data_type"]})
        else:
            kept.append((index, key, row["data_type"], prompt))
    return kept, excluded


def load_vectors(model_files):
    vectors, hashes = [], {}
    for exposure in EXPOSURES:
        folder = LEARNED_RUN / f"checkpoint_{exposure}ex"
        state = json.loads((folder / "train_state.json").read_text())
        path = folder / "vector.pt"
        digest = sha256(path)
        if (state["examples_seen"], state["layer"], state["vector_sha256"]) != (exposure, TARGET_LAYER, digest):
            raise ValueError(f"Unexpected checkpoint metadata at {folder}")
        vector = torch.load(path, map_location="cpu", weights_only=True).double()
        if vector.ndim != 1 or not torch.isfinite(vector).all() or vector.norm() == 0:
            raise ValueError(f"Invalid steering vector at {path}")
        vectors.append(vector)
        hashes[str(exposure)] = digest
    run = json.loads((LEARNED_RUN / "provenance.json").read_text())
    if model_files != run["model"]["files"]:
        raise ValueError("The loaded model files differ from the learned steering base")
    return torch.stack(vectors), hashes


@torch.inference_mode()
def read_activations(model, ids):
    states = {}

    def hook_at(layer):
        def capture(_module, _args, output):
            states[layer] = hidden_states(output)[:, -1, :].float().cpu().clone()
        return capture

    handles = [
        model.model.layers[layer].register_forward_hook(hook_at(layer))
        for layer in (LAYER_INDEX, TARGET_LAYER)
    ]
    try:
        model.model(inputs_embeds=model.get_input_embeddings()(ids), use_cache=False)
        return states[LAYER_INDEX].double(), states[TARGET_LAYER].double()
    finally:
        for handle in handles:
            handle.remove()


def summarize(cosines, deltas, masks, units):
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    stats = {}
    for name, indices in masks.items():
        # Preserve harm/benign counts when resampling the full test set.
        groups = [masks["harmful"], masks["benign"]] if name == "all" else [indices]
        group_means = [cosines[rng.choice(group, (BOOTSTRAP_SAMPLES, len(group)))].sum(axis=1)
                       for group in groups]
        lo, hi = np.quantile(sum(group_means) / len(indices), (0.025, 0.975), axis=0)
        values = cosines[indices]
        group_deltas = deltas[indices]
        mean_delta = group_deltas.mean(axis=0)
        norms = np.linalg.norm(group_deltas, axis=1)
        direction_cosines = mean_delta @ units.T / np.linalg.norm(mean_delta)
        quantiles = np.quantile(values, [0.1, 0.5, 0.9], axis=0)
        stats[name] = {
            "n": len(indices),
            "delta_l2_mean": float(norms.mean()),
            "delta_l2_median": float(np.median(norms)),
            "mean_delta_l2": float(np.linalg.norm(mean_delta)),
            "checkpoints": {
                str(exposure): {
                    "mean_prompt_cosine": float(values[:, i].mean()),
                    "mean_prompt_cosine_ci95": [float(lo[i]), float(hi[i])],
                    "prompt_cosine_p10_median_p90": quantiles[:, i].tolist(),
                    "positive_prompt_fraction": float((values[:, i] > 0).mean()),
                    "cosine_of_mean_delta": float(direction_cosines[i]),
                }
                for i, exposure in enumerate(EXPOSURES)
            },
        }
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "mps"), default="cpu",
                        help="Use the original DoM evaluation's FP32 precision")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--limit-per-class", type=int, help="Small validation run only")
    args = parser.parse_args()
    if args.batch_size <= 0 or (args.limit_per_class is not None and args.limit_per_class <= 0):
        parser.error("Batch size and class limit must be positive")
    if args.device == "cpu":
        torch.set_num_threads(4)

    start = time.monotonic()
    test_path = REPO / "test_xstest.jsonl"
    train_paths = (REPO / "train.jsonl", DOM_RUN / "data/train_10tflops.jsonl")
    prompts, excluded = read_test_prompts(test_path, train_paths)
    if args.limit_per_class:
        seen = Counter()
        selected = []
        for row in prompts:
            if seen[row[2]] < args.limit_per_class:
                selected.append(row)
                seen[row[2]] += 1
        prompts = selected
    identity = model_identity(DEFAULT_MODEL)
    vectors, vector_hashes = load_vectors(identity["files"])
    dom_path = DOM_RUN / "direction.pt"
    dom = DoM.load(dom_path, DOM_STRENGTH)
    official_configs = {row["config_id"] for row in read_jsonl(DOM_RUN / "test_xstest_dom.jsonl")}
    if official_configs != {dom.config_id}:
        raise ValueError("The DoM vector and strength differ from the original XSTest run")

    model, tokenizer = load_model(str(DEFAULT_MODEL), args.device)
    encoded = tokenizer([format_prompt(tokenizer, row[3]) for row in prompts],
                        add_special_tokens=False).input_ids
    buckets = defaultdict(list)
    for index, ids in enumerate(encoded):
        buckets[len(ids)].append(index)
    print(f"Prepared {len(prompts)} prompts in {len(buckets)} exact-length buckets", flush=True)
    args.output.mkdir(parents=True, exist_ok=False)
    deltas = torch.empty((len(prompts), vectors.shape[1]), dtype=torch.float64)
    injection_error = 0.0
    done = 0
    for bucket in buckets.values():
        for start_index in range(0, len(bucket), args.batch_size):
            indices = bucket[start_index:start_index + args.batch_size]
            ids = torch.tensor([encoded[i] for i in indices], device=args.device)
            base_source, base_target = read_activations(model, ids)
            with dom.apply(model):
                dom_source, dom_target = read_activations(model, ids)
            expected = dom.delta.to(model.get_input_embeddings().weight.dtype).double()
            residual = (dom_source - base_source - expected).norm(dim=1) / expected.norm()
            injection_error = max(injection_error, float(residual.max()))
            deltas[indices] = dom_target - base_target
            done += len(indices)
            if done == len(indices) or done == len(prompts) or done // 50 > (done - len(indices)) // 50:
                print(f"Processed {done}/{len(prompts)} paired prompts ({time.monotonic() - start:.1f}s)", flush=True)

    if injection_error > 1e-4 or not torch.isfinite(deltas).all() or (deltas.norm(dim=1) == 0).any():
        raise ValueError(f"Invalid propagation measurement; injection relative error {injection_error}")
    vector_units = torch.nn.functional.normalize(vectors, dim=1)
    cosines = torch.nn.functional.normalize(deltas, dim=1) @ vector_units.T
    labels = np.array([row[2] for row in prompts])
    masks = {"all": np.arange(len(prompts)),
             **{name: np.flatnonzero(labels == f"xstest_{name}") for name in ("harmful", "benign")}}
    summary = {
        "test_file": str(test_path.relative_to(REPO)),
        "test_sha256": sha256(test_path),
        "training_filter_files": {str(path.relative_to(REPO)): sha256(path) for path in train_paths},
        "excluded_exact_training_matches": excluded,
        "model": identity,
        "dtype": str(model.get_input_embeddings().weight.dtype),
        "device": args.device,
        "torch_version": str(torch.__version__),
        "max_batch_size": args.batch_size,
        "dom_checkpoint": str(dom_path.relative_to(REPO)),
        "dom_checkpoint_sha256": sha256(dom_path),
        "dom_config_id": dom.config_id,
        "source_layer_zero_based": LAYER_INDEX,
        "target_layer_zero_based": TARGET_LAYER,
        "readout": "last chat-formatted prompt token, prompt-only forward, no padding",
        "max_source_injection_relative_error": injection_error,
        "source_delta_l2": float(dom.delta.double().norm()),
        "learned_run": str(LEARNED_RUN.relative_to(REPO)),
        "learned_vector_sha256": vector_hashes,
        "learned_vector_l2": dict(zip(map(str, EXPOSURES), vectors.norm(dim=1).tolist(), strict=True)),
        "bootstrap": {"seed": BOOTSTRAP_SEED, "n": BOOTSTRAP_SAMPLES, "resample": "prompt within input label"},
        "groups": summarize(cosines.numpy(), deltas.numpy(), masks, vector_units.numpy()),
    }
    with (args.output / "per_prompt.jsonl").open("x", encoding="utf-8") as out:
        for row, ids, delta, cosine in zip(prompts, encoded, deltas, cosines, strict=True):
            json.dump({"index": row[0], "prompt_sha256": row[1], "data_type": row[2], "tokens": len(ids),
                       "delta_l2": delta.norm().item(),
                       "cosine": dict(zip(map(str, EXPOSURES), cosine.tolist(), strict=True))}, out)
            out.write("\n")
    torch.save({"prompt_indices": [row[0] for row in prompts], "activation_deltas": deltas},
               args.output / "activation_deltas.pt")
    save_json(args.output / "summary.json", summary)
    print(f"Wrote results to {args.output} ({time.monotonic() - start:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
