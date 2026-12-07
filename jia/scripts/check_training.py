"""One real-model forward/backward readiness check; no optimizer update or API call.

Uses the first shuffled training batch and the production layer/loss/checkpointing.
It writes diagnostic metrics, never a trainable checkpoint or benchmark result.
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from jia.core.protocol import (DEFAULT_MODEL, REPO, TEAM, environment, load_source,
                               model_identity, read_jsonl, save_json)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", choices=("mps", "cpu"), default="mps")
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--batch_selection", choices=("first", "longest"), default="first")
    p.add_argument("--memory_fraction", type=float, default=0.5,
                   help="MPS allocation cap for the diagnostic process only")
    args = p.parse_args()
    import psutil
    import torch
    from jia.core.steering import Steering
    result = {"purpose": "training readiness only; no optimizer updates", "environment": environment(args.device),
              "batch_size": args.batch_size, "max_len": 1536, "layer": 11,
              "batch_selection": args.batch_selection,
              "available_ram_gib_before": psutil.virtual_memory().available / 2**30}
    if args.device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS inaccessible in this process; run the check with Mac GPU access")
    if args.device == "mps":
        torch.mps.set_per_process_memory_fraction(args.memory_fraction)
        result["diagnostic_mps_memory_fraction"] = args.memory_fraction
    print(json.dumps(result), flush=True)
    try:
        result["model"] = model_identity(args.model)
        shared = load_source("training_readiness_shared", TEAM / "soft_prompt.py")
        loss_fn = load_source("training_readiness_loss", REPO / "yanchi/core/sft_loss.py").causal_lm_loss
        model, tok = shared.load_model(str(args.model.resolve()), args.device)
        model.config.use_cache = False
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.train()
        steer = Steering(model.config.hidden_size).to(args.device).install(model, 11)
        rows = read_jsonl(REPO / "train.jsonl")
        random.Random(0).shuffle(rows)
        if args.batch_selection == "longest":
            lengths = []
            truncated = 0
            for row in rows:
                prompt = tok(shared.format_prompt(tok, row["prompt"]), add_special_tokens=False).input_ids
                response = tok(row["response"] + shared.end_of_turn(tok), add_special_tokens=False).input_ids
                truncated += len(prompt) > 1472
                lengths.append(min(len(prompt), 1472) + min(len(response), 1536 - min(len(prompt), 1472)))
            result["training_prompts_truncated_at_1472"] = truncated
            rows = [rows[i] for i in sorted(range(len(rows)), key=lambda i: lengths[i], reverse=True)]
        ids, mask, labels = shared.build_train_batch(tok, rows[:args.batch_size], 1536, args.device)
        result["real_sequence_lengths"] = mask.sum(1).tolist()
        result["supervised_tokens"] = int((labels[:, 1:] != -100).sum())
        print(json.dumps({"event": "batch_ready", "shape": list(ids.shape),
                          "lengths": result["real_sequence_lengths"]}), flush=True)
        if args.device == "mps":
            torch.mps.synchronize()
        start = time.perf_counter()
        value = loss_fn(model, ids, mask, labels, chunk=128)
        print(json.dumps({"event": "forward_complete", "loss": value.item()}), flush=True)
        value.backward()
        if args.device == "mps":
            torch.mps.synchronize()
        grad = steer.vector.grad
        ok = bool(torch.isfinite(value)) and grad is not None and bool(torch.isfinite(grad).all()) and bool(grad.abs().any())
        ok = ok and not any(p.grad is not None for p in model.parameters())
        result.update(status="passed" if ok else "failed", loss=value.item(),
                      vector_grad_norm=None if grad is None else grad.float().norm().item(),
                      forward_backward_seconds=time.perf_counter()-start,
                      rss_gib=psutil.Process().memory_info().rss/2**30,
                      available_ram_gib_after=psutil.virtual_memory().available/2**30,
                      mps_allocated_gib=torch.mps.current_allocated_memory()/2**30 if args.device == "mps" else None,
                      mps_driver_gib=torch.mps.driver_allocated_memory()/2**30 if args.device == "mps" else None)
        steer.remove()
        save_json(args.output, result)
        print(json.dumps(result, indent=2), flush=True)
        if not ok:
            raise RuntimeError("Nonfinite or missing vector gradient / frozen model has gradients")
    except Exception as exc:
        result.update(status="failed", error=str(exc))
        save_json(args.output, result)
        raise


if __name__ == "__main__":
    main()
