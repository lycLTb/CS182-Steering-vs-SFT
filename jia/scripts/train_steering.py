"""Train one steering vector with the team's batch/order/loss/budget protocol.

Example: python jia/scripts/train_steering.py --out_dir jia/runs/L11_lr1e-2_s0_8192
Use --dry_run for a CPU-only data/configuration check, without loading weights.
"""
import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from jia.core.protocol import (DEFAULT_MODEL, REPO, TEAM, data_manifest, environment,
                               load_source, model_identity, read_jsonl, save_json, training_source_hashes)
from jia.core.preservation import require_output_namespace


CHECKPOINT_EXAMPLES = (16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192)
DEFAULT_CHECKPOINTS = ",".join(map(str, CHECKPOINT_EXAMPLES))
BATCH_SIZE = 8


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--out_dir", type=Path, required=True, help="relative to current directory")
    p.add_argument("--layer", type=int, choices=[11], default=11, help="fixed zero-based gated-attention block OUTPUT")
    p.add_argument("--lr", type=float, default=1e-2, help="provisional; select on dev, never on test")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--batch_size", type=int, default=BATCH_SIZE)
    p.add_argument("--max_len", type=int, default=1536)
    p.add_argument("--warmup_steps", type=int, default=20)
    p.add_argument("--save_at_examples", default=DEFAULT_CHECKPOINTS,
                   help="cumulative sample counts; stop at the largest checkpoint budget")
    p.add_argument("--max_steps", type=int, default=0, help="smoke test only; 0=run to the last checkpoint")
    p.add_argument("--log_every", type=int, default=10)
    p.add_argument("--loss_chunk", type=int, default=128, help="memory only; response-only CE is unchanged")
    p.add_argument("--untimed_warmup_batches", type=int, default=3)
    p.add_argument("--device", choices=("cuda", "cpu", "mps"), default="mps")
    p.add_argument("--mps_memory_fraction", type=float, default=0.65,
                   help="MPS process allocation cap; 0.65 passed the real longest-batch check")
    p.add_argument("--grad_checkpointing", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--dry_run", action="store_true")
    return p


def validate(args, n):
    if n <= 0 or args.batch_size <= 0 or args.max_len <= 64 or not math.isfinite(args.lr) or args.lr <= 0:
        raise ValueError("Require nonempty data, positive batch size, finite positive LR and max_len > 64")
    if args.max_steps < 0 or args.warmup_steps < 0 or args.untimed_warmup_batches < 0:
        raise ValueError("Step counts must be nonnegative")
    if args.log_every <= 0 or args.loss_chunk <= 0:
        raise ValueError("log_every and loss_chunk must be positive")
    if not 0 < args.mps_memory_fraction <= 1:
        raise ValueError("mps_memory_fraction must be in (0,1]")
    budgets = sorted(set(int(x) for x in args.save_at_examples.split(",") if x.strip()))
    if not budgets or any(b <= 0 or (b % n) % args.batch_size for b in budgets):
        raise ValueError("Checkpoint budgets must fall on an optimizer update, including an epoch's last partial batch")
    return budgets


def optimizer_updates(examples, epoch_size, batch_size):
    epochs, remainder = divmod(examples, epoch_size)
    return epochs * math.ceil(epoch_size / batch_size) + math.ceil(remainder / batch_size)


def shuffled_batches(data, batch_size, seed, examples):
    """Shuffle the shared rows afresh each epoch and stop at the requested sample budget."""
    rng = random.Random(seed)
    for start in range(0, examples, len(data)):
        rows = list(data)
        rng.shuffle(rows)
        limit = min(len(rows), examples - start)
        for i in range(0, limit, batch_size):
            yield rows[i:min(i + batch_size, limit)]


def train(args, model, tok, data, provenance):
    """Separate loop permits CPU integration checks without downloading a model."""
    import torch
    from jia.core.steering import Steering, SteeringFlops

    batch_fn = load_source("team_soft_prompt_training", TEAM / "soft_prompt.py").build_train_batch
    loss_fn = load_source("team_response_loss", REPO / "yanchi/core/sft_loss.py").causal_lm_loss
    budgets = validate(args, len(data))
    target_examples = budgets[-1]
    target_updates = optimizer_updates(target_examples, len(data), args.batch_size)
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError(f"Run directory must be empty: {out}. Use a new run name.")
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    model.requires_grad_(False)
    model.config.use_cache = False
    costs = SteeringFlops(model, args.layer)
    steer = Steering(model.config.hidden_size).to(args.device).install(model, args.layer)
    if args.grad_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.train()
    else:
        model.eval()
    opt = torch.optim.AdamW([steer.vector], lr=args.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / max(1, args.warmup_steps)))
    save_json(out / "provenance.json", provenance)

    def sync():
        if args.device == "cuda":
            torch.cuda.synchronize()
        elif args.device == "mps":
            torch.mps.synchronize()

    def objective(batch):
        ids, mask, labels = batch_fn(tok, batch, args.max_len, args.device)
        return loss_fn(model, ids, mask, labels, chunk=args.loss_chunk), mask, labels

    def release_mps_batch_memory():
        if args.device == "mps":
            # Variable batch shapes can leave enough cached buffers to exhaust the process cap.
            torch.mps.synchronize()
            torch.mps.empty_cache()

    # No parameter updates or Python-random calls here: data order matches the teammates.
    for k in range(args.untimed_warmup_batches):
        batch = data[k * args.batch_size:(k + 1) * args.batch_size]
        if not batch:
            break
        value, mask, labels = objective(batch)
        value.backward()
        opt.zero_grad(set_to_none=True)
        del value, mask, labels
        release_mps_batch_memory()
    sync()
    if args.device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    seen, step, tokens, flops, executed = 0, 0, 0, 0, 0
    response_tokens, squared_lengths, padded_tokens = 0, 0, 0
    smoke = 0 < args.max_steps < target_updates

    def save(tag):
        sync()
        folder = out / f"checkpoint_{tag}"
        folder.mkdir()
        torch.save(steer.vector.detach().cpu(), folder / "vector.pt")
        state = {"method": "learned_steering", "tag": tag, "layer": args.layer,
                 "injection": "output of model.model.layers[layer], zero-based",
                 "alpha": 1.0, "seed": args.seed, "step": step, "examples_seen": seen,
                 "completed_epochs": seen // len(data), "examples_into_epoch": seen % len(data),
                 "tokens_seen": tokens, "train_flops": flops, "executed_matmul_flops": executed,
                 "response_tokens_seen": response_tokens, "sum_squared_sequence_lengths": squared_lengths,
                 "padded_tokens_seen": padded_tokens,
                 "train_time_sec": time.perf_counter() - t0, "trainable_params": steer.vector.numel(),
                 "peak_mem_allocated_gb": torch.cuda.max_memory_allocated() / 2**30 if args.device == "cuda" else None,
                 "flops_convention": costs.describe(), "smoke": smoke,
                 "vector_sha256": None, "provenance": provenance}
        from jia.core.protocol import sha256
        state["vector_sha256"] = sha256(folder / "vector.pt")
        save_json(folder / "train_state.json", state)
        return state

    last_checkpoint = None
    try:
        with (out / "train_log.jsonl").open("w", encoding="utf-8") as log:
            for batch in shuffled_batches(data, args.batch_size, args.seed, target_examples):
                value, mask, labels = objective(batch)
                if not torch.isfinite(value):
                    raise RuntimeError("Nonfinite response loss")
                value.backward()
                grad = steer.vector.grad
                if grad is None or not torch.isfinite(grad).all() or not grad.abs().any():
                    raise RuntimeError("Missing finite nonzero vector gradient")
                torch.nn.utils.clip_grad_norm_([steer.vector], 1.0)
                used_lr = opt.param_groups[0]["lr"]
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                step += 1
                seen += len(batch)
                lengths = mask.sum(1).tolist()
                T, R = sum(lengths), int((labels[:, 1:] != -100).sum())
                tokens += T
                response_tokens += R
                squared_lengths += sum(int(n) ** 2 for n in lengths)
                padded_tokens += mask.numel()
                f, e = costs.batch(T, R)
                flops += f
                executed += e
                if step % args.log_every == 0 or seen in budgets or seen % len(data) == 0 or step == args.max_steps:
                    sync()
                    rec = {"step": step, "examples_seen": seen, "tokens_seen": tokens,
                           "loss": value.item(), "lr": used_lr, "next_lr": sched.get_last_lr()[0],
                           "elapsed_sec": time.perf_counter() - t0, "train_flops": flops}
                    log.write(json.dumps(rec) + "\n")
                    log.flush()
                    print(json.dumps(rec), flush=True)
                if seen in budgets:
                    last_checkpoint = save(f"{seen}ex")
                del value, mask, labels, grad
                release_mps_batch_memory()
                if args.max_steps and step >= args.max_steps:
                    break
        final = last_checkpoint
        if final is None or final["examples_seen"] != seen:
            final = save("final")
        save_json(out / "metrics.json", final)
        return final
    finally:
        steer.remove()


def main():
    args = parser().parse_args()
    args.out_dir = require_output_namespace(args.out_dir, "runs")
    manifest = data_manifest()
    data = read_jsonl(REPO / "train.jsonl")
    budgets = validate(args, len(data))
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    if args.dry_run:
        print(json.dumps({"args": config, "data": manifest, "status": "configuration check only",
                          "checkpoints": [{"examples_seen": b, "step": optimizer_updates(b, len(data), args.batch_size)}
                                          for b in budgets]}, indent=2))
        return
    import torch
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Requested CUDA is unavailable; Jia's configured Mac backend is MPS.")
    if args.device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS inaccessible in this process; run with Mac GPU access outside the sandbox.")
    if args.device == "mps":
        torch.mps.set_per_process_memory_fraction(args.mps_memory_fraction)
    provenance = {"args": config, "data": manifest, "model": model_identity(args.model),
                  "environment": environment(args.device), "source_sha256": training_source_hashes(),
                  "protocol": "shared-team batching; reshuffle each epoch; stop at last sample budget; warmup then constant"}
    shared = load_source("team_soft_prompt_loader", TEAM / "soft_prompt.py")
    model, tok = shared.load_model(str(args.model.resolve()), args.device)
    train(args, model, tok, data, provenance)


if __name__ == "__main__":
    main()
