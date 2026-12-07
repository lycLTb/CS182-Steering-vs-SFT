# Training Execution and Local Files

The completed LR 0.1, 0.03 and 0.01 runs use fixed zero-based block-11 output injection,
seed 0, batch 8, max_len 1536, a frozen bf16 base and an fp32 steering vector. Each run
processes 8,192 sample exposures (1,024 updates) and saves at
16, 32, 64, 128, 256, 512, 1024, 2048, 4096 and 8192 examples.

## Start and inspect

Run from the repository root, using PyTorch with MPS backend (Apple Silicon):

```bash
python jia/scripts/train_search.py start --manifest jia/config/training_lr1e-2.json --dry_run
python jia/scripts/train_search.py status
```

For a new launch, copy a single-LR manifest, choose a fresh `run_dir`, and pass the copy to
`train_search.py start --manifest`. The launcher records that file's SHA-256 separately from the
training source hashes. 

## Local status and outputs

| Path | Contents |
|---|---|
| `jia/runs/search_state.json` | Current queue status, controller/worker PIDs, paths and exit status |
| `jia/runs/search_<UTC timestamp>/` | Controller log, per-run console logs and state snapshot |
| [Completed runs](../README.md#completed-training-runs) | All ten checkpoints, every-update logs, provenance and final metrics |

The first three forward/backward batches are untimed kernel warmup with no optimizer updates.
They may take time before the first training-log row appears. The trainer logs each optimizer
update and releases unused MPS allocator buffers after each batch.

The controller verifies that each successful run has 8,192 examples, 1,024 updates and all ten
checkpoints. Failures stop the queue and are recorded. The controller checks the launch-time
training code, configuration and data hashes before each run.

Use `train_search.py status` to see the active run and the latest logged update.

## Evaluation

The team will define the dev generation, judging, selection, MMLU and MT-Bench pipeline later.
The shared base and locally verified evaluation data are already prepared.
