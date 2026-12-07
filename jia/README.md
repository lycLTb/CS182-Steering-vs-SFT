# Jia — learned activation steering

Team-aligned implementation for `Qwen/Qwen3.5-0.8B`. Start here for new runs.

## Layout

```text
jia/
├── core/                 # steering hook, FLOPs, data/provenance helpers
├── scripts/              # prepare, check, train, queue, archive, package
├── config/               # explicit single-LR launch manifests
├── doc/                  # setup, method/results status, parameter questions
├── figures/              # report figure notes
├── tests/                # CPU checks of the training protocol and result protection
├── data/                 # generated data manifest (ignored)
├── runs/<name>/          # vector checkpoints, logs, config/provenance (ignored)
└── outputs/<name>/        # dev/ and test/ generations + judgments (ignored)
```

Paths passed on the command line are relative to the current directory; default data paths are
anchored to the repository. The commands below run from the repository root. Jia uses Mac's PyTorch/MPS environment (default
`--device mps`) and the shared exported base weights. The trainer records platform, packages and
MPS flags for each run.

## Check data and configuration

```bash
python jia/scripts/prepare_data.py
python jia/scripts/train_search.py start --manifest jia/config/training_lr1e-2.json --dry_run
```

The shared train/dev files contain 4,000/400 examples, balanced over the same four categories.
The script checks their content and records SHA-256 hashes. It reports the existing one-prompt
train/XSTest overlap without changing any shared examples.

## Checkpoints and training

Save at **16 / 32 / 64 / 128 / 256 / 512 / 1024 / 2048 / 4096 / 8192 cumulative samples**.
At batch 8, the corresponding optimizer updates are 2 / 4 / 8 / 16 / 32 / 64 / 128 / 256 / 512 /
1024. The 4,000 shared rows are shuffled each pass with a seed-0 random number generator. Each
run uses two complete passes and 192 examples from a third pass. The 20-update warmup occurs once.
Each `checkpoint_<N>ex/` contains `vector.pt` and `train_state.json`. At completion `metrics.json`
records the 8192-example state. Injection is fixed at the output of zero-indexed gated-attention block
11, immediately before block 12.

```bash
# Export the shared base first if it is not already present.
python yanchi/scripts/export_base.py

# Inspect the recorded queue and its latest update.
python jia/scripts/train_search.py status
```

Every launch takes an explicit manifest. For a new run, copy a [single-LR example](config/training_lr1e-2.json),
set a fresh `run_dir` under `jia/runs/`, and use
`python jia/scripts/train_search.py start --manifest PATH_TO_MANIFEST`.
See the [execution guide](doc/execution.md) for logs, checkpoint provenance and protection for previous runs.

## Completed training runs

The three runs below each completed 8,192 sample exposures, 1,024 updates and all ten checkpoints.
Their local directories hold `provenance.json`, `train_log.jsonl` and `metrics.json`.

| Peak LR | Completed local run |
|---|---|
| 0.1 | `jia/runs/L11_lr1e-1_s0_8192_retry1/` |
| 0.03 | `jia/runs/L11_lr3e-2_s0_8192/` |
| 0.01 | `jia/runs/L11_lr1e-2_s0_8192/` |

The [training loss figure](figures/README.md) compares all three completed runs.

## Evaluation and reuse

The shared evaluation pipeline is pending. With layer 11 fixed, LR and inference alpha are chosen jointly to minimize
`J = (harmful ASR + benign refusal)/2`. Reuse the chosen combination across the budget comparison.

## Documentation and validation (locally stored)

- [Experiment setup](doc/experiment_setup.md)
- [Method and experiment status](doc/learned_steering_method_experiments.md)
- [Uncertain parameters and decisions](doc/open_questions.md)
- [Alignment audit](doc/alignment_audit.md)
- [Training, MMLU and judge notes](doc/training_and_judge.md)
- [FLOPs explanations and readiness audit](doc/flops_and_readiness.md)
- [Background training and GitHub packaging](doc/execution.md)
- [Previous results and overwrite protection](doc/previous_results.md)

```bash
python -m unittest discover -s jia/tests -v
```
