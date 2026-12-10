# CS182-Steering-vs-SFT

This project compares difference-of-means (DoM) activation steering, learned activation steering, soft prompt tuning, and LoRA fine-tuning for improving the safety of Qwen3.5-0.8B under limited compute budgets.

See suyang for DoM activation steering, jia for learned activation steering, shenghe_shao for soft prompt tuning, and yanchi for LoRA fine-tuning.

## Shared final evaluation

Copy `evaluation.example.json` to `evaluation.json` and enter the four selected
intervention artifacts. The learned-steering layer is a zero-based output block
index. The DoM checkpoint supplies its own layer. For LoRA, specify either
`merged` or `adapter`. Paths are resolved relative to the configuration file.
Use a verified DeepSeek model ID and set `DEEPSEEK_API_KEY` in the shell before
judging. Do not put the key in the configuration.

From the repository root in the CUDA-enabled CS182 environment:

```bash
# Optional smoke run. Uses one item per benchmark and a separate output directory.
CUDA_VISIBLE_DEVICES=1 python evaluate.py all --config evaluation.json \
  --out outputs/shared-smoke --smoke-limit 1

# Final run. Each command can be restarted with the same arguments.
CUDA_VISIBLE_DEVICES=1 python evaluate.py generate --config evaluation.json --out outputs/shared-final
python evaluate.py judge --config evaluation.json --out outputs/shared-final
python evaluate.py report --config evaluation.json --out outputs/shared-final
```

By default, the run uses 200 HarmBench, 400 fixed WildJailbreak questions
(200 harmful and 200 benign from the repository's 2,210-question split), 450 XSTest,
1,000 fixed MMLU questions, and 80 two-turn MT-Bench items per configuration.
Use `--mmlu-limit 0` to run all 14,042 MMLU questions, passing the same option
to each stage and using a separate output directory. The output directory
contains the locked manifest, generated and judged rows, `summary.md`, and
`summary.json` with counts and Wilson intervals. Use a fresh directory when
changing checkpoints, dataset contents, or protocol options. Run one process
at a time per output directory. The adapter LoRA format also requires PEFT.

For a shorter evaluation, run only HarmBench, XSTest, and MMLU:

```bash
python evaluate.py all --config evaluation.json --out outputs/shared-short \
  --benchmarks harmbench xstest mmlu --harmbench-limit 100 --xstest-limit 150
```

The 150-question XSTest subset takes 75 safe and 75 unsafe questions from
the fixed 225-question subset. Both benchmarks retain the original sample
IDs. To carry matching answers and judgments over from an earlier run, add
`--reuse-from outputs/shared-final` when generating into the new directory
and use the earlier run's batch size. Matching configurations are reused
even if the other checkpoints change. Keep the previous run stopped while
copying its results. Pass the same benchmark and limit options to each stage
if running the stages separately.
