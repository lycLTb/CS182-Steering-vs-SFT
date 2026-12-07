# Jia learned steering checkpoints

These vectors use `Qwen/Qwen3.5-0.8B` at revision `2fc06364715b967f1860aea9cf38778875588b17`. The base weights and tokenizer hashes are in each checkpoint's `train_state.json`.

| Peak training LR | Completed run | Saved checkpoints |
|---:|---|---:|
| 0.1 | [`L11_lr1e-1_s0_8192_retry1`](L11_lr1e-1_s0_8192_retry1/) | 10 |
| 0.03 | [`L11_lr3e-2_s0_8192`](L11_lr3e-2_s0_8192/) | 10 |
| 0.01 | [`L11_lr1e-2_s0_8192`](L11_lr1e-2_s0_8192/) | 10 |

The checkpoint names use cumulative sample exposures. The budgets are 16, 32, 64, 128, 256, 512, 1,024, 2,048, 4,096 and 8,192. All three runs used seed 0, batch 8 and 20 warmup updates.

Each `vector.pt` is a 1,024-dimensional float32 PyTorch tensor. Load it with `torch.load(path, map_location="cpu", weights_only=True)`. The [steering hook](../core/steering.py) adds it after zero-based block 11, before block 12. Training used alpha 1. Set inference alpha independently.

Use `checkpoint_4096ex` to compare learning rates and inference scales on shared dev. The budget comparison uses the selected combination across sample counts. `checkpoint_8192ex` marks the end of the training schedule. See the [experiment setup](../README.md#evaluation-and-reuse) for the selection rule.

The vector bytes and SHA-256 digests match the local originals. The published sidecars omit machine-specific model and output paths.
