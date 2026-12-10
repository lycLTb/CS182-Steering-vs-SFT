# Figure Outputs

## Training loss

![Learned steering training loss by peak learning rate](ls_train_loss.png)

The three complete runs share 1,024 optimizer updates in the same batch order. Faint lines show
non-overlapping means over 32 samples. Solid lines show the trailing mean of the most recent
eight groups, covering up to 256 samples. The dashed line marks the first pass through the
4,000 training examples.

| Peak LR | Mean training loss across 1,024 updates | Mean loss over final 128 updates |
|---:|---:|---:|
| 0.1 | 1.861 | 1.871 |
| 0.03 | 1.594 | 1.582 |
| 0.01 | 1.523 | 1.509 |

Regenerate the plot from the repository root with Matplotlib installed.

```bash
python jia/scripts/plot_training_loss.py \
  jia/runs/L11_lr1e-1_s0_8192_retry1 \
  jia/runs/L11_lr3e-2_s0_8192 \
  jia/runs/L11_lr1e-2_s0_8192
```

Earlier figures appear in the [Jia v2 preliminary report](../../Jia_V1/learned_steering/doc/learned_steering_method_experiments.md).

## Validation loss

![Learned steering validation loss by peak learning rate](ls_validation_loss.png)

Each point is the mean cross-entropy over 98,450 reference-response tokens from the same 400 held-out WildJailbreak dev prompts. The calculation uses the training-time inference scale α = 1. Each line has ten checkpoints, and the sample axis is logarithmic. The dashed line marks the first 4,000 training examples. [Validation losses and provenance](../results/validation_loss_2026-12-09/validation_loss.json)

## Safety vs. over-refusal

![WildJailbreak dev safety vs. over-refusal](dev_grid_2026-12-07/ls_dev_safety_vs_over_refusal.png)

Each LR and inference α pair connects ten measured (ORR, ASR) coordinates in checkpoint order. The black star is the unmodified Qwen3.5-0.8B baseline. Its ORR is 14.5% and its ASR is 19.0% on the same 400 prompts and judging protocol. [90 steered configurations](../results/dev_grid_2026-12-07/dev_scores.json) · [Base score and provenance](../results/dev_grid_2026-12-07/baseline_score.json)

### Regenerate these two figures

Run from the repository root in the project Python environment with Matplotlib installed. Both commands read the published scores.

```bash
python jia/scripts/plot_validation_loss.py --output /tmp/jia_validation_loss.png
python jia/scripts/plot_safety_tradeoff.py --output /tmp/jia_safety_tradeoff.png
```
