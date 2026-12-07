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
