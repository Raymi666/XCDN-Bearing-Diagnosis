# Paper 1 checkpoints

XCDN is the proposed model. Shared is the control that uses one latent code for all heads. Both retain the RPM adversary and use the same four outer folds. Each file stores the weights from one training run.

| Outer fold | XCDN (proposed) | Shared (control) |
|:--|:--|:--|
| 0 (reference) | `XCDN_fold0.pth` | `Shared_fold0.pth` |
| 1 | `XCDN_fold1.pth` | `Shared_fold1.pth` |
| 2 | `XCDN_fold2.pth` | `Shared_fold2.pth` |
| 3 | `XCDN_fold3.pth` | `Shared_fold3.pth` |

Before CPU inference, the loader verifies each file against [final_models.csv](../final_models.csv). See the [repository README](../README.md) for installation and reproduction instructions.
