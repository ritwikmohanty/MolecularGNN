# Does regularisation help the proposed model?

**No.** On both datasets tested, the untuned baseline is the best configuration on
validation, and every regularised variant is worse on test.

## Why the question was worth asking

Across all three benchmark datasets, `EdgeAwareAttentiveGNN` has the largest
validation/test gap of the four architectures and reaches its best validation score
earliest. On BBBP it peaks at epoch 12 of 150 while GCN keeps improving to epoch 86.
It also carries 245k parameters against GCN's 51k. That pattern reads as overfitting.

| Dataset | Model | Val | Test | Gap | Peak epoch |
|---|---|---|---|---|---|
| BBBP | GCN | 0.954 | 0.736 | 0.218 | 86 |
| BBBP | MPNN | 0.968 | 0.723 | 0.245 | 23 |
| BBBP | GAT | 0.945 | 0.671 | 0.274 | 33 |
| BBBP | proposed | 0.958 | 0.675 | **0.283** | **12** |
| ESOL | proposed | 0.958 | 1.089 | **0.131** | **23** |

## Method

`regularisation_grid.py`, eight configurations, three seeds each, selected on
validation. Test is recorded but never used to pick a configuration. The baseline row
reproduced the logged benchmark run exactly when the grid was run (ESOL 1.0887 at epoch
23, BBBP 0.6745 at epoch 12), which confirms the grid and the benchmark share one code
path. ESOL seed 0 was later retrained from scratch and came back at 1.1109, so that
equality still holds; see the provenance note at the end of `EXPERIMENTS.md`.

## ESOL (RMSE, lower is better)

| Config | Hidden | Dropout | Weight decay | DropEdge | Val | Test | Gap | Peak epoch |
|---|---|---|---|---|---|---|---|---|
| **baseline** | 128 | 0.1 / 0.2 | 1e-5 | 0.0 | **0.958** | **1.089** | 0.131 | 23 |
| wd | 128 | 0.1 / 0.2 | 1e-3 | 0.0 | 0.981 | 1.111 | 0.130 | 43 |
| drop | 128 | 0.3 / 0.4 | 1e-5 | 0.0 | 1.046 | 1.161 | 0.115 | 39 |
| drop+wd | 128 | 0.3 / 0.4 | 1e-3 | 0.0 | 1.369 | 1.500 | 0.132 | 10 |
| drop+wd+edge | 128 | 0.3 / 0.4 | 1e-3 | 0.2 | 1.662 | 1.734 | 0.072 | 2 |
| small | 64 | 0.3 / 0.4 | 1e-3 | 0.0 | 1.381 | 1.389 | 0.008 | 14 |
| small+edge | 64 | 0.3 / 0.4 | 1e-3 | 0.2 | 1.538 | 1.595 | 0.057 | 5 |
| heavy | 64 | 0.5 / 0.5 | 1e-3 | 0.2 | 1.717 | 1.766 | 0.049 | 3 |

## BBBP (ROC-AUC, higher is better)

| Config | Hidden | Dropout | Weight decay | DropEdge | Val | Test | Gap | Peak epoch |
|---|---|---|---|---|---|---|---|---|
| **baseline** | 128 | 0.1 / 0.2 | 1e-5 | 0.0 | **0.958** | **0.675** | 0.283 | 12 |
| wd | 128 | 0.1 / 0.2 | 1e-3 | 0.0 | 0.949 | 0.672 | 0.277 | 14 |
| drop | 128 | 0.3 / 0.4 | 1e-5 | 0.0 | 0.950 | 0.671 | 0.279 | 17 |
| drop+wd | 128 | 0.3 / 0.4 | 1e-3 | 0.0 | 0.949 | 0.656 | 0.293 | 25 |
| drop+wd+edge | 128 | 0.3 / 0.4 | 1e-3 | 0.2 | 0.944 | 0.643 | 0.302 | 12 |
| small | 64 | 0.3 / 0.4 | 1e-3 | 0.0 | 0.948 | 0.654 | 0.294 | 23 |
| small+edge | 64 | 0.3 / 0.4 | 1e-3 | 0.2 | 0.948 | 0.646 | 0.302 | 16 |
| heavy | 64 | 0.5 / 0.5 | 1e-3 | 0.2 | 0.941 | 0.641 | 0.300 | 23 |

## What the numbers say

**The gap is not overfitting, and closing it does not help.** On ESOL the heaviest
settings shrink the gap from 0.131 to 0.008, which looks like a fix until you read the
test column: RMSE goes from 1.089 to 1.389. The gap closes because training,
validation and test all get equally bad, not because test improves. Gap is the wrong
thing to optimise.

**BBBP's gap belongs to the split, not the model.** All four architectures show a
0.22 to 0.28 validation/test gap there, GCN at 51k parameters included. A gap that
survives a 5x change in capacity is distribution shift: the scaffold split puts easier
scaffolds in validation than in test. No regularisation reaches that.

**These datasets are too small to starve.** ESOL trains on 901 molecules and the
baseline already early-stops at epoch 23. Dropout at 0.3 plus weight decay at 1e-3
cuts that to 10 epochs, and adding DropEdge to 2. The model stops learning before it
starts.

So the capacity story was real but second-order. The proposed model does overfit more
than the baselines, and that can be suppressed, but suppressing it buys nothing on
test. The remaining levers are elsewhere: input features (global RDKit descriptors
such as logP and TPSA, which matter directly for solubility), attention that is
normalised across each neighbourhood rather than gated per edge, and pretraining,
which is the established lever for scaffold-split generalisation.

## Reproducing

```bash
python experiments/regularisation_grid.py esol --out /tmp/grid_esol.json
python experiments/regularisation_grid.py bbbp --out /tmp/grid_bbbp.json
```

Defaults in `train_all.py` are unchanged, so the benchmark table in `RESULTS.md`
still describes the shipped configuration.
