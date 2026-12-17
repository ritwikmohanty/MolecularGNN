# Experiment log

Everything tried, in order, with what it gave. Each entry says what was expected,
what happened, and what was concluded. Negative results are kept because the
question "did you try X?" deserves a table rather than a recollection.

Every number traces to a run record in `runs/` or to a grid script in this
directory. Nothing here is typed from memory.

---

## Summary

| # | Change | Expected | Result | Kept? |
|---|---|---|---|---|
| 0 | Fix label masking, units, checkpointing | correctness | all four fixed, with regression tests | yes |
| 1 | Benchmark, 4 models x 3 datasets x 3 seeds | a ranking | GAT wins ESOL and Tox21, GCN wins BBBP, ours wins nothing | yes |
| 2 | Regularisation grid (dropout, weight decay, DropEdge, width) | close the val/test gap | every variant worse; baseline wins on validation | knobs kept, defaults unchanged |
| 3 | RDKit descriptors, proposed model only | help solubility | ESOL 1.089 to 0.830 (-24%) | superseded by #4 |
| 4 | RDKit descriptors, **all four models** | fair comparison | every model gains 0.26 to 0.34 RMSE; ours still last | yes |

**The headline.** The largest effect measured in this repository came from ten
input features, not from any architectural choice. The proposed architecture is
last on ESOL with descriptors and without them.

---

## 0. Correctness fixes (before any benchmarking)

Benchmarking a pipeline with these bugs in it would have produced numbers that
looked fine and meant nothing.

| Bug | Impact | Test that now covers it |
|---|---|---|
| Label weights `w` discarded; unmeasured Tox21 labels trained as negatives. The existing mask tested `~isnan(y)`, but DeepChem never emits NaN, so it was a no-op. | 15.4% of train and 23.9% of test label slots | `test_masked_loss_*` |
| Regression RMSE computed on DeepChem's z-scored targets but labelled "log mol/L". ESOL targets are mean -2.867, std 2.067. | error understated ~2x | `test_rmse_is_reported_in_original_units` |
| Checkpoint saved the last epoch, not the best. | reported model was not the selected model | `test_best_epoch_is_restored` |
| Test split loaded and never scored. | everything reported was validation | run records carry `test_metric` |
| Bond importance hardcoded to `0.5`. | explanation panel showed a constant | `test_bond_importance_is_not_constant` |
| Morphine's SMILES was invalid; RDKit returned `None`. | that example returned HTTP 400 | `test_example_smiles_are_valid` |

---

## 1. Benchmark (the baseline everything else is measured against)

Scaffold split, three seeds, one untuned configuration shared by all four
models. Full table and per-seed values in `RESULTS.md`.

| Model | ESOL RMSE ↓ | BBBP AUC ↑ | Tox21 AUC ↑ |
|---|---|---|---|
| GCN | 1.118 ± 0.026 | **0.736 ± 0.012** | 0.719 ± 0.007 |
| GAT | **1.052 ± 0.016** | 0.671 ± 0.026 | **0.743 ± 0.003** |
| MPNN | 1.072 ± 0.037 | 0.723 ± 0.010 | 0.729 ± 0.004 |
| EdgeAwareAttentiveGNN (ours) | 1.089 ± 0.020 | 0.675 ± 0.023 | 0.733 ± 0.007 |

**Conclusion.** No architecture wins everywhere and the proposed one wins
nowhere. The ranking flips between datasets hard enough that GAT is best on two
and last on the third. On BBBP the two attention models (ours, GAT) sit about
0.05 AUC below the two non-attention models, which is several times the seed
spread.

**Caveat that applies to every row.** The ± is seed variance on a *single*
scaffold split. It says nothing about split variance, so a 0.01 gap is noise.

---

## 2. Regularisation. Hypothesis wrong.

Full tables in `REGULARISATION.md`; reproduce with `regularisation_grid.py`.

**Why it looked right.** The proposed model had the largest validation/test gap
of the four on every dataset and peaked earliest: epoch 12 of 150 on BBBP,
against GCN's 86, with 245k parameters against GCN's 51k. That is what
overfitting looks like.

**What was tried.** Eight configurations across dropout (0.1 to 0.5), weight
decay (1e-5 to 1e-3), DropEdge (0 to 0.2) and width (128, 64). Three seeds.
Selected on validation; test recorded but never used to choose.

**Result: nothing helped.** The untuned baseline won on validation on both ESOL
and BBBP.

| ESOL config | Val | Test | Gap |
|---|---|---|---|
| **baseline** | **0.958** | **1.089** | 0.131 |
| dropout 0.3 + wd 1e-3, width 64 | 1.381 | 1.389 | **0.008** |

That row is the whole lesson. It shrank the gap from 0.131 to 0.008, which is
what the hypothesis asked for, and test RMSE rose from 1.089 to 1.389. The gap
closed because training, validation and test all became equally bad.

**Conclusions.**

- **Gap was the wrong objective.** It is a diagnostic, not a metric.
- **BBBP's gap belongs to the split.** All four architectures show 0.22 to 0.28
  there, GCN at 51k parameters included. A gap that survives a 5x change in
  capacity is scaffold distribution shift: the validation scaffolds are easier
  than the test scaffolds. No regularisation reaches that.
- **These datasets are too small to starve.** ESOL trains on 901 molecules and
  already stops at epoch 23. Dropout plus weight decay cut that to 10, and
  adding DropEdge to 2.

**A flaw found mid-experiment.** The first grid built each model *before*
seeding, so weight initialisation drifted between configurations and the grid's
baseline did not match the logged benchmark run. After moving `set_seed` ahead
of construction, the baseline reproduced the logged run exactly (ESOL 1.0887 at
epoch 23, BBBP 0.6745 at epoch 12). Both grids were re-run; only the seeded
numbers are reported.

**Kept anyway.** `--dropout`, `--head-dropout`, `--weight-decay`, `--drop-edge`,
`--hidden` and `--tag` are now CLI flags recorded in every run's config block.
Defaults are unchanged, so the benchmark above still describes the shipped
configuration.

---

## 3. Descriptors, proposed model only. Promising, and misleading.

Ten RDKit descriptors (MolWt, MolLogP, TPSA, NumHDonors, NumHAcceptors,
NumRotatableBonds, RingCount, NumAromaticRings, FractionCSP3, HeavyAtomCount),
z-scored on **training-split statistics only**, concatenated to the pooled graph
vector before the head. Cost: 1,280 parameters.

| Arm | Val | Test | Per seed |
|---|---|---|---|
| graph only | 0.958 | 1.089 ± 0.020 | 1.111, 1.082, 1.073 |
| + descriptors | 0.894 | **0.830 ± 0.058** | 0.882, 0.768, 0.839 |

A 24% reduction in RMSE, several times the seed spread. The graph-only arm
reproduces the logged benchmark exactly, so the comparison is clean.

On BBBP the same change gave 0.675 to 0.691, inside the noise.

**Why this entry is marked misleading.** It changes one model and leaves the
baselines alone. Read on its own it invites the conclusion that the proposed
architecture is now competitive. Experiment 4 is why that conclusion is wrong,
and it is the same mistake the original fabricated README made in a different
form: a comparison that is not like-for-like.

---

## 4. Descriptors, all four models. The fair version.

Same descriptors, same splits, same seeds, applied to every architecture.

| Model | graph only | + descriptors | Change |
|---|---|---|---|
| GCN | 1.118 ± 0.026 | **0.777 ± 0.021** | **-0.341** |
| GAT | 1.052 ± 0.016 | 0.784 ± 0.010 | -0.268 |
| MPNN | 1.072 ± 0.037 | 0.799 ± 0.016 | -0.273 |
| EdgeAwareAttentiveGNN (ours) | 1.089 ± 0.020 | 0.830 ± 0.058 | -0.259 |

**Conclusions.**

- **Representation beat architecture by about five to one.** The smallest
  descriptor gain (0.259, ours) is roughly four times the largest gap between any
  two architectures on the graph-only rows (0.066, GAT to GCN).
- **The ranking reshuffled, and not in our favour.** GCN goes from last without
  descriptors to first with them, while the proposed model goes from third to
  last. Adding features did not make it competitive; it lifted everything, and
  it lifted the simplest model most.
- **GCN gained the most.** The simplest model had the most to gain from being
  handed information it could not compute, which is consistent with the gain
  coming from the features rather than from any interaction with the
  architecture.
- **Our model also has the widest spread** with descriptors (± 0.058 against
  GCN's ± 0.021), so it is the least stable of the four under this change.

**Why descriptors work here specifically.** Delaney's original ESOL model was
linear regression over about four descriptors of this kind. logP is an additive
atom-contribution model (Crippen), which a three-layer network with mean pooling
approximates only loosely from one-hot atom types.

**Correctness note.** `smiles_to_graph` attaches descriptors in natural units
and the dataset layer normalises them, so a served checkpoint would otherwise
see a molecular weight of 194 where it was trained on a z-score near zero.
Checkpoints carry the training-split statistics and the API applies them;
`test_api_normalises_descriptors_with_checkpoint_statistics` covers it.

---

## Provenance note: ESOL seed 0 was retrained, and reproduced

On 2026-12-15 a 3-epoch smoke run of `train_all.py --model proposed --dataset esol
--seeds 0` overwrote both the run log and the checkpoint for that cell. The published
tables, generated earlier the same day, kept the original value (1.111) while the log on
disk read 1.3448. So for two days the benchmark did not trace to its own logs, and the
API served a 3-epoch checkpoint for proposed/ESOL.

A first retrain, on PyTorch 2.8.0, gave 1.1541 and moved the cell to 1.103 +/- 0.044.
That build was wrong: the other 47 runs were logged on 2.15.0, and 2.8.0 had been pinned
only to dodge an incompatibility with a 2.16.0 nightly, which PyPI's 2.15.0 does not
have. Retrained again on 2.15.0, the seed came back at **1.1109** against the originally
published 1.111, reproducing the run to four significant figures. All 48 runs are now on
one build and the published cell stands at 1.089 +/- 0.020.

Two things this is evidence for, and one it is not. It shows the pipeline is
seed-deterministic on a fixed build: same seed, same config, same number. It shows the
generated tables caught a drift that a hand-maintained table would have hidden, since
the disagreement was only visible by comparing `RESULTS.md` against `runs/`. It is not
evidence of determinism *across* PyTorch builds, where the same seed moved by 0.043
(1.1109 to 1.1541), which is twice this cell's seed spread. `aggregate_results.py` now
flags any cell whose seeds span more than one PyTorch build.

---

## Not measured

Stated so nobody assumes otherwise.

- **Descriptors on BBBP and Tox21 for the baselines.** Only ESOL has the
  four-model descriptor comparison. The proposed-model-only BBBP ablation
  (0.675 to 0.691) is in experiment 3 and is inside the noise.
- **HIV.** Supported by the same code path; ~41k molecules, which wants a GPU.
- **Multiple scaffold splits.** Every ± here is seed variance on one split.
- **Per-model hyperparameter search.** All models share one untuned config.
- **Pretraining.** The established lever for scaffold-split generalisation, and
  the obvious next experiment.

---

## What to do next, in order

1. **Several scaffold splits.** Until this is done, no gap under ~0.03 in any
   table here is meaningful, including the descriptor ranking.
2. **Descriptors on BBBP and Tox21 for all four models**, to see whether the
   ESOL effect is solubility-specific. The BBBP ablation suggests it is.
3. **Softmax-normalise the edge gate** across each neighbourhood instead of a
   per-edge sigmoid with sum aggregation, so attention competes and aggregation
   stops scaling with degree.
4. **Per-model hyperparameter search** on validation.
5. **Self-supervised pretraining** on ZINC or ChEMBL.
