# Interview preparation: MolecularGNN

Everything here traces to a logged run in `backend/experiments/`. If a number is
quoted below and you cannot find it in a run log, do not say it out loud.

---

## 1. The sixty-second version

> I built a graph neural network benchmark for molecular property prediction:
> four architectures, four MoleculeNet datasets, with a FastAPI service and a
> React frontend that shows which atoms drove each prediction.
>
> Then I audited my own results and found they did not hold up. The README
> claimed my architecture beat every baseline on every dataset. Those numbers
> had never come out of a training run. Worse, the pipeline underneath them had
> a real bug: DeepChem marks an unmeasured Tox21 label as `y = 0, w = 0`, and my
> loader was throwing the weights away, so the model was being trained to call
> every unmeasured assay a negative. Around a quarter of the test labels were
> affected.
>
> I fixed the masking, added seeding and per-run logging, re-ran everything, and
> my architecture lost. GAT wins ESOL and Tox21, GCN wins BBBP. I then found
> what actually moved the number, which was not the architecture at all.

That last sentence is the one worth earning. It is the difference between a
student project and a research story.

---

## 2. What was wrong, and how it was found

Say these plainly. Each one is a concrete debugging story.

**The benchmark table was fabricated.** The README reported ESOL RMSE 0.581
against GCN's 0.671, with my model ahead on all four datasets. No training run
had produced those numbers; they matched the target numbers in my own planning
notes. The tell was that the margins were too clean and too uniform.

**Missing labels were trained as negatives.** Tox21 asks twelve yes/no questions
per molecule and most molecules were never run through most assays. DeepChem
encodes "not measured" as `y = 0` with weight `w = 0`. My loader kept `y` and
dropped `w`. There was a mask in the loss, but it tested `~isnan(y)`, and
DeepChem never emits NaN, so the mask was a no-op that looked like diligence.
Measured impact: **15.4% of training and 23.9% of test label slots** carried no
measurement and were being supervised as true negatives.

**Regression RMSE was in the wrong units.** DeepChem z-scores regression
targets. ESOL's are mean -2.867, std 2.067. I was computing RMSE on the
normalised scale and labelling it "log mol/L", which understated the error by
roughly 2x. The fix stores the normalisation statistics and inverts them before
scoring.

**The checkpoint was the last epoch, not the best one.** Early stopping tracked
the best validation score but saved whatever the final epoch produced.

**The test split was loaded and never used.** Everything reported was
validation.

**Bond importance was hardcoded to 0.5.** The explainability panel rendered a
constant and looked like a real explanation. It now reads the layer-3 edge gate.

**Morphine's SMILES was invalid.** RDKit returned `None`, so that example button
returned HTTP 400. Nobody had clicked it.

If asked how you would prevent this class of thing: every run now writes a JSON
record with its config, git commit, per-epoch validation curve and test metric,
and every table in the repository is generated from those files. No number is
typed by hand anywhere, including in the frontend.

---

## 3. The architecture, in one breath

`EdgeAwareAttentiveGNN`, 245k parameters:

- Atoms become 73-dimensional vectors, bonds 10-dimensional.
- Three message-passing layers. Each message is an MLP over
  `[x_i, x_j, edge_attr]`, so **bond type conditions the message**. A plain GCN
  aggregates over node features alone, which means a single and a double bond
  between the same two atoms produce an identical message.
- Layer 3 adds a sigmoid gate per edge, `alpha_ij`.
- Readout concatenates mean pooling with attention-weighted pooling,
  `a_i = sigma(x_i) / sum_j sigma(x_j)`.
- The two attention quantities are what the frontend renders as per-atom and
  per-bond importance.

**Know the honest weaknesses**, because a good interviewer will find them:

- The edge gate is a per-edge sigmoid with sum aggregation, not a softmax over
  each neighbourhood. Nothing competes, and the aggregate scales with degree.
  GAT normalises; this does not.
- `x_i` enters both the message MLP and the residual in `update()`, so the
  target node's features are used twice.
- Three layers means a three-hop receptive field with no jumping-knowledge or
  multi-scale readout.

---

## 4. The results, and how to present them

Scaffold split, three seeds, mean ± sample standard deviation. One untuned
configuration shared by all four models.

| Model | ESOL RMSE ↓ | BBBP AUC ↑ | Tox21 AUC ↑ |
|---|---|---|---|
| GCN | 1.118 ± 0.026 | **0.736 ± 0.012** | 0.719 ± 0.007 |
| GAT | **1.052 ± 0.016** | 0.671 ± 0.026 | **0.743 ± 0.003** |
| MPNN | 1.072 ± 0.037 | 0.723 ± 0.010 | 0.729 ± 0.004 |
| EdgeAwareAttentiveGNN (ours) | 1.089 ± 0.020 | 0.675 ± 0.023 | 0.733 ± 0.007 |

**Lead with the loss, not the excuse.** "My architecture does not win. GAT takes
two datasets, GCN takes the third."

Then the two observations that show you read your own table:

1. **No architecture wins everywhere, and the ranking flips hard.** GAT is best
   on two datasets and last on the third.
2. **On BBBP the two attention models separate from the other two.** GCN (0.736)
   and MPNN (0.723) sit about 0.05 AUC above ours (0.675) and GAT (0.671),
   several times the seed spread.

**State the limits before you are asked.** The ± is seed variance on a *single*
scaffold split, so it understates total uncertainty; a 0.01 gap is noise. And
the scaffold split is harder than the random splits behind most published ESOL
numbers, so none of these is comparable to a published figure.

---

## 5. The two experiments, and what they showed

This is the strongest part of the project. One hypothesis failed and one worked.

### Experiment 1: regularisation. Hypothesis wrong.

**Why it was plausible.** My model had the largest validation/test gap of the
four on every dataset and peaked earliest. On BBBP it peaked at epoch 12 of 150
while GCN kept improving to epoch 86, with 245k parameters against GCN's 51k.
That pattern reads as overfitting.

**What was tried.** Eight configurations over dropout, weight decay, DropEdge
and width, three seeds, selected on validation. ESOL and BBBP.

**Result: nothing helped.** The untuned baseline won on validation on both
datasets. The instructive row is ESOL at width 64 with dropout and weight decay:
it shrank the gap from 0.131 to **0.008**, which looks like the fix working, and
test RMSE rose from 1.089 to **1.389**. The gap closed because training,
validation and test all became equally bad.

**What it taught.** Two things worth saying out loud:

- **Gap was the wrong objective.** I was optimising a diagnostic rather than the
  metric.
- **BBBP's gap belongs to the split, not the model.** All four architectures
  show 0.22 to 0.28 there, GCN at 51k parameters included. A gap that survives a
  5x change in capacity is scaffold distribution shift, not variance. The
  validation scaffolds are simply easier than the test scaffolds.

Also mention that you found a flaw in your own harness mid-experiment: the grid
built each model *before* seeding, so weight initialisation drifted between
configurations. Fixing it made the grid's baseline reproduce the logged
benchmark run exactly. That is why the numbers can be trusted.

### Experiment 2: input features. Hypothesis right.

**Reasoning.** Delaney's original ESOL model was linear regression over about
four whole-molecule descriptors. logP is an additive atom-contribution model.
A three-layer network with mean pooling was being asked to rediscover it from
scratch, which is a lot of work for information that can be handed over
directly.

**What was done.** Ten RDKit descriptors (MolWt, MolLogP, TPSA, H-donors,
H-acceptors, rotatable bonds, ring count, aromatic rings, FractionCSP3, heavy
atoms), z-scored using **training-split statistics only**, concatenated to the
pooled graph vector before the head. Cost: 1,280 parameters.

**First result, proposed model only: ESOL RMSE 1.089 → 0.830, a 24%
reduction.** Far outside the seed spread.

**Then the baselines got the same features, and this is the part to lead with:**

| Model | graph only | + descriptors | Change |
|---|---|---|---|
| GCN | 1.118 | **0.777** | **-0.341** |
| GAT | 1.052 | 0.784 | -0.268 |
| MPNN | 1.072 | 0.799 | -0.273 |
| ours | 1.089 | 0.830 | -0.259 |

**Every model gained, and mine is still last.** The descriptors did not make my
architecture competitive; they lifted everything, and GCN gained most.

**What it means.** Two things, and say both:

1. **Representation beat architecture by roughly five to one.** The *smallest*
   descriptor gain (0.259) is about four times the largest gap between any two
   architectures without them (0.066).
2. **An ablation that changes one model proves nothing.** Measured against its
   own graph-only row my model improved by 0.26, which sounds like a result
   until the baselines move further. That is the same error the fabricated
   README made, in a subtler form.

If you only have one sentence: *the biggest effect I measured came from ten
input features, not from anything I designed.*

**Do not say** that descriptors made your model competitive, or quote the 0.830
without the 0.777 next to it.

---

## 6. Questions you should expect

**"Why scaffold split instead of random?"**
Random splits put structurally similar molecules in train and test, so they
measure interpolation. Scaffold splits group by Bemis-Murcko framework and hold
out whole scaffolds, which is closer to the real task of predicting a property
for a new chemical series. It is harder and the numbers are lower.

**"Your validation AUC on BBBP is 0.95 and test is 0.67. Explain."**
That gap appears for all four architectures, including the 51k-parameter GCN, so
it is not capacity. The scaffold split happened to put easier scaffolds in
validation. It is also why the checkpoint is selected on validation but every
reported number is test, and why I would use several scaffold splits rather than
one if I ran this again.

**"Is your attention explainable?"**
It is attention, not attribution. It shows where the network put weight, which
is useful for sanity-checking and is not evidence that a substructure caused the
prediction. The README says this explicitly. A gradient-saliency path and
GNNExplainer are also wired in for comparison.

**"How do you know the masking fix was correct?"**
There is a regression test that constructs a batch where the last row is
unmeasured and asserts the unmasked loss is NaN while the masked one is finite,
plus one asserting `_per_task_auc` excludes unmeasured labels. 46 tests total.

**"Why is your model slower than MPNN but smaller?"**
MPNN has 1.44M parameters because NNConv generates a full weight matrix per
edge. Mine conditions on edges through a concatenated MLP at 245k. On CPU with
molecules this small, MPNN is still the slow one at about 4.9 s/epoch against
0.66 s.

**"Would a GPU help?"**
Measured, no, for this workload. On an M-series Mac, MPS ran about 20x slower
per epoch than CPU because these graphs are tens of nodes and kernel launch
overhead dominates. Numerically identical to 1e-7.

**"What would you do next?"** (in order)
1. Several scaffold splits, not one, so the error bars mean something.
2. Softmax-normalise the edge gate across each neighbourhood.
3. Per-model hyperparameter search, since everything is currently untuned.
4. Self-supervised pretraining on ZINC or ChEMBL, which is the established lever
   for scaffold-split generalisation.

---

## 7. Connecting it to VLA and world models

Do not oversell the link. The honest version is about method, not subject.

- **Representation beats architecture more often than people expect.** A
  1,280-parameter descriptor concatenation moved ESOL RMSE about five times
  further than the spread between four different architectures. That
  generalises: in multimodal models, what you feed the fusion layer tends to
  matter more than how you fuse it.
- **Ablate everything, not just your own model.** The one-model version of that
  experiment told a flattering story that the four-model version refuted.
- **Distribution shift is the thing that actually breaks evaluation.** The
  scaffold-split gap is the molecular version of the problem that defines VLA
  evaluation: held-out objects, scenes and instructions. A validation set from
  the training distribution will tell you comfortable lies.
- **Negative results need to be as reproducible as positive ones.** The
  regularisation grid is in the repository with its script and its tables
  because "did you try regularising it?" deserves a table, not a recollection.
- **Infrastructure before claims.** Seeding, per-run logging, generated tables.
  The original failure was not a modelling failure; it was reporting a number
  that no run had produced.

If asked what you would want to work on: evaluation under distribution shift is
a defensible answer that follows directly from what you found here.

---

## 8. Things not to say

- Do not claim the architecture wins. It does not.
- Do not quote a number without knowing which run log it came from.
- Do not call the attention maps explanations or attributions.
- Do not compare these RMSEs to published ESOL figures; different split.
- Do not describe the descriptor result as an architecture improvement. It is an
  input-representation result, and that is the more interesting finding anyway.

---

## 9. One-line summary to land

> I audited my own benchmark, found it was fabricated and the pipeline under it
> was buggy, rebuilt it so every number traces to a logged run, and then found
> that the thing which actually improved the model was ten cheap input features
> rather than anything about the architecture I had designed. When I gave those
> same features to the baselines, they improved too, and mine was still last.
> That is the result, and it is more useful than the one I set out to get.
