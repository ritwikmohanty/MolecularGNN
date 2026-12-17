# MolecularGNN

Predict molecular properties (solubility, toxicity, blood-brain barrier permeability) directly from chemical structure with graph neural networks.

A molecule is a graph: atoms are nodes, bonds are edges. This repository treats it as one, end to end. It contains a **benchmark harness** that trains four GNN architectures across MoleculeNet datasets with seeded, logged runs, and a **web application** that serves those models and shows which atoms drove each prediction.

![Python](https://img.shields.io/badge/Python-3.12-3776ab) ![PyTorch](https://img.shields.io/badge/PyTorch-Geometric-ee4c2c) ![Stack](https://img.shields.io/badge/Stack-FastAPI%20%2B%20React-0ea5e9) ![Tests](https://img.shields.io/badge/tests-46%20passing-22c55e)

![The MolecularGNN web app](docs/figures/app-home.jpg)

---

## Contents

- [Quick start](#quick-start)
- [How a molecule becomes a graph](#how-a-molecule-becomes-a-graph)
- [The model](#the-model)
- [Explainability](#explainability)
- [Results](#results)
- [Experimental protocol](#experimental-protocol)
- [Sparse multi-task labels](#sparse-multi-task-labels)
- [System overview](#system-overview)
- [Installation](#installation)
- [Deployment](#deployment)
- [Training](#training)
- [Testing](#testing)
- [API reference](#api-reference)
- [Project structure](#project-structure)
- [Datasets](#datasets)
- [Limitations](#limitations)
- [References](#references)

---

## Quick start

`make help` lists every task. The commands below are the long form; `make` targets assume
an activated virtualenv, or pass your interpreter explicitly: `make PY=.venv/bin/python test`.

```bash
# 1. Backend
cd backend
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install torch-geometric
pip install --upgrade --pre deepchem
```

```bash
# 2. Train one model so the API has something to serve (about a minute on CPU)
python train_all.py --model proposed --dataset esol --seeds 0

# 3. Serve it
uvicorn api:app --reload --port 8000
```

```bash
# 4. Frontend, in a second terminal
cd frontend
npm install
npm run dev
```

Open <http://localhost:5173>. The Playground takes a SMILES string, draws the molecule and returns the selected model's prediction:

![The Playground](docs/figures/app-structure.jpg)

Without a checkpoint the API still runs and returns clearly-labelled placeholder values so the interface stays explorable; with one, it returns real predictions.

---

## How a molecule becomes a graph

A SMILES string such as `Cn1cnc2c1c(=O)n(C)c(=O)n2C` (caffeine) is parsed by RDKit into atoms and bonds, then featurised into tensors.

**Why a graph rather than a fingerprint.** A Morgan fingerprint hashes substructures into a fixed bit vector: fast, but the hashing is lossy and the representation is frozen before the model sees it. A graph keeps the molecule's actual topology and lets the network *learn* which substructures matter for the property at hand. The cost is that the model has to learn chemistry a fingerprint encodes by construction, which is exactly why benchmarking against simpler baselines is worth doing.

Each atom becomes a **73-dimensional** vector; each bond a **10-dimensional** one.

| Atom feature | Encoding | Dims |
|---|---|---|
| Atomic symbol | one-hot (43 elements + other) | 44 |
| Degree (0-10) | one-hot + other | 12 |
| Formal charge | scalar | 1 |
| Hydrogen count (0-4) | one-hot + other | 6 |
| In ring | binary | 1 |
| Is aromatic | binary | 1 |
| Hybridisation (SP…SP3D2) | one-hot | 5 |
| Chirality | one-hot | 3 |
| **Total** | | **73** |

| Bond feature | Encoding | Dims |
|---|---|---|
| Bond type (single/double/triple/aromatic) | one-hot | 4 |
| Is conjugated | binary | 1 |
| Is in ring | binary | 1 |
| Stereo (none/any/Z/E) | one-hot | 4 |
| **Total** | | **10** |

Two details that matter downstream:

- **Edges are stored in both directions.** Message passing is directional, so bond *k* becomes edges `2k` and `2k+1` carrying identical features. They are *interleaved*, not two contiguous halves, so anything that collapses directed edges back to bonds has to pair them that way.
- **Hydrogens stay implicit.** They are counted as an atom feature rather than added as nodes, which keeps graphs roughly half the size at no measured cost.

---

## The model

**EdgeAwareAttentiveGNN** makes two changes to a standard message-passing network. Both concern information that ordinary graph convolutions throw away.

![Model architecture](docs/figures/architecture.svg)

### 1. Bond features condition every message

A plain GCN aggregates neighbours using node features alone, so a single bond and a double bond between the same two atoms produce an identical message. Here the bond vector is concatenated into the message itself:

```
msg(i,j) = MLP([ x_i ‖ x_j ‖ e_ij ])
x_i      ← LayerNorm( x_i + Linear( Σ_j msg(i,j) ) )
```

Bond features re-enter at **every** hop rather than being folded in once, so aromaticity and conjugation keep shaping the representation as the receptive field grows.

The third layer adds a gate, letting the network down-weight bonds that are uninformative for the current task:

```
α_ij = sigmoid( Linear([ x_i ‖ e_ij ]) )
x_i  ← LayerNorm( x_i + Linear( Σ_j α_ij · msg(i,j) ) )
```

### 2. The readout keeps two views

Global mean pooling treats every atom as equally important, which is wrong for properties driven by a single functional group. Pure attention pooling has the opposite failure: it can collapse onto two atoms and lose the molecule's bulk character. The readout concatenates both:

```
mean_pool = (1/N) Σ x_i                   → [B, 128]
a_i       = σ(w·x_i) / Σ_j σ(w·x_j)       (weights sum to 1 per molecule)
att_pool  = Σ a_i · x_i                   → [B, 128]
graph     = concat(mean_pool, att_pool)   → [B, 256]
```

Attention weights are normalised *within each molecule*, so a 40-atom and a 6-atom molecule both yield weights summing to one.

### Baselines

| Model | Bond features | Readout | Params (1 task) |
|---|---|---|---|
| **GCN** (Kipf & Welling) | ignored | mean | ~0.05 M |
| **GAT** (Veličković et al.) | ignored | mean | ~0.05 M |
| **MPNN** (Gilmer et al., `NNConv`) | edge network → weight matrix | mean | ~1.44 M |
| **EdgeAwareAttentiveGNN** | concatenated into each message | mean + attention | ~0.25 M |

All four share the same featurisation, split, optimiser and untuned hyperparameters, so differences trace to architecture rather than to tuning effort.

---

## Explainability

Two importance signals accompany every prediction:

- **Per-atom:** the readout's attention weight `a_i`, already computed in the forward pass.
- **Per-bond:** layer 3's edge gate `α_ij`, recomputed on the same inputs the layer saw, then averaged over each bond's two directions.

Baselines have no edge gate, so they fall back to gradient saliency (`|∂output/∂x_i|` summed over features) for atoms.

Toggle **Importance** in the interface to colour atoms by score:

![Atom importance view](docs/figures/app-importance.jpg)

These are attention weights, not causal attributions. They show where the network put mass. That is useful for sanity-checking, and it is not the same as proving a substructure caused the prediction.

---

## Results

<!-- RESULTS:START -->
| Model | ESOL RMSE (log mol/L) ↓ | BBBP ROC-AUC ↑ | Tox21 mean ROC-AUC ↑ |
|---|---|---|---|
| GCN | 1.118 ± 0.026 | 0.736 ± 0.012 | 0.719 ± 0.007 |
| GAT | 1.052 ± 0.016 | 0.671 ± 0.026 | 0.743 ± 0.003 |
| MPNN (NNConv, Gilmer et al.) | 1.072 ± 0.037 | 0.723 ± 0.010 | 0.729 ± 0.004 |
| **EdgeAwareAttentiveGNN (ours)** | 1.089 ± 0.020 | 0.675 ± 0.023 | 0.733 ± 0.007 |
| GCN + descriptors | 0.777 ± 0.021 | n/a | n/a |
| GAT + descriptors | 0.784 ± 0.010 | n/a | n/a |
| MPNN + descriptors | 0.799 ± 0.016 | n/a | n/a |
| EdgeAwareAttentiveGNN + descriptors (ours) | 0.830 ± 0.058 | n/a | n/a |

Scaffold split · mean ± sample std over 3 seeds · generated by `aggregate_results.py` from `experiments/runs/`.
<!-- RESULTS:END -->

![ESOL results](docs/figures/results_esol.svg)

![BBBP results](docs/figures/results_bbbp.svg)

![Tox21 results](docs/figures/results_tox21.svg)

**Reading these numbers.** No architecture wins everywhere, and the proposed model wins
nowhere. GAT takes ESOL and Tox21; GCN takes BBBP. The ranking flips between datasets
hard enough that GAT is best on two of them and *last* on the third.

The sharpest pattern is on BBBP, where the two attention models separate from the other
two: GCN (0.736) and MPNN (0.723) sit roughly 0.05 AUC above ours (0.675) and GAT (0.671),
a gap several times the seed spread. Whatever attention is doing here, it is not helping
on that split. Elsewhere the margins are smaller. On Tox21 our model is second by about
0.01, with MPNN inside its spread.

So edge conditioning does not earn its extra parameters at this scale. That is the honest
read: the proposed model is competitive, never better.

**The descriptor rows are the most useful thing in the table.** Concatenating ten cheap
RDKit descriptors (logP, TPSA, molecular weight, H-bond donors and acceptors, rotatable
bonds, ring counts, FractionCSP3, heavy atoms) to the pooled graph vector costs 640 to
1,280 parameters and cuts ESOL RMSE by 0.26 to 0.34 for every model. That is roughly five
times the largest gap between any two architectures on the graph-only rows. The ranking
does not survive: GCN goes from last without descriptors to first with them, and the
proposed model goes from third to last.

Two readings follow. The first is that for solubility, the input representation matters
far more than the message-passing scheme. logP is an additive atom-contribution model, and
asking three message-passing layers to rediscover it from one-hot atom types is work the
network does not need to do. The second is a warning about ablations: measured against its
own graph-only row, the proposed model improves by 0.26, which sounds like a result until
the baselines get the same features and move further. An ablation that changes only one
model is not evidence that the model is better.

Two caveats before reading much into any of it. These runs share a single untuned
configuration across all four models, which is fair but leaves each short of its best.
And the scaffold split is harder than the random splits behind most published MoleculeNet
numbers, so none of these values is comparable to figures quoted elsewhere. What the table
supports is a like-for-like comparison *within* this repository, nothing wider.

Validation curves show how each run got there. Training stops after 20 epochs without
improvement, and the circled point marks the epoch whose weights were kept, which is
rarely the last one:

![ESOL validation curves](docs/figures/curves_esol.svg)

![BBBP validation curves](docs/figures/curves_bbbp.svg)

![Tox21 validation curves](docs/figures/curves_tox21.svg)

The classification curves are noisier than ESOL's, and BBBP's especially so: validation
ROC-AUC runs far above test ROC-AUC there (often 0.95 against 0.70). That is the scaffold
split doing its job: the validation scaffolds happen to be easier than the test ones. It is
also why the checkpoint is chosen on validation but every number reported is test.

The authoritative table, with per-seed values and the git commit behind each run, lives in
[`backend/experiments/RESULTS.md`](backend/experiments/RESULTS.md). Both it and the table above
are generated; neither is typed by hand.

HIV is supported by the same code path (`--dataset hiv`) but is not in the table: at ~41k
molecules it is a long CPU run and wants a GPU. After any run, `make report` refreshes the
table, the site's Method page and every figure at once.

---

## Experimental protocol

Every number above comes from a logged run, and the pipeline is built to keep it that way:

| Step | What happens |
|---|---|
| **Split** | Bemis-Murcko scaffold split via DeepChem, so the test set holds chemical cores unseen in training. |
| **Seeding** | `set_seed(seed)` covers Python, NumPy and PyTorch, plus a seeded `DataLoader` generator, before any weight is created. |
| **Masking** | Loss and metrics run over measured labels only. See [below](#sparse-multi-task-labels). |
| **Model selection** | The best validation epoch's weights are restored *before* the test split is touched, so the reported metric belongs to the checkpoint on disk. |
| **Units** | DeepChem z-scores regression targets; the stored mean/std are inverted so RMSE is reported in log mol/L. The API applies the same inverse. |
| **Logging** | Each run writes `experiments/runs/<model>_<dataset>_seed<n>.json` with config, git commit, per-epoch curve, per-task AUCs and the test metric. |
| **Aggregation** | `aggregate_results.py` reduces those logs to mean ± std, flags any cell backed by a single seed, and regenerates the tables. |

Reproduce everything:

```bash
make data          # cache datasets, print label coverage
make train-esol    # 4 models x 3 seeds on one dataset
make report        # regenerate RESULTS.md, the README table and every figure
```

Or the long form:

```bash
cd backend
python data/download_datasets.py
python train_all.py --dataset esol --seeds 0 1 2 --keep-going
python aggregate_results.py
python ../docs/make_figures.py
```

`aggregate_results.py` writes three artifacts from one source: `experiments/RESULTS.md`,
the table embedded in this README, and `frontend/src/data/results.json`, which the
Method page and landing page render. No results table anywhere in the repository is written by hand.

---

## Sparse multi-task labels

Tox21 asks twelve yes/no questions about each molecule, but most molecules were never run through most assays. DeepChem encodes an unmeasured result as `y = 0` with weight `w = 0`, which is indistinguishable from a true negative if the weights are ignored.

![Label masking](docs/figures/label_masking.svg)

On the Tox21 scaffold split, **15.4% of training and 23.9% of test label slots carry no measurement.** Treating them as negatives would teach the model that untested compounds are safe, then reward it for saying so.

The weight tensor therefore travels with each graph and gates both halves of the pipeline:

```python
mask = w > 0
loss = criterion(out[mask], y[mask])     # None when a batch has no labels at all
```

A batch where nothing was measured is skipped rather than back-propagated: the mean of an empty tensor is `NaN`, which would poison the weights. AUC is likewise computed per task over measured labels only, and a task left with a single class after masking is skipped rather than scored as 0.5.

---

## System overview

![System overview](docs/figures/system.svg)

The serving path validates and canonicalises the SMILES, builds the graph from the **canonical** form, runs the model, and returns predictions with per-atom and per-bond importance. The graph JSON is built from that same canonical molecule, so importance scores line up with the atoms the client renders.

---

## Installation

**Python 3.12** is what this was developed and tested against. Avoid 3.15: PyTorch Geometric 2.8 inspects type hints through `typing._eval_type()`, whose signature changed in 3.15, so every model fails to construct. 3.11 and 3.13 are likely fine but untested here.

```bash
cd backend
pip install -r requirements.txt       # API only, runs without PyTorch
pip install torch --index-url https://download.pytorch.org/whl/cpu   # or /cu121
pip install torch-geometric
pip install --upgrade --pre deepchem  # only needed to load MoleculeNet
pip install -r requirements-dev.txt   # tests
```

```bash
cd frontend && npm install
```

The frontend reads `VITE_API_URL`, defaulting to `http://localhost:8000`:

```bash
VITE_API_URL=https://api.example.com npm run build
```

> **On hardware:** these graphs are small, tens of nodes, so GPU kernel launches cost more than they save. Measured on an M-series Mac, MPS ran roughly 20× *slower* per epoch than CPU. Train on CPU unless the dataset is large.

---

## Deployment

The API runs on [Render](https://render.com) and the frontend on [Vercel](https://vercel.com).

| Piece | Config | What it does |
|---|---|---|
| API | [`render.yaml`](render.yaml) | Installs [`requirements-serve.txt`](backend/requirements-serve.txt) (CPU-only PyTorch), runs `uvicorn` on `$PORT`, health-checks `/health` |
| Checkpoints | [`backend/serving_checkpoints/`](backend/serving_checkpoints) | The seed-0 model per architecture and dataset (~22 MB, committed); refresh with `make serving` |
| Python | [`.python-version`](.python-version) | Pins 3.12; Render would otherwise pick 3.14 |
| Frontend | [`frontend/vercel.json`](frontend/vercel.json) | Vite build, with a rewrite so `/playground` and `/method` survive a reload |

| Variable | Where | Value |
|---|---|---|
| `VITE_API_URL` | Vercel | The Render URL, e.g. `https://moleculargnn-api.onrender.com` |
| `ALLOWED_ORIGINS` | Render | The Vercel URL, e.g. `https://moleculargnn.vercel.app` (comma-separate several) |
| `ALLOWED_ORIGIN_REGEX` | Render, optional | Allows Vercel preview URLs, e.g. `^https://moleculargnn-.*\.vercel\.app$` |
| `CHECKPOINT_DIR` | Render (set by `render.yaml`) | `serving_checkpoints` |

Render's free tier sleeps after 15 idle minutes and takes about a minute to wake. The
frontend pings `/health` on load so the API starts waking early, and allows 90 s per request.

---

## Training

```bash
# One model, one dataset, three seeds
python train_all.py --model proposed --dataset esol --seeds 0 1 2

# Smoke-test the pipeline (3 epochs)
python train_all.py --model proposed --dataset esol --seeds 0 --epochs 3

# Everything
python train_all.py --keep-going
```

| Flag | Choices | Default |
|---|---|---|
| `--model` | `proposed`, `gcn`, `gat`, `mpnn` | all |
| `--dataset` | `esol`, `bbbp`, `tox21`, `hiv` | all |
| `--seeds` | one or more integers | `0 1 2` |
| `--epochs` | integer | `150` |
| `--lr` | float | `1e-3` |
| `--batch` | integer | `32` |
| `--patience` | early-stopping patience | `20` |
| `--device` | `auto`, `cpu`, `cuda` | `auto` |
| `--keep-going` | continue past a failing run | off |
| `--hidden` | hidden width | `128` |
| `--dropout` | dropout between conv layers (proposed model) | model default |
| `--head-dropout` | dropout in the prediction head (proposed model) | model default |
| `--weight-decay` | Adam weight decay | `1e-5` |
| `--drop-edge` | fraction of bonds dropped per training step | `0.0` |
| `--tag` | suffix for checkpoint and run-log names | none |

The last five exist for regularisation experiments. `--tag` keeps such a sweep in its own
run logs so it never overwrites the untuned baseline:

```bash
python train_all.py --model proposed --dataset bbbp --seeds 0 1 2 \
  --hidden 64 --dropout 0.3 --head-dropout 0.4 --weight-decay 1e-3 \
  --drop-edge 0.2 --tag reg
```

`--drop-edge` removes whole bonds rather than single directed edges. Because edges are
stored interleaved, dropping one direction of a bond would leave a one-way bond that the
featuriser never produces.

**These knobs came out of a negative result, and the defaults are unchanged.** The
proposed model has the largest validation/test gap of the four architectures and peaks
earliest, which reads as overfitting, so all three forms of regularisation were tried
against it on ESOL and BBBP. None helped: the untuned baseline wins on validation in
both cases. On ESOL the heaviest settings do shrink the gap from 0.131 to 0.008, but
test RMSE rises from 1.089 to 1.389, so the gap closes only because everything gets
equally bad. The full grids are in
[`experiments/REGULARISATION.md`](backend/experiments/REGULARISATION.md), reproducible
with `experiments/regularisation_grid.py`. Every experiment run against this repository,
with what each one gave, is logged in
[`experiments/EXPERIMENTS.md`](backend/experiments/EXPERIMENTS.md).

Checkpoints land in `checkpoints/<model>_<dataset>_seed<n>.pt` carrying their metadata: seed, best epoch, and the target normalisation stats the API needs to report real units.

---

## Testing

```bash
cd backend
python -m pytest tests -q        # 46 passed
```

The suite covers featurisation dimensions, the interleaved edge ordering bond importance depends on, seed reproducibility, model output shapes, and that batching does not leak between graphs.

It also pins the behaviours that are easiest to regress: an unmeasured label contributes to neither loss nor AUC; an all-unmeasured batch is skipped instead of producing `NaN`; the saved checkpoint is the best epoch and not the last; RMSE scales with the stored normalisation; and every example SMILES parses to the formula it claims.

Tests requiring `torch`, `torch_geometric` or `rdkit` skip cleanly when those are missing, and the training-loop tests run against a synthetic dataset so they work without DeepChem.

---

## API reference

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/predict` | Predictions, graph and importance for a SMILES string |
| `POST` | `/validate-smiles` | Validate and canonicalise |
| `GET` | `/models` | Which model/dataset checkpoints exist |
| `GET` | `/examples` | Ten example molecules |
| `GET` | `/health` | RDKit/PyTorch status, checkpoints found, serving mode |

```jsonc
// POST /predict
{ "smiles": "Cn1cnc2c1c(=O)n(C)c(=O)n2C", "model": "proposed", "dataset": "esol" }
```

```jsonc
{
  "predictions": [
    { "taskName": "log_solubility", "value": -0.653, "unit": "log mol/L", "confidence": null }
  ],
  "graph": {
    "nodes": [{ "id": 0, "element": "C", "importance": 0.45 }],
    "edges": [{ "source": 0, "target": 1, "bondType": "aromatic", "importance": 0.55 }]
  },
  "molFormula": "C8H10N4O2",
  "molWeight": 194.194,
  "canonicalSmiles": "Cn1c(=O)c2c(ncn2C)n(C)c1=O",
  "isMock": false
}
```

`confidence` is `null` by design: the network emits a point estimate with no calibrated uncertainty, and inventing a number would misrepresent it. `isMock` is `true` when no checkpoint was found.

---

## Project structure

```
MolecularGNN/
├── backend/
│   ├── api.py                   # FastAPI service
│   ├── train_all.py             # models × datasets × seeds
│   ├── aggregate_results.py     # run logs → RESULTS.md + README table
│   ├── models/
│   │   ├── proposed_gnn.py      # EdgeAwareAttentiveGNN
│   │   └── gcn.py · gat.py · mpnn.py
│   ├── utils/
│   │   ├── mol_to_graph.py      # SMILES → PyG Data
│   │   ├── dataset.py           # MoleculeNet, label weights, target stats
│   │   ├── train.py             # loop, masked loss, metrics, run logging
│   │   ├── evaluate.py          # checkpoint scoring
│   │   ├── explainer.py         # attention / saliency importance
│   │   └── seeding.py
│   ├── tests/                   # pytest suite
│   ├── experiments/
│   │   ├── runs/                # one JSON per run (gitignored)
│   │   ├── RESULTS.md           # generated table (tracked)
│   │   ├── regularisation_grid.py
│   │   └── REGULARISATION.md    # why regularisation did not help
│   └── data/download_datasets.py
├── docs/
│   ├── make_figures.py          # regenerates every figure below
│   └── figures/
└── frontend/
    └── src/{pages,components,hooks,api,types}
```

---

## Datasets

| Dataset | Property | Type | Molecules | Metric |
|---|---|---|---|---|
| **ESOL** | Water solubility | Regression | ~1,128 | RMSE (log mol/L) |
| **BBBP** | Blood-brain barrier permeability | Binary | ~2,039 | ROC-AUC |
| **Tox21** | Toxicity, 12 assays | Multi-task binary | ~7,831 | Mean ROC-AUC |
| **HIV** | Replication inhibition | Binary | ~41,127 | ROC-AUC |

All from [MoleculeNet](https://moleculenet.org/) via DeepChem, under a scaffold split throughout.

---

## Limitations

- **Seeds vary initialisation, not the split.** DeepChem's scaffold splitter is deterministic, so every seed shares one partition. The reported spread covers weight initialisation and batch order; variance across *different* splits would likely be wider. Comparing these figures to published numbers that use random splits is not like for like.
- **No hyperparameter tuning.** One configuration is shared across all four models. That makes the comparison fair, and leaves every model short of its best.
- **No class-imbalance handling.** HIV and several Tox21 assays are heavily skewed, and the loss uses no `pos_weight`. ROC-AUC tolerates imbalance better than accuracy would, but PR-AUC is the more informative metric here.
- **Bond-less molecules are dropped** during conversion: message passing over an empty edge set is a no-op and `NNConv` rejects it. This affects a small number of single-atom entries.
- **Importance is attention, not attribution.** See [Explainability](#explainability).

---

## References

1. Kipf & Welling (2017). [Semi-Supervised Classification with Graph Convolutional Networks](https://arxiv.org/abs/1609.02907). *ICLR.* The GCN baseline.
2. Veličković et al. (2018). [Graph Attention Networks](https://arxiv.org/abs/1710.10903). *ICLR.* The GAT baseline.
3. Gilmer et al. (2017). [Neural Message Passing for Quantum Chemistry](https://arxiv.org/abs/1704.01212). *ICML.* The MPNN baseline.
4. Xiong et al. (2020). [Pushing the Boundaries of Molecular Representation for Drug Discovery with the Graph Attention Mechanism](https://pubs.acs.org/doi/10.1021/acs.jmedchem.9b00959). *J. Med. Chem.* AttentiveFP, the inspiration for the attention readout.
5. Wu et al. (2018). [MoleculeNet: A Benchmark for Molecular Machine Learning](https://arxiv.org/abs/1703.00564). *Chem. Sci.* Datasets and scaffold splitting.
6. Ying et al. (2019). [GNNExplainer](https://arxiv.org/abs/1903.03894). *NeurIPS.* The optional explainer path.

---

*Deep learning mini project: graph neural networks for molecular property prediction.*
