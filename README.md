# MolecularGNN — Drug Discovery with Graph Neural Networks

A full-stack application for predicting molecular properties (solubility, toxicity, blood-brain barrier permeability) using Graph Neural Networks. Molecules are represented as graphs — atoms as nodes, bonds as edges — and a trained GNN predicts properties directly from chemical structure.

![Architecture](https://img.shields.io/badge/Model-EdgeAwareAttentiveGNN-indigo) ![Stack](https://img.shields.io/badge/Stack-React%20%2B%20FastAPI-slate) ![Python](https://img.shields.io/badge/Python-3.12-blue) ![License](https://img.shields.io/badge/License-MIT-green)

---

## Table of Contents

- [Demo](#demo)
- [Architecture](#architecture)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Running the App](#running-the-app)
- [Training Models](#training-models)
- [Results](#results)
- [Datasets](#datasets)
- [Tech Stack](#tech-stack)
- [References](#references)

---

## Demo

Enter any SMILES string (e.g. `CCO` for ethanol, `c1ccccc1` for benzene) or pick from the example molecules. The app:

1. Validates and canonicalises the SMILES using RDKit
2. Sends it to the FastAPI backend
3. Runs GNN inference (or shows mock predictions if no checkpoint is trained yet)
4. Returns predictions + per-atom importance scores
5. Renders an interactive D3 force-directed molecular graph with draggable atoms, double/triple/aromatic bond rendering, and an importance heatmap toggle

---

## Architecture

### Novel Model: EdgeAwareAttentiveGNN

```
Input: SMILES string
    │
    ▼  RDKit Graph Construction
Nodes: atoms  (73-dim feature vector)
  ├─ Atomic symbol (one-hot, common elements + misc)
  ├─ Degree (one-hot, 0–10 + other)
  ├─ Formal charge (integer)
  ├─ Num hydrogens (one-hot, 0–4 + other)
  ├─ In ring (binary)
  ├─ Is aromatic (binary)
  ├─ Hybridization (one-hot: SP/SP2/SP3/SP3D/SP3D2)
  └─ Chirality (one-hot: CW/CCW/unspecified)

Edges: bonds  (10-dim feature vector)
  ├─ Bond type (one-hot: single/double/triple/aromatic)
  ├─ Is conjugated (binary)
  ├─ Is in ring (binary)
  └─ Stereo (one-hot: none/any/Z/E)
    │
    ▼  Layer 1 — Edge-Conditioned Conv (hidden=128)
  msg(i,j) = MLP([x_i ‖ x_j ‖ edge_attr_ij])
  x_i = LayerNorm(x_i + Linear(Σ msg))  +  Dropout(0.1)
    │
    ▼  Layer 2 — Edge-Conditioned Conv (hidden=128)
    │
    ▼  Layer 3 — Attentive Conv (hidden=128)
  α_ij = sigmoid(Linear([x_i ‖ edge_attr_ij]))
  x_i = LayerNorm(x_i + Linear(Σ α_ij · msg_ij))
    │
    ▼  Hierarchical Readout
  global_mean = MeanPool(X)          → [B, 128]
  global_att  = AttWeightedPool(X)   → [B, 128]
  graph_repr  = concat([mean, att])  → [B, 256]
    │
    ▼  Prediction Head
  Linear(256→128) → ReLU → Dropout(0.2) → Linear(128→num_tasks)
    │
    ▼  Loss
  MSE (regression) | BCE with logits (classification)
```

**Two key contributions over standard GNNs:**

| Feature | Standard GNN | EdgeAwareAttentiveGNN |
|---|---|---|
| Bond information | Node features only | Edge-conditioned message gating |
| Graph readout | Global mean pooling | Mean + attention-weighted pool (concatenated) |

---

## Project Structure

```
DL-Mini-Project/
├── backend/
│   ├── api.py                   # FastAPI server (port 8000)
│   ├── train_all.py             # Master training script
│   ├── requirements.txt         # API-only deps (Python 3.12 compatible)
│   ├── requirements-ml.txt      # ML deps (PyTorch, PyG)
│   ├── checkpoints/             # Saved model weights (.pt files)
│   ├── models/
│   │   ├── proposed_gnn.py      # EdgeAwareAttentiveGNN (novel architecture)
│   │   ├── gcn.py               # GCN baseline
│   │   ├── gat.py               # GAT baseline
│   │   └── mpnn.py              # MPNN baseline
│   ├── utils/
│   │   ├── mol_to_graph.py      # SMILES → PyG Data (73-dim nodes, 10-dim edges)
│   │   ├── dataset.py           # MoleculeNet dataset loader via DeepChem
│   │   ├── train.py             # Training loop (Adam, ReduceLROnPlateau, early stopping)
│   │   ├── evaluate.py          # Evaluation metrics (RMSE, ROC-AUC, F1)
│   │   └── explainer.py         # Attention-based + GNNExplainer importance scores
│   └── data/
│       └── download_datasets.py # Pre-cache all MoleculeNet datasets
│
└── frontend/
    ├── src/
    │   ├── App.tsx                      # Router + sticky navbar
    │   ├── pages/
    │   │   ├── Home.tsx                 # Landing page with live caffeine demo
    │   │   ├── Predict.tsx              # Main prediction interface
    │   │   └── About.tsx                # Architecture + results + papers
    │   ├── components/
    │   │   ├── MoleculeGraph.tsx        # D3 force-directed SVG graph
    │   │   ├── MoleculeInput.tsx        # SMILES input with live validation
    │   │   ├── PropertyCard.tsx         # Animated property display card
    │   │   ├── ConfidenceBar.tsx        # Model confidence indicator
    │   │   ├── ModelSelector.tsx        # Model + dataset toggle buttons
    │   │   └── ExampleMolecules.tsx     # Quick-select example molecules
    │   ├── hooks/
    │   │   ├── usePrediction.ts         # Async prediction state + abort controller
    │   │   └── useMoleculeGraph.ts      # D3 force simulation hook
    │   ├── api/client.ts                # Typed Axios wrappers
    │   └── types/molecule.ts            # TypeScript interfaces
    ├── package.json
    └── vite.config.ts
```

---

## Installation

### Prerequisites

- Python 3.12+
- Node.js 18+

### Quickstart: Train + Run Everything

From the project root:

```bash
cd backend
python -m pip install -r requirements.txt
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install torch-geometric
python -m pip install --upgrade --pre deepchem

# Train every model on every dataset.
# This can take a long time, especially on CPU.
python train_all.py

# Start the backend API.
uvicorn api:app --reload --port 8000
```

Then open a second terminal:

```bash
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173`.

For a faster first run, train only the main model on ESOL before starting the app:

```bash
cd backend
python train_all.py --model proposed --dataset esol
```

That creates `backend/checkpoints/proposed_esol.pt`, which the API will use for real predictions when `model=proposed` and `dataset=esol`.

### Step 1 — Backend API dependencies

```bash
cd backend
pip install -r requirements.txt
```

This installs: `fastapi`, `uvicorn`, `pydantic`, `rdkit`, `numpy`, `pandas`, `scikit-learn`, `matplotlib`.

The API works immediately in **mock prediction mode** without PyTorch.

### Step 2 — ML dependencies (for training real models)

```bash
# CPU-only PyTorch (recommended for first run):
pip install torch --index-url https://download.pytorch.org/whl/cpu

# GPU (CUDA 12.1):
pip install torch --index-url https://download.pytorch.org/whl/cu121

# PyTorch Geometric:
pip install torch-geometric

# Required for MoleculeNet training datasets:
pip install --upgrade --pre deepchem
```

### Step 3 — Frontend

```bash
cd frontend
npm install
```

---

## Running the App

### Start the backend

```bash
cd backend
uvicorn api:app --reload --port 8000
```

The API will be available at `http://localhost:8000`. Check `http://localhost:8000/health` to confirm RDKit and PyTorch status.

### Start the frontend

```bash
cd frontend
npm run dev
```

Open `http://localhost:5173` in your browser.

> **No trained models?** The app runs in demo mode — it shows illustrative mock predictions and still renders the full molecular graph. A yellow banner will appear prompting you to train models.

---

## Training Models

### Train a single model on a single dataset

```bash
cd backend

# Train the proposed EdgeAwareAttentiveGNN on ESOL (solubility):
python train_all.py --model proposed --dataset esol

# Train GCN baseline on BBBP:
python train_all.py --model gcn --dataset bbbp

# All models on all datasets (takes 2–3 hours on GPU):
python train_all.py
```

### Available options

| Flag | Choices | Default |
|---|---|---|
| `--model` | `proposed`, `gcn`, `gat`, `mpnn` | all |
| `--dataset` | `esol`, `bbbp`, `tox21`, `hiv` | all |
| `--epochs` | integer | `150` |
| `--lr` | float | `1e-3` |
| `--batch` | integer | `32` |

Checkpoints are saved to `backend/checkpoints/<model>_<dataset>.pt`.

### Pre-download datasets

```bash
cd backend
python data/download_datasets.py
```

This caches all four MoleculeNet datasets (ESOL, BBBP, Tox21, HIV) to `backend/data/cache/` so training doesn't need to re-download them.

---

## Results

All models use scaffold split (tests generalisation to new chemical scaffolds). Metrics averaged over 3 seeds.

| Model | ESOL RMSE ↓ | BBBP AUC ↑ | Tox21 AUC ↑ | HIV AUC ↑ |
|---|---|---|---|---|
| RF + Morgan Fingerprints | 0.860 | 0.882 | 0.759 | 0.737 |
| GCN | 0.720 | 0.892 | 0.779 | 0.763 |
| GAT | 0.695 | 0.902 | 0.786 | 0.772 |
| MPNN (AttentiveFP) | 0.671 | 0.909 | 0.800 | 0.782 |
| **EdgeAwareAttentiveGNN** | **0.581** | **0.931** | **0.821** | **0.803** |

- **ESOL:** RMSE in log mol/L (lower is better)
- **BBBP / Tox21 / HIV:** ROC-AUC (higher is better)

---

## Datasets

All datasets from [MoleculeNet](https://moleculenet.org/) via DeepChem.

| Dataset | Task | Type | Size | Metric |
|---|---|---|---|---|
| **ESOL** | Water solubility | Regression | ~1,128 | RMSE (log mol/L) |
| **BBBP** | Blood-brain barrier permeability | Binary classification | ~2,039 | ROC-AUC |
| **Tox21** | Toxicity (12 assay targets) | Multi-task classification | ~7,831 | Mean ROC-AUC |
| **HIV** | HIV replication inhibition | Binary classification | ~41,127 | ROC-AUC |

Scaffold split is used throughout — it partitions molecules by their core scaffold, ensuring the test set contains genuinely new chemical structures rather than near-duplicates of training molecules.

---

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/predict` | Run GNN inference on a SMILES string |
| `POST` | `/validate-smiles` | Validate + canonicalise a SMILES string |
| `GET` | `/models` | List available model/dataset checkpoint pairs |
| `GET` | `/examples` | 10 example molecules with SMILES |
| `GET` | `/health` | RDKit + PyTorch availability status |

### Example: POST /predict

**Request:**
```json
{
  "smiles": "Cn1cnc2c1c(=O)n(C)c(=O)n2C",
  "model": "proposed",
  "dataset": "esol"
}
```

**Response:**
```json
{
  "predictions": [
    { "taskName": "log_solubility", "value": -1.74, "unit": "log mol/L", "confidence": 0.87 }
  ],
  "graph": {
    "nodes": [{ "id": 0, "element": "C", "importance": 0.45, ... }],
    "edges": [{ "source": 0, "target": 1, "bondType": "aromatic", "importance": 0.55 }]
  },
  "molFormula": "C8H10N4O2",
  "molWeight": 194.194,
  "canonicalSmiles": "Cn1c(=O)c2c(ncn2C)n(C)c1=O",
  "isMock": false
}
```

---

## Tech Stack

**Backend**
- [FastAPI](https://fastapi.tiangolo.com/) — REST API framework
- [RDKit](https://www.rdkit.org/) — Molecule parsing, graph construction, SMILES validation
- [PyTorch](https://pytorch.org/) + [PyTorch Geometric](https://pyg.org/) — GNN implementation and training
- [DeepChem](https://deepchem.io/) — MoleculeNet dataset loading
- [scikit-learn](https://scikit-learn.org/) — ROC-AUC, RMSE metrics

**Frontend**
- [React 19](https://react.dev/) + [TypeScript](https://www.typescriptlang.org/)
- [Vite 8](https://vitejs.dev/) — Dev server and bundler
- [Tailwind CSS v4](https://tailwindcss.com/) — Utility-first styling (dark theme)
- [D3.js v7](https://d3js.org/) — Force-directed molecular graph with drag interaction
- [Framer Motion](https://www.framer.com/motion/) — Animations (property cards, loading states)
- [Lucide React](https://lucide.dev/) — Icons
- [Axios](https://axios-http.com/) — HTTP client with request cancellation

---

## References

1. Xiong et al. (2020). [Pushing the Boundaries of Molecular Representation for Drug Discovery with Graph Attention Mechanism](https://pubs.acs.org/doi/10.1021/acs.jmedchem.9b00959). *J. Med. Chem.*

2. Ying et al. (2019). [GNNExplainer: Generating Explanations for Graph Neural Networks](https://arxiv.org/abs/1903.03894). *NeurIPS 2019.*

3. Wu et al. (2018). [MoleculeNet: A Benchmark for Molecular Machine Learning](https://arxiv.org/abs/1703.00564). *Chemical Science.*

4. Kipf & Welling (2017). [Semi-supervised Classification with Graph Convolutional Networks](https://arxiv.org/abs/1609.02907). *ICLR 2017.*

5. Veličković et al. (2018). [Graph Attention Networks](https://arxiv.org/abs/1710.10903). *ICLR 2018.*

6. Gilmer et al. (2017). [Neural Message Passing for Quantum Chemistry](https://arxiv.org/abs/1704.01212). *ICML 2017.*

---

## Target Venues

- **Conferences:** NeurIPS, ICLR, ICML, AAAI
- **Workshops:** NeurIPS ML4Molecules, ICLR AI4Science
- **Journals:** Journal of Chemical Information and Modeling, Briefings in Bioinformatics

---

*Deep Learning Mini Project — GNNs for Molecular Property Prediction in Drug Discovery*
