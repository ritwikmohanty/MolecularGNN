# Training HIV on Kaggle's free GPU

HIV is the only task in this repository with no trained checkpoints. Everything else —
ESOL, BBBP and Tox21, four models, three seeds each, 48 runs — is trained and logged in
`backend/experiments/runs/`. This file is the recipe for the remaining 12 runs
(4 models × 3 seeds).

**Why not locally.** HIV is 41,127 molecules against Tox21's 7,831. Scaling this
repository's logged Tox21 wall times by 5.25× puts one seed of all four models at about
2.2 hours of CPU, most of it MPNN, and three seeds at about 6.7 hours. Kaggle gives a
P100 (16 GB) or 2×T4 free, in sessions up to 12 hours, at roughly 30 GPU-hours a week.
One session covers the whole sweep.

**What it will cost you in honesty terms.** Kaggle's image ships its own PyTorch. Unless
it happens to be 2.15.0, the HIV column will have been produced on a different build from
the other 48 runs, and `aggregate_results.py` will add a caveat saying the table spans
two PyTorch versions. That is accurate and worth accepting: HIV's own three seeds still
share one build, so the column is internally consistent and nothing inside a cell is
mixed. Forcing a torch downgrade on Kaggle risks breaking its CUDA stack for a cosmetic
gain, so don't.

---

## Before you start: push the branch

Kaggle clones over HTTPS, so the code has to be on GitHub. From the repository root:

```bash
git push -u origin feat/reproducible-benchmark-and-experiments
```

Then on kaggle.com: **Create → Notebook**, and in the right-hand panel set
**Accelerator → GPU P100** and **Internet → On**. Both are required; the default is no
accelerator and no network.

---

## Cell 1 — check what you were given

```python
import torch, subprocess
print('torch   ', torch.__version__)
print('cuda    ', torch.cuda.is_available())
print('device  ', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE')
print(subprocess.run(['nvidia-smi','--query-gpu=name,memory.total','--format=csv'],
                     capture_output=True, text=True).stdout)
```

If `cuda` prints `False`, the accelerator is not attached — fix that before going on,
because the training cell will otherwise fall back to CPU and take all day.

If `torch` prints **2.16 or higher**, stop and read the note at the bottom of this file:
torch-geometric 2.8.1 calls `torch.jit.script`, which 2.16 removed.

## Cell 2 — install the two packages Kaggle lacks

```python
!pip install -q torch-geometric
!pip install -q --upgrade --pre deepchem
```

PyTorch Geometric 2.x needs no compiled companions (`torch-scatter` and friends are
optional), so this is a fast pure-Python install. DeepChem is the slower of the two, at
two or three minutes; it is needed only to build the HIV split, not to train.

Restart the session if pip asks you to, then re-run Cell 1 to confirm CUDA survived.

## Cell 3 — get the code

```python
%cd /kaggle/working
!git clone --depth 1 --branch feat/reproducible-benchmark-and-experiments \
    https://github.com/ritwikmohanty/MolecularGNN.git
%cd /kaggle/working/MolecularGNN/backend
!python -c "import sys; sys.path.insert(0,'.'); from utils.dataset import DATASET_CONFIG; print(list(DATASET_CONFIG))"
```

That last line should print `['esol', 'bbbp', 'tox21', 'hiv']`. If it raises, the imports
are wrong and nothing below will work.

## Cell 4 — cache the HIV split

```python
!python data/download_datasets.py --dataset hiv
```

This downloads MoleculeNet's HIV set, featurises all 41k molecules, applies the
Bemis–Murcko scaffold split and pickles the result to
`backend/data/cache/hiv_v3.pkl`. Expect **10 to 20 minutes** and a cache around 400 MB.
It prints the split sizes and label coverage when it finishes — worth reading, since HIV
is about 3.5% actives and that imbalance is the reason the metric is ROC-AUC.

Do this in its own cell. If it fails you want to know before you start a multi-hour
training run, and once the cache exists the training cell never touches DeepChem again.

## Cell 5 — train

```python
!python train_all.py --dataset hiv --seeds 0 1 2 --device cuda --keep-going
```

Four flags, each doing something:

- `--dataset hiv` — HIV only; the other three are already trained.
- `--seeds 0 1 2` — three seeds, matching every other column, so the ± is a real spread.
- `--device cuda` — explicit rather than `auto`, so it fails loudly if the GPU vanished
  instead of silently running for twenty hours on CPU.
- `--keep-going` — if MPNN runs out of memory on seed 1, the other eleven runs still
  finish. Without it the sweep aborts on the first failure.

Runs go in order (proposed, gcn, gat, mpnn) × (seed 0, 1, 2), each writing
`experiments/runs/<model>_hiv_seed<n>.json` and `checkpoints/<model>_hiv_seed<n>.pt` as
it completes, so a session that dies partway still leaves finished runs on disk.

Budget **1.5 to 3 hours**. The estimate is scaled from CPU timings, so treat it as a
range: the models are small (51k to 1.4M parameters) and batches are 32 graphs, which
means Python-side graph batching, not the GPU, may end up the limit. Everything trains
for up to 150 epochs with early stopping at patience 20, so most runs stop well short.

If MPNN hits CUDA out-of-memory — it is the one model with a per-bond weight network —
rerun just that model with a smaller batch:

```python
!python train_all.py --dataset hiv --model mpnn --seeds 0 1 2 --device cuda --batch 16 --keep-going
```

## Cell 6 — look at what you got

```python
!python aggregate_results.py
!cat experiments/RESULTS.md
```

The HIV column should appear with three seeds per model. Read the Caveats section:
a `has only N seed(s)` line means a run failed and you should rerun that one.

## Cell 7 — package the outputs

```python
import shutil, os
os.makedirs('/kaggle/working/out', exist_ok=True)
shutil.make_archive('/kaggle/working/out/hiv_runs', 'zip',
                    '/kaggle/working/MolecularGNN/backend/experiments/runs')
shutil.make_archive('/kaggle/working/out/hiv_ckpts', 'zip',
                    '/kaggle/working/MolecularGNN/backend/checkpoints')
# The 400 MB cache must not go into the saved version.
shutil.rmtree('/kaggle/working/MolecularGNN/backend/data/cache', ignore_errors=True)
print(os.listdir('/kaggle/working/out'))
```

Then **Save Version → Save & Run All**, and download the two zips from the Output tab.
Deleting the cache first matters: Kaggle saves `/kaggle/working`, and 400 MB of pickle
makes that slow for no benefit, since the cache rebuilds from Cell 4.

---

## Back on your machine

```bash
cd /Users/madhumohanty/MolecularGNN/backend
unzip -o ~/Downloads/hiv_runs.zip  -d experiments/runs
unzip -o ~/Downloads/hiv_ckpts.zip -d checkpoints
python aggregate_results.py
```

`aggregate_results.py` rewrites `experiments/RESULTS.md`, the README table and
`frontend/src/data/results.json` in one pass, so the site picks up the HIV column with no
further edits. Restart the API and HIV stops showing "no checkpoint" in the playground.

Check two things before you commit:

```bash
grep -A3 "## Caveats" experiments/RESULTS.md     # expect the PyTorch-span line, nothing worse
grep hiv experiments/RESULTS.md                   # expect 3 seeds per model
```

Note that `checkpoints/` and `data/cache/` are gitignored, so the checkpoints stay local;
what gets committed is the run logs and the regenerated tables.

---

## If Kaggle ships torch 2.16 or newer

torch-geometric 2.8.1 calls `torch.jit.script` at import, which 2.16.0 removed, so the
import fails outright. Three options, best first:

1. **Use a different Kaggle image.** In the notebook's Settings, pin an older environment
   version; Kaggle keeps previous Docker images selectable.
2. **Wait for PyG.** A release supporting 2.16 will not need this workaround.
3. **Downgrade torch**, accepting a 2–3 GB reinstall and the risk that the CUDA build no
   longer matches Kaggle's driver:
   ```python
   !pip install -q "torch==2.15.0" --index-url https://download.pytorch.org/whl/cu121
   ```
   Verify `torch.cuda.is_available()` immediately afterwards. If it comes back `False`,
   the reinstall broke CUDA and option 1 is the answer.
