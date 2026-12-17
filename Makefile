# MolecularGNN: common tasks.
#
#   make install      backend + frontend dependencies
#   make test         backend test suite
#   make data         cache MoleculeNet datasets, print label coverage
#   make train        full sweep: 4 models x 4 datasets x 3 seeds
#   make train-esol   one dataset, all models, 3 seeds
#   make smoke        3-epoch run to prove the pipeline works
#   make results      run logs -> RESULTS.md, README table, frontend JSON
#   make figures      run logs -> docs/figures/*.svg
#   make report       results + figures
#   make api          serve the backend on :8000
#   make web          serve the frontend on :5173
#   make check        test + typecheck + build
#   make serving      copy seed-0 checkpoints into backend/serving_checkpoints
#   make clean        remove checkpoints, run logs and caches

# Override if your interpreter is elsewhere:  make PY=/path/to/.venv/bin/python test
# Inside an activated virtualenv the default is already correct.
PY ?= python3
BACKEND := backend
FRONTEND := frontend

.PHONY: help install install-backend install-frontend test data train train-esol \
        smoke results figures report api web check serving clean

help:
	@sed -n '3,17p' $(MAKEFILE_LIST) | sed 's/^#//'

install: install-backend install-frontend

install-backend:
	cd $(BACKEND) && $(PY) -m pip install -r requirements.txt -r requirements-dev.txt
	@echo
	@echo "Now install the ML stack (choose your torch build):"
	@echo "  pip install torch --index-url https://download.pytorch.org/whl/cpu"
	@echo "  pip install torch-geometric"
	@echo "  pip install --upgrade --pre deepchem"

install-frontend:
	cd $(FRONTEND) && npm install

test:
	cd $(BACKEND) && $(PY) -m pytest tests -q

data:
	cd $(BACKEND) && $(PY) data/download_datasets.py

# Full sweep. Long on CPU, so start with train-esol.
train:
	cd $(BACKEND) && $(PY) train_all.py --seeds 0 1 2 --keep-going

train-esol:
	cd $(BACKEND) && $(PY) train_all.py --dataset esol --seeds 0 1 2 --keep-going

smoke:
	cd $(BACKEND) && $(PY) train_all.py --model proposed --dataset esol --seeds 0 --epochs 3

results:
	cd $(BACKEND) && $(PY) aggregate_results.py

figures:
	$(PY) docs/make_figures.py

report: results figures

api:
	cd $(BACKEND) && $(PY) -m uvicorn api:app --reload --port 8000

web:
	cd $(FRONTEND) && npm run dev

check: test
	cd $(FRONTEND) && npx tsc --noEmit -p tsconfig.app.json && npm run build

# The deployed API serves these (render.yaml sets CHECKPOINT_DIR=serving_checkpoints).
serving:
	mkdir -p $(BACKEND)/serving_checkpoints
	for m in proposed gcn gat mpnn; do for d in esol bbbp tox21; do \
	  cp $(BACKEND)/checkpoints/$${m}_$${d}_seed0.pt $(BACKEND)/serving_checkpoints/; done; done

clean:
	rm -rf $(BACKEND)/checkpoints $(BACKEND)/experiments/runs $(BACKEND)/data/cache
	rm -rf $(FRONTEND)/dist
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
	@echo "Removed checkpoints, run logs, dataset caches and build output."
