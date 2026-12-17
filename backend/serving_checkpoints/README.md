# Serving checkpoints

The seed-0 checkpoint of each model on ESOL, BBBP and Tox21: the set the deployed API
serves (set `CHECKPOINT_DIR=serving_checkpoints`). Training writes to `../checkpoints/`,
which stays gitignored; refresh this folder after retraining with `make serving`.

HIV has no checkpoint here, so the API answers HIV requests with flagged placeholder
values (`isMock: true`).
