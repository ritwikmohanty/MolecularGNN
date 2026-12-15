"""Reproducibility helpers: one place to seed every RNG we touch."""
from __future__ import annotations

import os
import random

import numpy as np

try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:  # pragma: no cover - torch is optional for the API
    TORCH_AVAILABLE = False


def set_seed(seed: int, deterministic: bool = True) -> None:
    """Seed Python, NumPy and PyTorch.

    `deterministic=True` also asks cuDNN for deterministic kernels. That costs
    some throughput but means two runs with the same seed give the same number,
    which is the whole point of reporting a seed.
    """
    os.environ['PYTHONHASHSEED'] = str(seed)
    random.seed(seed)
    np.random.seed(seed)

    if not TORCH_AVAILABLE:
        return

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def seeded_generator(seed: int):
    """A torch.Generator for DataLoader shuffling, so batch order is reproducible."""
    if not TORCH_AVAILABLE:
        return None
    g = torch.Generator()
    g.manual_seed(seed)
    return g
