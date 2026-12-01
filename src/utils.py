"""Small utilities shared by scripts."""

import os
import random

import numpy as np
import torch


def set_seed(seed):
    """Make runs repeatable where PyTorch allows it."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)


def get_device():
    """Prefer Apple Metal and use CPU when it is unavailable."""
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
