"""Check that PyTorch can run on the selected compute device."""

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

import torch

from src.utils import get_device


def main():
    device = get_device()
    value = torch.tensor([1.0, 2.0], device=device)
    result = (value * 2).sum().item()

    print(f"Python version: {sys.version.split()[0]}")
    print(f"PyTorch version: {torch.__version__}")
    print(f"MPS available: {torch.backends.mps.is_available()}")
    print(f"Selected device: {device}")
    print(f"Tensor check result: {result}")


if __name__ == "__main__":
    main()
