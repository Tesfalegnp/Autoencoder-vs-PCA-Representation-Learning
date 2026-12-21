"""Reproducibility utilities for Python, NumPy, and PyTorch on CPU."""

import random

import numpy as np
import torch


def set_seed(seed: int = 42, deterministic: bool = True) -> torch.Generator:
    """Seed Python, NumPy, and PyTorch and return a seeded DataLoader generator.

    Note: Seeding and deterministic algorithms ensure reproducible runs within
    the same hardware and software environment, though different PyTorch builds
    or CPU architectures are not guaranteed to be bitwise identical.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if deterministic:
        torch.use_deterministic_algorithms(True)

    generator = torch.Generator()
    generator.manual_seed(seed)
    return generator
