"""Fixed subsampled randomized Hadamard projection for the K2 Stage 0 gradients.

One projector is built for the whole run. Every policy gradient is mapped with it, so
distances and cosines in the projected space are comparable across batches and rollouts.
"""
from __future__ import annotations

import math

import numpy as np


def fwht(a: np.ndarray) -> np.ndarray:
    """Unnormalized Walsh-Hadamard transform along a 1-d array whose length is a power of two."""
    a = np.array(a, dtype=np.float64, copy=True)
    n = a.shape[0]
    if n == 0 or n & (n - 1):
        raise ValueError(f"length {n} is not a power of two")
    h = 1
    while h < n:
        a = a.reshape(-1, 2, h)
        x = a[:, 0, :].copy()
        y = a[:, 1, :]
        a[:, 0, :] = x + y
        a[:, 1, :] = x - y
        a = a.reshape(n)
        h *= 2
    return a


class SRHT:
    def __init__(self, n_params: int, dim: int, seed: int):
        if n_params < 1 or dim < 1:
            raise ValueError((n_params, dim))
        self.n_params = int(n_params)
        self.n = 1 << (self.n_params - 1).bit_length()
        if dim > self.n:
            raise ValueError(f"dim {dim} exceeds padded length {self.n}")
        self.dim = int(dim)
        rng = np.random.Generator(np.random.PCG64(seed))
        self.signs = rng.integers(0, 2, size=self.n, dtype=np.int8) * np.int8(2) - np.int8(1)
        self.idx = np.sort(rng.choice(self.n, size=self.dim, replace=False))
        self.scale = 1.0 / math.sqrt(self.dim)

    def apply(self, g: np.ndarray) -> np.ndarray:
        if g.shape != (self.n_params,):
            raise ValueError(f"gradient length {g.shape} != {self.n_params}")
        x = np.zeros(self.n, np.float64)
        x[: self.n_params] = g
        x *= self.signs
        return fwht(x)[self.idx] * self.scale
