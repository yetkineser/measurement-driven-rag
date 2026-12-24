"""Blocked exact float16 memmap cosine scan (block=4096 vs block=32768)."""
from __future__ import annotations

from pathlib import Path
import numpy as np


def build_normalized_float16_memmap(
    path: Path,
    n_rows: int = 32_209,
    dim: int = 1_024,
    seed: int = 42,
    write_batch: int = 4_096,
) -> Path:
    """Create an L2-normalized float16 `.npy` matrix on disk suitable for `mmap_mode='r'`."""
    rng = np.random.default_rng(seed)
    mm = np.lib.format.open_memmap(str(path), mode="w+", dtype=np.float16, shape=(n_rows, dim))
    for start in range(0, n_rows, write_batch):
        end = min(n_rows, start + write_batch)
        block = rng.standard_normal((end - start, dim), dtype=np.float32)
        norms = np.linalg.norm(block, axis=1, keepdims=True)
        norms = np.where(norms == 0.0, 1.0, norms)
        mm[start:end] = (block / norms).astype(np.float16)
    mm.flush()
    del mm
    return path


def scan_exact_cosine(
    vecs: np.ndarray,
    qv: np.ndarray,
    top_n: int = 10,
    block: int = 4_096,
) -> tuple[np.ndarray, np.ndarray]:
    """Exhaustive blocked float16->float32 inner-product scan over L2-normalized vectors.

    Preconditions:
      - `vecs` is a 2D array or memmap of shape `(n, d)` with `n > 0`
      - `qv` is a 1D finite float32 L2-normalized vector of shape `(d,)`
      - `top_n > 0`, `block > 0`
    """
    if vecs.ndim != 2 or vecs.shape[0] <= 0:
        raise ValueError("vecs must be a non-empty 2D array")
    if top_n <= 0:
        raise ValueError("top_n must be positive")
    if block <= 0:
        raise ValueError("block must be positive")

    q32 = np.asarray(qv, dtype=np.float32)
    if q32.ndim != 1 or q32.shape[0] != vecs.shape[1]:
        raise ValueError(f"qv must be a 1D vector of length {vecs.shape[1]}")
    if not np.all(np.isfinite(q32)):
        raise ValueError("qv must contain only finite numbers (no NaN or Inf)")

    n = vecs.shape[0]
    scores = np.empty((n,), dtype=np.float32)
    for start in range(0, n, block):
        end = min(n, start + block)
        scores[start:end] = vecs[start:end].astype(np.float32) @ q32

    k = min(top_n, n)
    idx = np.argpartition(scores, -k)[-k:]
    idx = idx[np.argsort(scores[idx])[::-1]]
    return idx, scores[idx]
