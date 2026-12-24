"""Tie-aware AUROC, concept-clustered & stratified paired bootstrap CIs, and RRF utilities."""
from __future__ import annotations

import numpy as np


def _validate_binary_inputs(
    y_true: list[int] | np.ndarray,
    scores: list[float] | np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    y = np.asarray(y_true)
    s = np.asarray(scores, dtype=np.float64)
    if y.shape != s.shape or y.ndim != 1:
        raise ValueError("y_true and scores must be 1D sequences of equal length")
    if not np.all(np.isfinite(s)):
        raise ValueError("scores must contain only finite numbers (no NaN or Inf)")
    if y.dtype == np.bool_:
        y_bin = y.astype(np.int8)
    else:
        y_float = y.astype(np.float64)
        if not np.all((y_float == 0.0) | (y_float == 1.0)):
            raise ValueError("y_true must contain only binary values (0 or 1)")
        y_bin = y_float.astype(np.int8)
    return y_bin, s


def auroc(y_true: list[int] | np.ndarray, scores: list[float] | np.ndarray) -> float:
    """Exact tie-aware AUROC (Mann-Whitney U / Wilcoxon rank formulation).

    Positive class = 1 (answerable), negative class = 0 (out-of-scope).
    Higher score should indicate the positive class. Ties receive 0.5 credit.
    """
    y, s = _validate_binary_inputs(y_true, scores)
    pos = s[y == 1]
    neg = s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        raise ValueError("Both positive (1) and negative (0) classes are required for AUROC")

    diff = pos[:, None] - neg[None, :]
    wins = np.sum(diff > 0.0)
    ties = np.sum(diff == 0.0)
    return float((wins + 0.5 * ties) / (len(pos) * len(neg)))


def concept_clustered_bootstrap_auroc(
    y_true: list[int] | np.ndarray,
    scores_a: list[float] | np.ndarray,
    scores_b: list[float] | np.ndarray,
    concept_groups: list[str],
    n_boot: int = 10_000,
    seed: int = 42,
) -> dict[str, float | int]:
    """Concept-clustered paired bootstrap for AUROC(A), AUROC(B), and AUROC(A) - AUROC(B).

    Resamples concept clusters with replacement so multiple questions sharing the same
    underlying concept are drawn together (matching the article's 38-concept clustering).
    Returns unrounded point estimates to avoid double-rounding downstream.
    """
    y, sa = _validate_binary_inputs(y_true, scores_a)
    _, sb = _validate_binary_inputs(y_true, scores_b)
    if len(concept_groups) != len(y):
        raise ValueError("concept_groups must have the same length as y_true")

    point_a = auroc(y, sa)
    point_b = auroc(y, sb)

    by_cluster: dict[str, list[int]] = {}
    for idx, cid in enumerate(concept_groups):
        by_cluster.setdefault(str(cid), []).append(idx)
    clusters = [np.asarray(idxs, dtype=np.int64) for idxs in by_cluster.values()]
    n_clusters = len(clusters)

    rng = np.random.default_rng(seed)
    a_vals: list[float] = []
    b_vals: list[float] = []
    diffs: list[float] = []

    for _ in range(n_boot):
        picked = rng.integers(0, n_clusters, size=n_clusters)
        idxs = np.concatenate([clusters[c] for c in picked])
        yb = y[idxs]
        if yb.min() == yb.max():
            continue
        va = auroc(yb, sa[idxs])
        vb = auroc(yb, sb[idxs])
        a_vals.append(va)
        b_vals.append(vb)
        diffs.append(va - vb)

    return {
        "n_clusters": n_clusters,
        "n_valid_draws": len(diffs),
        "auroc_a": point_a,
        "auroc_a_ci95_lo": float(np.percentile(a_vals, 2.5)),
        "auroc_a_ci95_hi": float(np.percentile(a_vals, 97.5)),
        "auroc_b": point_b,
        "auroc_b_ci95_lo": float(np.percentile(b_vals, 2.5)),
        "auroc_b_ci95_hi": float(np.percentile(b_vals, 97.5)),
        "diff_a_minus_b": point_a - point_b,
        "diff_ci95_lo": float(np.percentile(diffs, 2.5)),
        "diff_ci95_hi": float(np.percentile(diffs, 97.5)),
    }


def paired_bootstrap_auroc_diff(
    y_true: list[int] | np.ndarray,
    scores_a: list[float] | np.ndarray,
    scores_b: list[float] | np.ndarray,
    n_boot: int = 5_000,
    seed: int = 42,
) -> dict[str, float]:
    """Query-level stratified paired bootstrap for `AUROC(A) - AUROC(B)` and 95% CI."""
    y, sa = _validate_binary_inputs(y_true, scores_a)
    _, sb = _validate_binary_inputs(y_true, scores_b)
    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]
    if len(pos_idx) == 0 or len(neg_idx) == 0:
        raise ValueError("Both classes required")

    point_a = auroc(y, sa)
    point_b = auroc(y, sb)
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot, dtype=np.float64)
    a_vals = np.empty(n_boot, dtype=np.float64)
    b_vals = np.empty(n_boot, dtype=np.float64)
    y_strat = np.concatenate([np.ones(len(pos_idx), dtype=np.int8), np.zeros(len(neg_idx), dtype=np.int8)])

    for i in range(n_boot):
        p_draw = rng.choice(pos_idx, size=len(pos_idx), replace=True)
        n_draw = rng.choice(neg_idx, size=len(neg_idx), replace=True)
        idx = np.concatenate([p_draw, n_draw])
        va = auroc(y_strat, sa[idx])
        vb = auroc(y_strat, sb[idx])
        a_vals[i] = va
        b_vals[i] = vb
        diffs[i] = va - vb

    return {
        "auroc_a": point_a,
        "auroc_a_ci95_lo": float(np.percentile(a_vals, 2.5)),
        "auroc_a_ci95_hi": float(np.percentile(a_vals, 97.5)),
        "auroc_b": point_b,
        "auroc_b_ci95_lo": float(np.percentile(b_vals, 2.5)),
        "auroc_b_ci95_hi": float(np.percentile(b_vals, 97.5)),
        "diff_a_minus_b": point_a - point_b,
        "diff_ci95_lo": float(np.percentile(diffs, 2.5)),
        "diff_ci95_hi": float(np.percentile(diffs, 97.5)),
    }


def rrf_fuse(rankings: list[list[str]], k: int = 60) -> list[tuple[str, float]]:
    """Standard Reciprocal Rank Fusion (Cormack et al., 2009): sum 1 / (k + rank_1based)."""
    if k < 0:
        raise ValueError("k must be non-negative")
    totals: dict[str, float] = {}
    for channel in rankings:
        seen_in_channel: set[str] = set()
        for rank_1based, item_id in enumerate(channel, start=1):
            if item_id in seen_in_channel:
                continue
            seen_in_channel.add(item_id)
            totals[item_id] = totals.get(item_id, 0.0) + (1.0 / (k + rank_1based))
    return sorted(totals.items(), key=lambda kv: (-kv[1], kv[0]))
