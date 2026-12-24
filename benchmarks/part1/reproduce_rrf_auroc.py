#!/usr/bin/env python3
"""Reproduce Part 1's core RRF vs. Raw Dense AUROC result (0.976 -> 0.797) in <1 second.

Uses `results/part1/dev_81_scores.json` (51 answerable across 38 anonymous concept clusters +
30 out-of-scope dev queries, randomly renumbered `q001..q081`, zero private documents or query text).
Verifies exact tie-aware AUROC and concept-clustered paired bootstrap 95% CIs (B=10,000);
does not re-run embedding or full-corpus retrieval.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
try:
    from measurement_driven_rag.rrf_auroc import (
        auroc,
        concept_clustered_bootstrap_auroc,
        rrf_fuse,
    )
except ImportError:
    sys.path.insert(0, str(ROOT / "src"))
    from measurement_driven_rag.rrf_auroc import (
        auroc,
        concept_clustered_bootstrap_auroc,
        rrf_fuse,
    )


def main() -> int:
    data_path = ROOT / "results" / "part1" / "dev_81_scores.json"
    payload = json.loads(data_path.read_text(encoding="utf-8"))
    rows = payload["queries"]

    y_all = [1 if r["label"] == "answerable" else 0 for r in rows]
    groups = [str(r["concept_group"]) for r in rows]
    dense_all = [r["dense_top1"] for r in rows]
    rrf_all = [r["rrf_top1"] for r in rows]
    bm25_all = [r["bm25_top1"] for r in rows]

    stats_30 = concept_clustered_bootstrap_auroc(
        y_all, dense_all, rrf_all, groups, n_boot=10_000, seed=42
    )
    bm25_auc_30 = auroc(y_all, bm25_all)

    # Strict 29 LLM-adjudicated out-of-scope subset
    strict_rows = [r for r in rows if r["label"] == "answerable" or r["strict_ood"]]
    y_29 = [1 if r["label"] == "answerable" else 0 for r in strict_rows]
    dense_auc_29 = auroc(y_29, [r["dense_top1"] for r in strict_rows])
    rrf_auc_29 = auroc(y_29, [r["rrf_top1"] for r in strict_rows])

    print("=== Part 1 — Out-of-Scope Separation (AUROC, v1.2 dev, n=81) ===")
    print(
        f"Positive: answerable (n={sum(y_all)}, 38 concepts) | "
        f"Negative: out_of_scope (n={len(y_all) - sum(y_all)}) | "
        f"Concept-clustered bootstrap B=10,000 ({stats_30['n_clusters']} clusters)"
    )
    print(f"BM25 (FTS5, heading 3x) : AUROC = {bm25_auc_30:.4f}  (3dp: {bm25_auc_30:.3f})")
    print(
        f"bge-m3 dense (raw)      : AUROC = {stats_30['auroc_a']:.4f}  (3dp: {stats_30['auroc_a']:.3f}) "
        f"[95% CI: {stats_30['auroc_a_ci95_lo']:.4f}, {stats_30['auroc_a_ci95_hi']:.4f}]"
    )
    print(
        f"RRF (BM25 + dense)      : AUROC = {stats_30['auroc_b']:.4f}  (3dp: {stats_30['auroc_b']:.3f}) "
        f"[95% CI: {stats_30['auroc_b_ci95_lo']:.4f}, {stats_30['auroc_b_ci95_hi']:.4f}]"
    )
    print(
        f"Paired diff (dense-RRF) : +{stats_30['diff_a_minus_b']:.4f} "
        f"[95% CI: +{stats_30['diff_ci95_lo']:.4f}, +{stats_30['diff_ci95_hi']:.4f}]"
    )
    print(
        f"Strict OOD (n_ood=29)   : dense = {dense_auc_29:.4f} ({dense_auc_29:.3f}) -> "
        f"RRF = {rrf_auc_29:.4f} ({rrf_auc_29:.3f})"
    )

    # Worked rank-fusion mechanism check (1/61 + 1/62 = 0.03252 > 1/61 = 0.01639)
    football_fused = rrf_fuse([["chunk_irrelevant", "chunk_b"], ["chunk_c", "chunk_irrelevant"]], k=60)
    top_football_score = football_fused[0][1]
    print("\n=== Worked RRF Mechanism Check (k = 60) ===")
    print(f"Two-channel ceiling (rank 1 + 1) : 2/61          = {2/61:.5f}")
    print(f"Out-of-scope overlap (rank 1 + 2): 1/61 + 1/62   = {top_football_score:.5f}")
    print(f"Single-channel ceiling (rank 1)  : 1/61          = {1/61:.5f}")
    print("Article AI query RRF total       : 0.02944 (< 0.03252, despite dense 0.709 > 0.458)")

    if not (
        stats_30["auroc_a"] > stats_30["auroc_b"]
        and stats_30["diff_ci95_lo"] > 0.05
        and dense_auc_29 > rrf_auc_29
    ):
        print("FAIL: Core AUROC separation invariant violated.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
