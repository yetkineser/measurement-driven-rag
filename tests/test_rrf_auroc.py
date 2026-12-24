"""Unit & CI regression tests for tie-aware AUROC, RRF, and Part 1's 0.976 -> 0.797 result."""
from __future__ import annotations

import json
import unittest
from pathlib import Path

from measurement_driven_rag.rrf_auroc import (
    auroc,
    concept_clustered_bootstrap_auroc,
    rrf_fuse,
)

ROOT = Path(__file__).resolve().parents[1]


class RrfAurocTests(unittest.TestCase):
    def test_auroc_handles_perfect_random_ties_and_rejects_invalid_inputs(self) -> None:
        self.assertAlmostEqual(auroc([1, 1, 0, 0], [0.9, 0.8, 0.2, 0.1]), 1.0)
        self.assertAlmostEqual(auroc([1, 1, 0, 0], [0.1, 0.2, 0.8, 0.9]), 0.0)
        self.assertAlmostEqual(auroc([1, 0], [0.5, 0.5]), 0.5)

        with self.assertRaises(ValueError):
            auroc([1, 0], [float("nan"), 0.5])
        with self.assertRaises(ValueError):
            auroc([1, 2, 0], [0.9, 0.5, 0.1])

    def test_rrf_fuse_reproduces_worked_paradox_arithmetic(self) -> None:
        fused = rrf_fuse([["ood_chunk", "other_1"], ["other_2", "ood_chunk"]], k=60)
        self.assertEqual(fused[0][0], "ood_chunk")
        self.assertAlmostEqual(fused[0][1], 1 / 61 + 1 / 62, places=10)
        self.assertEqual(round(fused[0][1], 5), 0.03252)

    def test_part1_dev_scores_reproduce_exact_aurocs_and_concept_clustered_ci(self) -> None:
        payload = json.loads((ROOT / "results/part1/dev_81_scores.json").read_text(encoding="utf-8"))
        rows = payload["queries"]
        self.assertEqual(len(rows), 81)

        y = [1 if r["label"] == "answerable" else 0 for r in rows]
        groups = [str(r["concept_group"]) for r in rows]
        self.assertEqual(sum(y), 51)
        self.assertEqual(len(set(groups)), 68)  # 38 answerable concepts + 30 out-of-scope

        dense_auc = auroc(y, [r["dense_top1"] for r in rows])
        rrf_auc = auroc(y, [r["rrf_top1"] for r in rows])
        bm25_auc = auroc(y, [r["bm25_top1"] for r in rows])

        # Exact 1494/1530 = 0.9764705... -> 0.9765 (4dp) / 0.976 (3dp without double rounding)
        self.assertEqual(round(dense_auc, 4), 0.9765)
        self.assertEqual(f"{dense_auc:.3f}", "0.976")
        self.assertEqual(round(rrf_auc, 4), 0.7974)
        self.assertEqual(f"{rrf_auc:.3f}", "0.797")
        self.assertEqual(round(bm25_auc, 4), 0.7471)
        self.assertEqual(f"{bm25_auc:.3f}", "0.747")

        # Strict 29 LLM-adjudicated out-of-scope subset
        strict = [r for r in rows if r["label"] == "answerable" or r["strict_ood"]]
        y29 = [1 if r["label"] == "answerable" else 0 for r in strict]
        self.assertEqual(len(strict), 80)
        self.assertEqual(round(auroc(y29, [r["dense_top1"] for r in strict]), 4), 0.9784)
        self.assertEqual(round(auroc(y29, [r["rrf_top1"] for r in strict]), 4), 0.7911)

        # Concept-clustered paired bootstrap CI excludes zero cleanly
        boot = concept_clustered_bootstrap_auroc(
            y,
            [r["dense_top1"] for r in rows],
            [r["rrf_top1"] for r in rows],
            groups,
            n_boot=2_000,
            seed=42,
        )
        self.assertEqual(boot["n_clusters"], 68)
        self.assertGreater(boot["diff_ci95_lo"], 0.05)


if __name__ == "__main__":
    unittest.main()
