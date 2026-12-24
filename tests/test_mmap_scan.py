"""Unit tests for blocked float16 mmap exhaustive inner-product scanning."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
import numpy as np

from measurement_driven_rag.mmap_scan import build_normalized_float16_memmap, scan_exact_cosine


class MmapScanTests(unittest.TestCase):
    def test_block_4096_matches_block_32768_across_multiple_queries_and_edge_cases(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "vecs.npy"
            build_normalized_float16_memmap(p, n_rows=5_000, dim=64, seed=7)
            vecs = np.load(str(p), mmap_mode="r")
            rng = np.random.default_rng(99)
            qvs = rng.standard_normal((10, 64)).astype(np.float32)
            qvs /= np.linalg.norm(qvs, axis=1, keepdims=True)

            for i in range(len(qvs)):
                idx_big, sc_big = scan_exact_cosine(vecs, qvs[i], top_n=10, block=32_768)
                idx_blk, sc_blk = scan_exact_cosine(vecs, qvs[i], top_n=10, block=4_096)
                idx_tiny, sc_tiny = scan_exact_cosine(vecs, qvs[i], top_n=10, block=128)

                self.assertEqual(idx_big.tolist(), idx_blk.tolist())
                self.assertEqual(idx_big.tolist(), idx_tiny.tolist())
                np.testing.assert_allclose(sc_big, sc_blk, rtol=0, atol=1e-6)
                np.testing.assert_allclose(sc_big, sc_tiny, rtol=0, atol=1e-6)

            # Edge cases: top_n = 1 and top_n >= n
            idx_first, _ = scan_exact_cosine(vecs, qvs[0], top_n=10, block=32_768)
            idx1, _ = scan_exact_cosine(vecs, qvs[0], top_n=1, block=4_096)
            self.assertEqual(idx1.tolist(), [idx_first[0]])
            idx_all, _ = scan_exact_cosine(vecs[:12], qvs[0], top_n=50, block=5)
            self.assertEqual(len(idx_all), 12)

    def test_rejects_invalid_inputs(self) -> None:
        empty = np.empty((0, 4), dtype=np.float16)
        qv = np.ones(4, dtype=np.float32)
        with self.assertRaises(ValueError):
            scan_exact_cosine(empty, qv, top_n=5)
        with self.assertRaises(ValueError):
            scan_exact_cosine(np.ones((4, 4), dtype=np.float16), qv, top_n=0)
        with self.assertRaises(ValueError):
            scan_exact_cosine(np.ones((4, 4), dtype=np.float16), np.array([np.nan, 1.0, 0.0, 0.0], dtype=np.float32))
        with self.assertRaises(ValueError):
            scan_exact_cosine(np.ones((4, 4), dtype=np.float16), np.ones((4, 1), dtype=np.float32))


if __name__ == "__main__":
    unittest.main()
