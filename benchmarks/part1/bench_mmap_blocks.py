#!/usr/bin/env python3
"""Synthetic local benchmark: blocked float16 mmap exhaustive inner-product scan (block=32768 vs 4096).

Creates a temporary synthetic L2-normalized float16 matrix matching Part 1's corpus shape
(default 32,209 x 1,024 = 62.91 MiB), runs each block size in an isolated subprocess to measure
peak RSS (Linux `/proc/self/status` VmHWM; macOS `ru_maxrss`) and p50 latency, and verifies
identical top-10 outputs across every query (40/40 by default) plus lower peak RSS at full scale.
"""
from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
try:
    from measurement_driven_rag.mmap_scan import (
        build_normalized_float16_memmap,
        scan_exact_cosine,
    )
except ImportError:
    sys.path.insert(0, str(ROOT / "src"))
    from measurement_driven_rag.mmap_scan import (
        build_normalized_float16_memmap,
        scan_exact_cosine,
    )


def _peak_rss_mib() -> float:
    """Read per-process peak RSS in MiB without Linux parent-process inheritance."""
    if sys.platform.startswith("linux"):
        status_path = Path("/proc/self/status")
        if status_path.is_file():
            for line in status_path.read_text(encoding="utf-8").splitlines():
                if line.startswith("VmHWM:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        return float(parts[1]) / 1024.0
    import resource

    rss_raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return (rss_raw / (1024 * 1024)) if sys.platform == "darwin" else (rss_raw / 1024.0)


def _worker(npy_path: Path, block: int, queries: int, top_n: int) -> None:
    vecs = np.load(str(npy_path), mmap_mode="r")
    rng = np.random.default_rng(123)
    qvs = rng.standard_normal((queries, vecs.shape[1]), dtype=np.float32)
    qvs /= np.linalg.norm(qvs, axis=1, keepdims=True)

    # Warm-up
    scan_exact_cosine(vecs, qvs[0], top_n=top_n, block=block)
    lat_ms: list[float] = []
    all_idx: list[list[int]] = []
    all_scores: list[list[float]] = []
    for i in range(queries):
        t0 = time.perf_counter()
        idx_i, sc_i = scan_exact_cosine(vecs, qvs[i], top_n=top_n, block=block)
        lat_ms.append((time.perf_counter() - t0) * 1000.0)
        all_idx.append(idx_i.tolist())
        all_scores.append([round(float(x), 6) for x in sc_i])

    print(
        json.dumps(
            {
                "block": block,
                "p50_ms": round(statistics.median(lat_ms), 2),
                "peak_rss_mib": round(_peak_rss_mib(), 1),
                "all_topn_idx": all_idx,
                "all_topn_scores": all_scores,
            }
        )
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Benchmark blocked float16 mmap exhaustive scan (synthetic vectors).")
    ap.add_argument("--rows", type=int, default=32_209)
    ap.add_argument("--dim", type=int, default=1_024)
    ap.add_argument("--queries", type=int, default=40)
    ap.add_argument("--top-n", type=int, default=10)
    ap.add_argument("--_worker-npy", type=Path, default=None, help=argparse.SUPPRESS)
    ap.add_argument("--_worker-block", type=int, default=4_096, help=argparse.SUPPRESS)
    args = ap.parse_args(argv)

    if args._worker_npy is not None:
        _worker(args._worker_npy, args._worker_block, args.queries, args.top_n)
        return 0

    with tempfile.TemporaryDirectory() as td:
        npy_path = Path(td) / "vecs_f16.npy"
        build_normalized_float16_memmap(npy_path, n_rows=args.rows, dim=args.dim)
        size_mib = npy_path.stat().st_size / (1024 * 1024)
        print(
            f"=== Synthetic float16 mmap Exhaustive Scan Benchmark "
            f"({args.rows:,} x {args.dim:,}, {size_mib:.2f} MiB, {args.queries} queries, top-{args.top_n}) ==="
        )

        results = []
        for block in (32_768, 4_096):
            proc = subprocess.run(
                [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    "--queries",
                    str(args.queries),
                    "--top-n",
                    str(args.top_n),
                    "--_worker-npy",
                    str(npy_path),
                    "--_worker-block",
                    str(block),
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            res = json.loads(proc.stdout.strip())
            results.append(res)
            print(
                f"block={res['block']:<5d} | p50 = {res['p50_ms']:>5.2f} ms | "
                f"peak RSS = {res['peak_rss_mib']:>6.1f} MiB | q0_top5={res['all_topn_idx'][0][:5]}"
            )

        idx_equal = results[0]["all_topn_idx"] == results[1]["all_topn_idx"]
        scores_close = bool(
            np.allclose(results[0]["all_topn_scores"], results[1]["all_topn_scores"], rtol=0, atol=1e-5)
        )
        exact_match = idx_equal and scores_close
        print(
            f"All-{args.queries}-query top-{args.top_n} parity (block=32768 vs block=4096): "
            f"{exact_match} (indices_equal={idx_equal}, scores_atol_1e-5={scores_close})"
        )
        if not exact_match:
            return 1

        if args.rows >= 32_000 and args.dim >= 1_024:
            rss_drop = results[1]["peak_rss_mib"] < results[0]["peak_rss_mib"]
            print(
                f"Full-scale peak RSS reduction (block=4096 < block=32768): "
                f"{rss_drop} ({results[0]['peak_rss_mib']} -> {results[1]['peak_rss_mib']} MiB)"
            )
            if not rss_drop:
                return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
