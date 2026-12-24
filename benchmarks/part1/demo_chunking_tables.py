#!/usr/bin/env python3
"""Synthetic mechanism demo: FixedWindow (256/32) vs. StructureAware (256) on a sample table report.

Illustrates how fixed-size character windows slice Markdown tables mid-row and cross section
boundaries, while structure-aware chunking keeps pipe tables intact with deterministic header
prefixes. Uses a compact synthetic technical report (does not reproduce the 658-document corpus's
23.8% -> 3.4% headless-table measurement).
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
try:
    from measurement_driven_rag.chunker import (
        Document,
        FixedWindowChunker,
        Section,
        StructureAwareChunker,
        measure_table_header_loss,
    )
except ImportError:
    sys.path.insert(0, str(ROOT / "src"))
    from measurement_driven_rag.chunker import (
        Document,
        FixedWindowChunker,
        Section,
        StructureAwareChunker,
        measure_table_header_loss,
    )


def build_sample_document() -> Document:
    intro = (
        "Retrieval benchmarks often report latency, memory, and ranking quality in wide comparison tables. "
        "When a naive character window lands mid-table, numeric rows are detached from their column headers.\n\n"
    ) * 6
    table_rows = "\n".join(
        f"| Model_{i:02d} | 4 vCPU | {1.2 + i * 0.25:.2f} s | {900 + i * 45} MB | 0.{710 + i:03d} | Apache-2.0 |"
        for i in range(1, 22)
    )
    sec1_md = (
        intro
        + "| Model | Hardware | Median Latency | Peak RAM | nDCG@5 | License |\n"
        + "| --- | --- | ---: | ---: | ---: | --- |\n"
        + table_rows
    )
    sec2_md = (
        "Once vector count grows into the hundreds of thousands, pre-filtered servers and HNSW indexes "
        "replace brute-force scanning.\n\n"
        "```python\n"
        "block = 4096\n"
        "for start in range(0, n, block):\n"
        "    scores[start:start+block] = vecs[start:start+block].astype(np.float32) @ qv\n"
        "```"
    )
    return Document(
        title="Sample Retrieval Benchmark Report",
        file_format="pdf",
        sections=[
            Section(0, "3 > Reranker Latency & Licensing", sec1_md, page_start=7, page_end=8),
            Section(1, "4 > Scaling Boundaries", sec2_md, page_start=9, page_end=9),
        ],
    )


def main() -> int:
    doc = build_sample_document()
    fx = FixedWindowChunker(target_tokens=256, overlap_tokens=32).chunk_document(doc)
    sa = StructureAwareChunker(target_tokens=256).chunk_document(doc)

    fx_m = measure_table_header_loss(fx)
    sa_m = measure_table_header_loss(sa)

    print("=== Chunking Integrity Demo (Synthetic Technical Report, 256/32 window) ===")
    print(
        f"FixedWindow    : chunks={fx_m['total_chunks']} | section_cuts={fx_m['section_boundary_cuts']} "
        f"| headless_tables={fx_m['headless_table_chunks']}/{fx_m['table_chunks']} ({fx_m['table_header_loss_rate']*100:.1f}%)"
    )
    print(
        f"StructureAware : chunks={sa_m['total_chunks']} | section_cuts={sa_m['section_boundary_cuts']} "
        f"| headless_tables={sa_m['headless_table_chunks']}/{sa_m['table_chunks']} ({sa_m['table_header_loss_rate']*100:.1f}%)"
    )
    print("\n--- Example StructureAware Chunk Prefix + Intact Table Header ---")
    table_chunk = next(c for c in sa if "| Model |" in c.raw_text)
    for ln in table_chunk.contextual_text.splitlines()[:5]:
        print(" ", ln)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
