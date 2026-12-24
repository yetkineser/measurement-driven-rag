"""Measurement-Driven RAG: reproducible retrieval, chunking, and scan utilities."""

from measurement_driven_rag.chunker import (
    ChunkRecord,
    Document,
    FixedWindowChunker,
    Section,
    StructureAwareChunker,
    measure_table_header_loss,
)
from measurement_driven_rag.mmap_scan import (
    build_normalized_float16_memmap,
    scan_exact_cosine,
)
from measurement_driven_rag.rrf_auroc import (
    auroc,
    concept_clustered_bootstrap_auroc,
    paired_bootstrap_auroc_diff,
    rrf_fuse,
)

__all__ = [
    "ChunkRecord",
    "Document",
    "FixedWindowChunker",
    "Section",
    "StructureAwareChunker",
    "auroc",
    "build_normalized_float16_memmap",
    "concept_clustered_bootstrap_auroc",
    "measure_table_header_loss",
    "paired_bootstrap_auroc_diff",
    "rrf_fuse",
    "scan_exact_cosine",
]
