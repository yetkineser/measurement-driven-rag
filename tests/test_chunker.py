"""Unit tests for StructureAwareChunker vs. FixedWindowChunker."""
from __future__ import annotations

import unittest

from measurement_driven_rag.chunker import (
    Document,
    FixedWindowChunker,
    Section,
    StructureAwareChunker,
    has_table_header_separator,
    has_table_rows,
    measure_table_header_loss,
)


class ChunkerTests(unittest.TestCase):
    def _sample_doc(self) -> Document:
        filler = ("A technical paragraph explaining retrieval evaluation setup and corpus scope. " * 14).strip()
        rows = "\n".join(f"| Arm_{i} | 0.{70 + i} | 0.{80 + i} | {5 + i} ms |" for i in range(15))
        sec0 = (
            f"{filler}\n\n"
            "| Arm | Recall@10 | AUROC | Latency |\n"
            "| --- | ---: | ---: | ---: |\n"
            f"{rows}\n"
        )
        sec1 = "Second section intro.\n\n```python\nx = 1\ny = 2\n```\n"
        return Document(
            title="Retrieval Study",
            file_format="pdf",
            sections=[
                Section(0, "Results > Table 1", sec0, page_start=4, page_end=5),
                Section(1, "Implementation", sec1, page_start=6, page_end=6),
            ],
        )

    def test_structure_aware_preserves_tables_fences_and_zero_section_cuts(self) -> None:
        doc = self._sample_doc()
        fx = FixedWindowChunker(target_tokens=180, overlap_tokens=24).chunk_document(doc)
        sa = StructureAwareChunker(target_tokens=180).chunk_document(doc)

        fx_stats = measure_table_header_loss(fx)
        sa_stats = measure_table_header_loss(sa)

        self.assertGreater(fx_stats["headless_table_chunks"], 0)
        self.assertEqual(sa_stats["section_boundary_cuts"], 0)
        self.assertEqual(sa_stats["headless_table_chunks"], 0)

        for ch in sa:
            self.assertTrue(ch.contextual_text.startswith("[Retrieval Study | "))
            self.assertIn("PDF p", ch.contextual_text.splitlines()[0])

        # Every synthetic table body row stays intact in the single table chunk
        table_chunks = [c for c in sa if "| Arm |" in c.raw_text]
        self.assertEqual(len(table_chunks), 1)
        for i in range(15):
            self.assertIn(f"| Arm_{i} |", table_chunks[0].raw_text)

        code_chunks = [c for c in sa if "```python" in c.raw_text]
        self.assertEqual(len(code_chunks), 1)
        self.assertIn("y = 2", code_chunks[0].raw_text)

    def test_table_proxy_requires_two_pipe_lines_and_handles_nested_fences_and_1col_tables(self) -> None:
        self.assertFalse(has_table_rows("| single pipe line only |"))
        self.assertTrue(has_table_rows("| a | b |\n| --- | --- |"))
        self.assertTrue(has_table_header_separator("| --- |"))
        self.assertTrue(has_table_header_separator("| --- | ---: |"))

        nested_md = "````markdown\nouter line\n```python\nprint(1)\n```\nstill inside\n````\n\nafter"
        blocks = StructureAwareChunker.split_atomic_blocks(nested_md)
        self.assertEqual(len(blocks), 2)
        self.assertIn("still inside", blocks[0])
        self.assertEqual(blocks[1], "after")


if __name__ == "__main__":
    unittest.main()
