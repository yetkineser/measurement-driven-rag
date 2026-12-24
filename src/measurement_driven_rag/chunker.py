"""Structure-aware vs. fixed-window chunking and table header integrity metrics."""
from __future__ import annotations

import re
from dataclasses import dataclass

# Matches single-column (`| --- |`) and multi-column Markdown table header separator rows
_TABLE_SEP_RE = re.compile(
    r"^\s*(?:\|\s*:?-{3,}:?\s*\|(?:\s*:?-{3,}:?\s*\|)*|\s*:?-{3,}:?\s*(?:\|\s*:?-{3,}:?\s*)+)\s*$"
)
_FENCE_OPEN_RE = re.compile(r"^(`{3,}|~{3,})")


@dataclass(frozen=True)
class Section:
    section_index: int
    heading_path: str
    markdown: str
    page_start: int | None = None
    page_end: int | None = None


@dataclass(frozen=True)
class Document:
    title: str
    sections: list[Section]
    file_format: str = "markdown"


@dataclass(frozen=True)
class ChunkRecord:
    strategy_id: str
    section_index: int
    chunk_index: int
    heading_path: str
    location_ref: str
    raw_text: str
    contextual_text: str
    approx_tokens: int
    crosses_section_boundary: bool = False


def estimate_tokens(text: str) -> int:
    return max(1, len(text) // 4)


def format_location_ref(doc: Document, sec: Section) -> str:
    if doc.file_format == "pdf" and sec.page_start is not None:
        if sec.page_end in (None, sec.page_start):
            return f"PDF p. {sec.page_start}"
        return f"PDF pp. {sec.page_start}-{sec.page_end}"
    return sec.heading_path


def has_table_rows(text: str) -> bool:
    """Return True when a chunk contains at least 2 pipe-delimited Markdown table lines."""
    pipe_lines = sum(
        1 for ln in text.splitlines() if ln.strip().startswith("|") and "|" in ln.strip()[1:]
    )
    return pipe_lines >= 2


def has_table_header_separator(text: str) -> bool:
    return any(_TABLE_SEP_RE.match(ln) for ln in text.splitlines())


def measure_table_header_loss(chunks: list[ChunkRecord]) -> dict[str, float | int]:
    """Proxy metric: share of table-containing chunks (>=2 pipe lines) missing the header separator."""
    table_chunks = [c for c in chunks if has_table_rows(c.raw_text)]
    headless = [c for c in table_chunks if not has_table_header_separator(c.raw_text)]
    section_cuts = sum(1 for c in chunks if c.crosses_section_boundary)
    total_tables = len(table_chunks)
    return {
        "total_chunks": len(chunks),
        "section_boundary_cuts": section_cuts,
        "section_cut_rate": (section_cuts / len(chunks)) if chunks else 0.0,
        "table_chunks": total_tables,
        "headless_table_chunks": len(headless),
        "table_header_loss_rate": (len(headless) / total_tables) if total_tables else 0.0,
    }


class FixedWindowChunker:
    """Baseline sliding-window chunker slicing across full document text without structure guards."""

    def __init__(self, target_tokens: int = 512, overlap_tokens: int = 64) -> None:
        self.target_chars = target_tokens * 4
        self.overlap_chars = overlap_tokens * 4
        self.strategy_id = f"fixed_{target_tokens}_{overlap_tokens}"

    def chunk_document(self, doc: Document) -> list[ChunkRecord]:
        spans: list[tuple[int, int, Section]] = []
        parts: list[str] = []
        cursor = 0
        for sec in doc.sections:
            txt = sec.markdown.strip()
            if not txt:
                continue
            if parts:
                parts.append("\n\n")
                cursor += 2
            start_c = cursor
            parts.append(txt)
            cursor += len(txt)
            spans.append((start_c, cursor, sec))

        full_text = "".join(parts)
        if not full_text:
            return []

        out: list[ChunkRecord] = []
        step = max(1, self.target_chars - self.overlap_chars)
        for pos in range(0, len(full_text), step):
            end_pos = min(len(full_text), pos + self.target_chars)
            piece = full_text[pos:end_pos].strip()
            if not piece:
                if end_pos >= len(full_text):
                    break
                continue
            overlapped = [sec for s_lo, s_hi, sec in spans if s_lo < end_pos and s_hi > pos]
            primary = overlapped[0] if overlapped else doc.sections[0]
            out.append(
                ChunkRecord(
                    strategy_id=self.strategy_id,
                    section_index=primary.section_index,
                    chunk_index=len(out),
                    heading_path=primary.heading_path,
                    location_ref=format_location_ref(doc, primary),
                    raw_text=piece,
                    contextual_text=piece,
                    approx_tokens=estimate_tokens(piece),
                    crosses_section_boundary=len(overlapped) > 1,
                )
            )
            if end_pos >= len(full_text):
                break
        return out


class StructureAwareChunker:
    """Simplified structure-aware chunker preserving pipe tables, fenced code blocks, and header prefix."""

    def __init__(self, target_tokens: int = 512) -> None:
        self.target_chars = target_tokens * 4
        self.strategy_id = f"struct_header_{target_tokens}"

    @staticmethod
    def split_atomic_blocks(md: str) -> list[str]:
        """Group fenced code blocks (respecting fence length) and pipe Markdown tables atomically."""
        lines = md.splitlines()
        blocks: list[str] = []
        cur: list[str] = []
        in_fence = False
        fence_char = ""
        fence_len = 0
        in_table = False

        for line in lines:
            stripped = line.strip()
            fence_match = _FENCE_OPEN_RE.match(stripped)
            if fence_match:
                marker_str = fence_match.group(1)
                marker = marker_str[0]
                if not in_fence:
                    if cur:
                        blocks.append("\n".join(cur).strip())
                        cur = []
                    in_fence = True
                    fence_char = marker
                    fence_len = len(marker_str)
                    cur.append(line)
                    continue
                if marker == fence_char and len(marker_str) >= fence_len and stripped == marker_str:
                    cur.append(line)
                    blocks.append("\n".join(cur).strip())
                    cur = []
                    in_fence = False
                    fence_char = ""
                    fence_len = 0
                    continue

            if in_fence:
                cur.append(line)
                continue

            is_table_line = stripped.startswith("|") and "|" in stripped[1:]
            if is_table_line:
                if not in_table and cur:
                    blocks.append("\n".join(cur).strip())
                    cur = []
                in_table = True
                cur.append(line)
                continue
            if in_table:
                blocks.append("\n".join(cur).strip())
                cur = []
                in_table = False

            if not stripped:
                if cur:
                    blocks.append("\n".join(cur).strip())
                    cur = []
            else:
                cur.append(line)

        if cur:
            blocks.append("\n".join(cur).strip())
        return [b for b in blocks if b]

    def chunk_document(self, doc: Document) -> list[ChunkRecord]:
        out: list[ChunkRecord] = []
        for sec in doc.sections:
            blocks = self.split_atomic_blocks(sec.markdown)
            if not blocks:
                continue
            loc = format_location_ref(doc, sec)
            if doc.file_format == "pdf":
                header_prefix = f"[{doc.title} | {sec.heading_path} | {loc}]\n"
            else:
                header_prefix = f"[{doc.title} | {sec.heading_path}]\n"

            buf: list[str] = []
            buf_len = 0

            def emit() -> None:
                nonlocal buf, buf_len
                if not buf:
                    return
                raw = "\n\n".join(buf).strip()
                ctx = header_prefix + raw
                out.append(
                    ChunkRecord(
                        strategy_id=self.strategy_id,
                        section_index=sec.section_index,
                        chunk_index=len(out),
                        heading_path=sec.heading_path,
                        location_ref=loc,
                        raw_text=raw,
                        contextual_text=ctx,
                        approx_tokens=estimate_tokens(ctx),
                        crosses_section_boundary=False,
                    )
                )
                buf = []
                buf_len = 0

            for blk in blocks:
                if buf and (buf_len + len(blk) > self.target_chars):
                    emit()
                if (
                    len(blk) > self.target_chars * 2
                    and not blk.startswith(("```", "~~~"))
                    and not blk.lstrip().startswith("|")
                ):
                    for pos in range(0, len(blk), self.target_chars):
                        sub = blk[pos : pos + self.target_chars].strip()
                        if sub:
                            buf = [sub]
                            buf_len = len(sub)
                            emit()
                else:
                    buf.append(blk)
                    buf_len += len(blk)
            emit()
        return out
