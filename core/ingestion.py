"""
Parses arbitrary uploaded files into plain text, then chunks them for
embedding. Designed to preserve structure where it matters for security
review (e.g. keep config blocks / code functions together where possible).
"""
import os
import csv
import json
import re
from typing import Dict, List, Tuple, Union

import pymupdf
import docx
import pptx
import openpyxl

from .config import settings


CODE_EXTENSIONS = {
    ".py", ".js", ".ts", ".go", ".java", ".c", ".cpp", ".rb", ".php",
    ".yaml", ".yml", ".json", ".conf", ".cfg", ".ini", ".sh", ".tf",
    ".env", ".xml", ".sql", ".log",
}


def extract_text(file_path: str) -> str:
    ext = os.path.splitext(file_path)[1].lower()

    if ext == ".pdf":
        return _extract_pdf(file_path)
    if ext == ".docx":
        return _extract_docx(file_path)
    if ext == ".pptx":
        return _extract_pptx(file_path)
    if ext in (".xlsx", ".xlsm"):
        return _extract_xlsx(file_path)
    if ext == ".csv":
        return _extract_csv(file_path)
    if ext in CODE_EXTENSIONS or ext in (".txt", ".md"):
        return _extract_plaintext(file_path)

    # Fallback: try plaintext decode, otherwise refuse
    try:
        return _extract_plaintext(file_path)
    except UnicodeDecodeError:
        raise ValueError(f"Unsupported or binary file type: {ext}")


def _extract_pdf(path: str) -> str:
    text_parts = []
    with pymupdf.open(path) as doc:
        for page_num, page in enumerate(doc, start=1):
            text_parts.append(f"\n--- Page {page_num} ---\n{page.get_text()}")
    return "".join(text_parts)


def _extract_docx(path: str) -> str:
    d = docx.Document(path)
    parts = [p.text for p in d.paragraphs if p.text.strip()]
    for table in d.tables:
        for row in table.rows:
            parts.append(" | ".join(cell.text for cell in row.cells))
    return "\n".join(parts)


def _extract_pptx(path: str) -> str:
    prs = pptx.Presentation(path)
    parts = []
    for i, slide in enumerate(prs.slides, start=1):
        slide_text = [f"\n--- Slide {i} ---"]
        for shape in slide.shapes:
            if shape.has_text_frame:
                slide_text.append(shape.text_frame.text)
            if shape.has_table:
                for row in shape.table.rows:
                    slide_text.append(" | ".join(c.text for c in row.cells))
        parts.append("\n".join(slide_text))
    return "\n".join(parts)


def _extract_xlsx(path: str) -> str:
    wb = openpyxl.load_workbook(path, data_only=True)
    parts = []
    for sheet in wb.worksheets:
        parts.append(f"\n--- Sheet: {sheet.title} ---")
        for row in sheet.iter_rows(values_only=True):
            if any(cell is not None for cell in row):
                parts.append(" | ".join("" if c is None else str(c) for c in row))
    return "\n".join(parts)


def _extract_csv(path: str) -> str:
    parts = []
    with open(path, newline="", encoding="utf-8", errors="ignore") as f:
        reader = csv.reader(f)
        for row in reader:
            parts.append(" | ".join(row))
    return "\n".join(parts)


def _extract_plaintext(path: str) -> str:
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        return f.read()


def _split_oversized(text: str, size: int, count) -> List[Tuple[str, str]]:
    """Breaks one block larger than `size` tokens into (joiner, piece) pairs,
    each piece within `size`, cutting at line boundaries first, then word
    boundaries, and only as a last resort inside a single over-long token
    run (minified JSON, base64). `joiner` is the separator that preceded the
    piece in the original text, so joined pieces stay verbatim."""
    for sep in ("\n", " "):
        parts = text.split(sep)
        if len(parts) < 2:
            continue
        out: List[Tuple[str, str]] = []
        current: List[str] = []
        current_tokens = 0
        for part in parts:
            part_tokens = count(part)
            if part_tokens > size:
                if current:
                    out.append((sep, sep.join(current)))
                    current, current_tokens = [], 0
                nested = _split_oversized(part, size, count)
                if nested:
                    nested[0] = (sep, nested[0][1])
                out.extend(nested)
                continue
            if current and current_tokens + part_tokens + 1 > size:
                out.append((sep, sep.join(current)))
                current, current_tokens = [], 0
            current.append(part)
            current_tokens += part_tokens + (1 if len(current) > 1 else 0)
        if current:
            out.append((sep, sep.join(current)))
        return out
    total = max(1, count(text))
    step = max(1, (len(text) * size) // total)
    return [("", text[i:i + step]) for i in range(0, len(text), step)]


def _overlap_tail(text: str, overlap: int, count) -> str:
    """Trailing whole lines (or, failing that, whole words) of `text` that fit
    in `overlap` tokens. Never cuts mid-word: returns "" instead."""
    if overlap <= 0:
        return ""
    for sep in ("\n", " "):
        parts = text.split(sep)
        if len(parts) < 2:
            continue
        kept: List[str] = []
        used = 0
        for part in reversed(parts):
            part_tokens = count(part)
            if used + part_tokens > overlap:
                break
            kept.append(part)
            used += part_tokens + 1
        if any(p.strip() for p in kept):
            return sep.join(reversed(kept)).strip()
    return ""


def chunk_text(
    text: str,
    chunk_size_tokens: int = None,
    overlap_tokens: int = None,
) -> List[str]:
    """Token-aware sliding-window chunking, measured with the embedding
    model's own tokenizer so every chunk fits its input window. Splits on
    paragraph boundaries where possible; an oversized paragraph (a config or
    JSON file without blank lines, a long log) is split at line, then word
    boundaries. The overlap carried into the next chunk is made of whole
    lines or words from the end of the previous chunk."""
    from .embeddings import count_embedding_tokens as count

    chunk_size_tokens = chunk_size_tokens or settings.chunk_size_tokens
    overlap_tokens = overlap_tokens or settings.chunk_overlap_tokens
    overlap_tokens = max(0, min(overlap_tokens, chunk_size_tokens // 2))
    unit_limit = max(16, chunk_size_tokens - overlap_tokens)

    units: List[Tuple[str, str]] = []
    for para in text.split("\n\n"):
        if not para.strip():
            continue
        if count(para) <= unit_limit:
            units.append(("\n\n", para))
            continue
        pieces = _split_oversized(para, unit_limit, count)
        for i, (joiner, piece) in enumerate(pieces):
            units.append(("\n\n" if i == 0 else joiner, piece))

    chunks: List[str] = []
    current = ""
    current_tokens = 0
    for joiner, unit in units:
        unit_tokens = count(unit)
        if current and current_tokens + unit_tokens > chunk_size_tokens:
            chunks.append(current.strip())
            current = _overlap_tail(current, overlap_tokens, count)
            current_tokens = count(current) if current else 0
        if current:
            current = current + joiner + unit
            current_tokens += unit_tokens + 1
        else:
            current = unit
            current_tokens = unit_tokens
    if current.strip():
        chunks.append(current.strip())
    return [c for c in chunks if c.strip()]


_PAGE_MARKER_RE = re.compile(r"^--- (Page \d{1,4}|Slide \d{1,4}|Sheet: [^\n-]{0,200}?) ---\s*$", re.MULTILINE)

_SANITIZE_RE = re.compile(r"[\r\n\x00-\x1f]+")


def _sanitize_source_name(name: str) -> str:
    """Filenames end up verbatim inside prompt context blocks and reports;
    strip control characters and cap length so a crafted filename cannot
    forge provenance or break rendering."""
    cleaned = _SANITIZE_RE.sub(" ", name or "").strip()
    return cleaned[:120]


def _page_span_label(text: str, start: int, end: int, markers: list = None) -> str:
    """Label for the marker(s) a chunk overlaps, e.g. 'pages 3-4'. The
    markers list is precomputed once per document by the caller."""
    labels = []
    for match in (markers if markers is not None else _PAGE_MARKER_RE.finditer(text)):
        if match.end() <= start:
            continue
        if match.start() >= end:
            break
        labels.append(_sanitize_source_name(match.group(1)))
    if not labels:
        return ""
    if len(labels) == 1:
        label = labels[0]
        if label.startswith("Page "):
            return f"page {label[5:]}"
        if label.startswith("Slide "):
            return f"slide {label[6:]}"
        return label.lower()
    kinds = {label.split(" ")[0] for label in labels}
    numbers = [label.split(" ")[1] for label in labels]
    if kinds == {"Page"}:
        return f"pages {numbers[0]}-{numbers[-1]}"
    if kinds == {"Slide"}:
        return f"slides {numbers[0]}-{numbers[-1]}"
    return ", ".join(label.lower() for label in labels)


def chunk_text_enriched(
    text: str,
    filename: str,
    return_meta: bool = False,
) -> Union[List[str], Tuple[List[str], List[Dict]]]:
    """chunk_text() plus a self-describing header per chunk, e.g.
    '[From nginx.conf — pages 3-4]'. PDF/slide/sheet markers survive text
    extraction but are lost by chunking today; the header keeps every chunk
    traceable to its source span, which also helps the map-reduce report
    path where batches are read without retrieval context. Markers are
    scanned once per document (not per chunk) and the filename is sanitized
    before it enters prompt context.

    With return_meta=True also returns, per chunk, best-effort provenance
    for the chunk body inside the ORIGINAL text: {"start_char", "end_char",
    "page_label"} (labels are the bracketed source label without the
    filename decoration; "" when no markers). Chunks are located by
    forward-anchored prefix search from the previous chunk's end, so exact
    spans degrade to best-effort where overlap-reconstruction or hard-split
    overlap makes verbatim location structurally impossible."""
    filename = _sanitize_source_name(filename)
    chunks = chunk_text(text)
    markers = list(_PAGE_MARKER_RE.finditer(text))
    last_marker_end = markers[-1].end() if markers else 0
    enriched = []
    metas: List[Dict] = []
    cursor = 0
    for chunk in chunks:
        if markers:
            start = text.find(chunk[:80], cursor)
        else:
            start = text.find(chunk[:80], cursor, cursor + max(len(chunk) + 4, 8192) + 2)
        if start == -1:
            start = cursor
        end = start + len(chunk)
        cursor = end
        label = ""
        if markers:
            label = _page_span_label(text, start, end, markers)
            if not label and start < last_marker_end:
                # chunk sits between markers (leading intro) or trailing overlap;
                # attribute it to the nearest preceding marker
                label = _page_span_label(text, last_marker_end - 1, last_marker_end, markers)
        header = f"[From {filename} — {label}]" if label else f"[From {filename}]"
        enriched.append(f"{header}\n{chunk}")
        metas.append({"start_char": start, "end_char": end, "page_label": label})
    if return_meta:
        return enriched, metas
    return enriched
