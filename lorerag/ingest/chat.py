"""Shared helpers for chat-style sources (FictionLab, SillyTavern, generic JSON)."""

from __future__ import annotations

from pathlib import Path

from lorerag.ingest.dedupe import collapse_retries
from lorerag.models import Segment, SourceDocument
from lorerag.textclean import normalize_text, strip_chat_artifacts


def build_chat_document(
    raw: list[Segment],
    *,
    title: str,
    fmt: str,
    path: Path,
    metadata: dict | None = None,
    skipped: int = 0,
    dedupe: bool = True,
) -> SourceDocument:
    cleaned: list[Segment] = []
    empty = 0
    for seg in raw:
        seg.text = normalize_text(strip_chat_artifacts(seg.text))
        if not seg.text:
            empty += 1
            continue
        cleaned.append(seg)

    dropped = 0
    if dedupe:
        cleaned, dropped = collapse_retries(cleaned)

    doc = SourceDocument(title=title, fmt=fmt, path=str(path), segments=cleaned, metadata=metadata or {})
    doc.report = {
        "raw_records": len(raw) + skipped,
        "skipped_records": skipped,
        "empty_records": empty,
        "duplicates_collapsed": dropped,
        "narrative_segments": len(doc.narrative),
        "direction_notes": len(doc.directions),
        "narrative_words": doc.narrative_words,
    }
    return doc
