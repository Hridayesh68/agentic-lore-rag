"""Collapse regenerated / retried turns that chat UIs leave in their exports."""

from __future__ import annotations

import difflib

from lorerag.models import DIRECTION, NARRATIVE, Segment


def _norm(text: str) -> str:
    return " ".join(text.split()).lower()


def is_near_duplicate(a: str, b: str) -> bool:
    a_n, b_n = _norm(a), _norm(b)
    if not a_n or not b_n:
        return False
    if a_n == b_n:
        return True
    # Regenerations usually share an identical opening (>= 60 of the first 120 chars).
    prefix = min(120, len(a_n), len(b_n))
    if prefix >= 60 and a_n[:prefix] == b_n[:prefix]:
        return True
    return difflib.SequenceMatcher(None, a_n[:400], b_n[:400]).ratio() >= 0.88


def collapse_retries(segments: list[Segment]) -> tuple[list[Segment], int]:
    """Return (deduplicated_segments, dropped_count).

    Rules (newest / longest version always wins, since that is what the author kept):
      1. Consecutive near-duplicate turns of the same kind are merged.
      2. Pattern narrative(A) -> direction(U) -> narrative(A') with A ~ A' is a
         regenerate: A is replaced by A' and U is moved *before* it, because U is
         the direction that produced the kept version.
    """
    dropped = 0
    step1: list[Segment] = []
    for seg in segments:
        prev = step1[-1] if step1 else None
        if prev and prev.kind == seg.kind and is_near_duplicate(prev.text, seg.text):
            if len(seg.text) >= len(prev.text):
                step1[-1] = seg
            dropped += 1
            continue
        step1.append(seg)

    out: list[Segment] = []
    for seg in step1:
        if (
            seg.kind == NARRATIVE
            and len(out) >= 2
            and out[-1].kind == DIRECTION
            and out[-2].kind == NARRATIVE
            and is_near_duplicate(out[-2].text, seg.text)
        ):
            direction = out.pop()
            out.pop()                      # drop the older narrative version
            out.extend([direction, seg])
            dropped += 1
            continue
        out.append(seg)
    return out, dropped
