"""Boundary-aware chunker: SourceDocument -> list[Chunk] of ~[min_words, max_words].

Text is first exploded into paragraph *units*, each tagged with the strength of the
boundary that precedes it:

    3 = natural chapter start (TXT chapter / JSON chapter)
    2 = message start or scene break (* * *)
    1 = plain paragraph
    0 = sentence group inside an oversized paragraph

Two packing strategies:

* Natural chapters (TXT, JSON "chapters") with ``respect_chapters=True``:
  each chapter stays whole when it fits (<= max * 1.15); longer chapters are split into
  *balanced* parts (no tiny tails); chapters shorter than ``min * 0.6`` are merged forward.
* Chat streams (FictionLab, SillyTavern, ...) or ``respect_chapters=False``:
  greedy packing that flushes once ``min_words`` is reached and the next unit would
  overflow ``max_words``, preferring to cut at a message / scene boundary.

User "direction" notes are attached to the chunk containing the narrative they precede.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from lorerag.models import DIRECTION, Chunk, SourceDocument, count_words
from lorerag.state import segment_hash
from lorerag.textclean import is_scene_break, split_paragraphs, split_sentences

SOFT_MIN_RATIO = 0.6      # natural chapters / tails below min*0.6 are merged
FIT_RATIO = 1.15          # a natural chapter up to max*1.15 is kept whole
HARD_MAX_RATIO = 1.3      # greedy packing never exceeds max*1.3


@dataclass
class _Unit:
    text: str
    words: int
    score: int
    chapter_title: str | None = None
    ref: str = ""
    seg_hash: str = ""
    notes: list[str] = field(default_factory=list)


def _sentence_groups(paragraph: str, limit: int) -> list[str]:
    groups, buf, bw = [], [], 0
    for s in split_sentences(paragraph):
        w = count_words(s)
        if buf and bw + w > limit:
            groups.append(" ".join(buf))
            buf, bw = [], 0
        buf.append(s)
        bw += w
    if buf:
        groups.append(" ".join(buf))
    return groups


def _explode(doc: SourceDocument, max_words: int) -> tuple[list[_Unit], int]:
    units: list[_Unit] = []
    pending: list[str] = []
    last_chapter = object()
    for seg in doc.segments:
        if seg.kind == DIRECTION:
            pending.append(seg.text)
            continue
        pieces: list[tuple[str, int]] = []      # (text, intra-segment score)
        for p in split_paragraphs(seg.text):
            if count_words(p) > max_words // 2:
                groups = _sentence_groups(p, max_words // 2)
                pieces.append((groups[0], 1))
                pieces.extend((g, 0) for g in groups[1:])
            else:
                pieces.append((p, 1))
        for j, (text, score) in enumerate(pieces):
            if j == 0:
                new_chapter = seg.chapter_index is not None and seg.chapter_index != last_chapter
                score = 3 if new_chapter else 2
            elif is_scene_break(pieces[j - 1][0]):
                score = 2
            unit = _Unit(text=text, words=count_words(text), score=score,
                         chapter_title=seg.chapter_title, ref=seg.source_ref,
                         seg_hash=segment_hash(seg.text) if j == 0 else "")
            if j == 0 and pending:
                unit.notes, pending = pending, []
            units.append(unit)
        last_chapter = seg.chapter_index
    return units, len(pending)


def _words(units: list[_Unit]) -> int:
    return sum(u.words for u in units)


def _split_balanced(units: list[_Unit], max_words: int) -> list[list[_Unit]]:
    total = _words(units)
    if total <= max_words * FIT_RATIO:
        return [units]
    n = math.ceil(total / max_words)
    target = total / n
    parts: list[list[_Unit]] = []
    buf: list[_Unit] = []
    bw = 0
    for u in units:
        if buf and len(parts) < n - 1 and u.score >= 1:
            at_scene = u.score >= 2 and bw >= target * 0.85
            if at_scene or bw + u.words / 2 > target:
                parts.append(buf)
                buf, bw = [], 0
        buf.append(u)
        bw += u.words
    parts.append(buf)
    return parts


def _pack_natural(units: list[_Unit], min_words: int, max_words: int) -> list[list[_Unit]]:
    chapters: list[list[_Unit]] = []
    for u in units:
        if u.score == 3 or not chapters:
            chapters.append([])
        chapters[-1].append(u)

    soft_min = min_words * SOFT_MIN_RATIO
    result: list[list[_Unit]] = []
    carry: list[_Unit] = []
    for ch in chapters:
        for part in _split_balanced(ch, max_words):
            carry.extend(part)
            if _words(carry) >= soft_min:
                result.append(carry)
                carry = []
    if carry:
        if result and _words(carry) < soft_min:
            result[-1].extend(carry)
        else:
            result.append(carry)
    return result


def _pack_greedy(units: list[_Unit], min_words: int, max_words: int) -> list[list[_Unit]]:
    result: list[list[_Unit]] = []
    buf: list[_Unit] = []
    bw = 0
    for u in units:
        if buf and bw + u.words > max_words and bw >= min_words:
            cut = len(buf)
            if u.score < 2:   # mid-message: try to cut at the last message/scene boundary
                for i in range(len(buf) - 1, 0, -1):
                    if buf[i].score >= 2 and _words(buf[:i]) >= min_words:
                        cut = i
                        break
            result.append(buf[:cut])
            buf = buf[cut:]
            bw = _words(buf)
        elif buf and bw + u.words > max_words * HARD_MAX_RATIO and u.score >= 1:
            result.append(buf)
            buf, bw = [], 0
        buf.append(u)
        bw += u.words
    if buf:
        tail = _words(buf)
        if result and tail < min_words:
            combined = result.pop() + buf
            total = _words(combined)
            if total <= max_words * 1.4 or total < 2 * min_words:
                result.append(combined)           # short tail: merge into previous chunk
            else:
                result.extend(_split_in_two(combined))   # rebalance: two chunks >= min
        else:
            result.append(buf)
    return result


def _split_in_two(units: list[_Unit]) -> list[list[_Unit]]:
    """Split at the boundary closest to the middle, preferring message/scene boundaries."""
    half = _words(units) / 2
    best, best_cost, running = 1, float("inf"), 0
    for i in range(1, len(units)):
        running += units[i - 1].words
        if units[i].score < 1:
            continue
        cost = abs(running - half) - (half * 0.15 if units[i].score >= 2 else 0)
        if cost < best_cost:
            best, best_cost = i, cost
    return [units[:best], units[best:]]


def _to_chunk(index: int, units: list[_Unit]) -> Chunk:
    texts = [u.text for u in units]
    while texts and is_scene_break(texts[-1]):
        texts.pop()
    while texts and is_scene_break(texts[0]):
        texts.pop(0)
    prose = "\n\n".join(texts)
    notes = [n for u in units for n in u.notes]
    refs = list(dict.fromkeys(u.ref for u in units if u.ref))
    hashes = list(dict.fromkeys(u.seg_hash for u in units if u.seg_hash))
    title = next((u.chapter_title for u in units if u.chapter_title), None)
    return Chunk(
        index=index, prose=prose, notes=notes, words=count_words(prose),
        title_hint=title, source_refs=refs, segment_hashes=hashes,
    )


def build_chunks(
    doc: SourceDocument,
    min_words: int = 1000,
    max_words: int = 1500,
    respect_chapters: bool = True,
    start_index: int = 1,
) -> list[Chunk]:
    if max_words < min_words:
        max_words = min_words + 500
    units, trailing_notes = _explode(doc, max_words)
    doc.report["trailing_direction_notes"] = trailing_notes
    if respect_chapters and doc.has_natural_chapters:
        groups = _pack_natural(units, min_words, max_words)
    else:
        if not respect_chapters:
            for u in units:
                u.score = min(u.score, 2)
        groups = _pack_greedy(units, min_words, max_words)
    return [_to_chunk(i, g) for i, g in enumerate((g for g in groups if g), start=start_index)]
