"""Fallback adapter for any other JSON shape.

Handles, in order:
  * {"chapters": [{"title", "content"|"text"}, ...]} or a list of such objects
  * a list of plain strings (each string = a narrative block)
  * any (nested) list of message dicts with a text-like key and an optional role-like key
    (OpenAI/Ollama/Kobold/Agnai/Chub style exports, multi-part content arrays, ...)
"""

from __future__ import annotations

from pathlib import Path

from lorerag.ingest.chat import build_chat_document
from lorerag.models import DIRECTION, NARRATIVE, Segment, SourceDocument
from lorerag.textclean import normalize_text

TEXT_KEYS = ("content", "text", "mes", "message", "body", "value", "prose")
ROLE_KEYS = ("role", "sender", "author", "speaker", "from", "type")
USER_ROLES = {"user", "human", "player", "you", "me", "author_note", "prompt"}
SKIP_ROLES = {"system", "tool", "function", "developer", "meta"}
TITLE_KEYS = ("title", "name", "chapter", "heading")


def _text_of(obj) -> str:
    if isinstance(obj, str):
        return obj
    if isinstance(obj, list):  # multi-part content: [{"type":"text","text":...}, "..."]
        return "\n".join(_text_of(p) for p in obj if _text_of(p))
    if isinstance(obj, dict):
        for k in TEXT_KEYS:
            if k in obj and isinstance(obj[k], (str, list)):
                return _text_of(obj[k])
    return ""


def _is_message_list(lst) -> bool:
    dicts = [x for x in lst[:20] if isinstance(x, dict)]
    return bool(dicts) and sum(1 for d in dicts if any(k in d for k in TEXT_KEYS)) >= max(1, len(dicts) // 2)


def _find_message_list(data, depth: int = 0):
    """Return the largest list of message-like dicts anywhere in the structure."""
    best = None
    if depth > 6:
        return None
    if isinstance(data, list):
        if _is_message_list(data):
            best = data
        for item in data[:50]:
            cand = _find_message_list(item, depth + 1)
            if cand is not None and (best is None or len(cand) > len(best)):
                best = cand
    elif isinstance(data, dict):
        for v in data.values():
            cand = _find_message_list(v, depth + 1)
            if cand is not None and (best is None or len(cand) > len(best)):
                best = cand
    return best


def _role_kind(msg: dict) -> str | None:
    if "is_user" in msg:
        return DIRECTION if msg["is_user"] else NARRATIVE
    for k in ROLE_KEYS:
        if k in msg and isinstance(msg[k], str):
            role = msg[k].strip().lower()
            if role in SKIP_ROLES:
                return None
            return DIRECTION if role in USER_ROLES else NARRATIVE
    return NARRATIVE


def _chapters_doc(chapters: list, path: Path, title: str) -> SourceDocument:
    segs: list[Segment] = []
    for i, ch in enumerate(chapters, start=1):
        text = normalize_text(_text_of(ch))
        if not text:
            continue
        ch_title = None
        if isinstance(ch, dict):
            ch_title = next((str(ch[k]) for k in TITLE_KEYS if isinstance(ch.get(k), (str, int))), None)
        segs.append(Segment(text=text, chapter_index=i, chapter_title=ch_title, source_ref=f"chapter:{i}"))
    doc = SourceDocument(title=title, fmt="json-chapters", path=str(path), segments=segs)
    doc.report = {"chapters": len(segs), "narrative_words": doc.narrative_words}
    return doc


def load(data, path: Path, dedupe: bool = True) -> SourceDocument:
    title = path.stem
    if isinstance(data, dict):
        title = str(data.get("title") or data.get("name") or title)
        if isinstance(data.get("chapters"), list):
            return _chapters_doc(data["chapters"], path, title)

    if isinstance(data, list) and data and all(isinstance(x, str) for x in data):
        segs = [Segment(text=x, source_ref=f"item:{i}") for i, x in enumerate(data)]
        return build_chat_document(segs, title=title, fmt="json-strings", path=path, dedupe=dedupe)

    if isinstance(data, list) and data and all(
        isinstance(x, dict) and any(k in x for k in TITLE_KEYS) and not any(k in x for k in ROLE_KEYS)
        for x in data[:5]
    ):
        return _chapters_doc(data, path, title)

    msgs = _find_message_list(data)
    if not msgs:
        raise ValueError(f"Could not find story text in JSON file: {path}")

    raw: list[Segment] = []
    skipped = 0
    for i, m in enumerate(msgs):
        if not isinstance(m, dict):
            skipped += 1
            continue
        kind = _role_kind(m)
        if kind is None:
            skipped += 1
            continue
        raw.append(Segment(text=_text_of(m), kind=kind, speaker=str(m.get("name") or "") or None, source_ref=f"msg:{i}"))
    return build_chat_document(raw, title=title, fmt="json", path=path, skipped=skipped, dedupe=dedupe)
