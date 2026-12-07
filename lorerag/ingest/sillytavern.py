"""SillyTavern chat export adapter (.jsonl native export and .json variants).

Native .jsonl export:
  line 1 : {"user_name", "character_name", "create_date", "chat_metadata": {...}}
  line 2+: {"name", "is_user", "is_system", "send_date", "mes", "swipes", "extra"}
``mes`` always holds the swipe the user selected, so swipes are ignored.
``is_system`` messages are hidden from the AI in SillyTavern and are skipped by default.
"""

from __future__ import annotations

from pathlib import Path

from lorerag.ingest.chat import build_chat_document
from lorerag.models import DIRECTION, NARRATIVE, Segment, SourceDocument


def _records(data) -> tuple[dict, list[dict]]:
    """Split parsed data into (header, message_records)."""
    if isinstance(data, dict):
        for key in ("chat", "messages"):
            if isinstance(data.get(key), list):
                return data, data[key]
        return {}, []
    if isinstance(data, list):
        header = data[0] if data and isinstance(data[0], dict) and "mes" not in data[0] else {}
        msgs = [r for r in data if isinstance(r, dict) and "mes" in r]
        return header, msgs
    return {}, []


def detect(data) -> bool:
    _, msgs = _records(data)
    return bool(msgs) and all("mes" in m for m in msgs[:5])


def load(data, path: Path, dedupe: bool = True, include_system: bool = False) -> SourceDocument:
    header, msgs = _records(data)
    user_name = header.get("user_name")
    char_name = header.get("character_name")
    raw: list[Segment] = []
    skipped = 0
    for i, m in enumerate(msgs):
        if m.get("is_system") and not include_system:
            skipped += 1
            continue
        text = str(m.get("mes") or "")
        speaker = m.get("name")
        if char_name:
            text = text.replace("{{char}}", char_name)
        if m.get("is_user"):
            raw.append(Segment(text=text, kind=DIRECTION, speaker=speaker, source_ref=f"msg:{i}"))
        else:
            char_name = char_name or speaker
            raw.append(Segment(text=text, kind=NARRATIVE, speaker=speaker, source_ref=f"msg:{i}"))

    title = char_name or path.stem
    metadata = {
        "user_name": user_name,
        "character_name": char_name,
        "create_date": header.get("create_date"),
    }
    return build_chat_document(
        raw, title=title, fmt="sillytavern", path=path, metadata=metadata, skipped=skipped, dedupe=dedupe
    )
