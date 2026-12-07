"""FictionLab chat export adapter.

FictionLab JSON: {"app": "FictionLab Chat", "scenario": {"name": ...},
                  "userCharacter": {...}, "messages": [{"role", "content"}]}
assistant = real novel prose, user = author's suggestions for the next turn.
"""

from __future__ import annotations

from pathlib import Path

from lorerag.ingest.chat import build_chat_document
from lorerag.models import DIRECTION, NARRATIVE, Segment, SourceDocument


def detect(data) -> bool:
    if not isinstance(data, dict):
        return False
    if "fictionlab" in str(data.get("app", "")).lower():
        return True
    msgs = data.get("messages")
    return (
        isinstance(msgs, list)
        and "scenario" in data
        and bool(msgs)
        and isinstance(msgs[0], dict)
        and "role" in msgs[0]
    )


def load(data: dict, path: Path, dedupe: bool = True) -> SourceDocument:
    scenario = data.get("scenario") or {}
    user_char = data.get("userCharacter") or {}
    raw: list[Segment] = []
    skipped = 0
    for i, msg in enumerate(data.get("messages") or []):
        role = str(msg.get("role", "")).strip().lower()
        content = msg.get("content") or ""
        if role == "assistant":
            raw.append(Segment(text=content, kind=NARRATIVE, speaker="assistant", source_ref=f"msg:{i}"))
        elif role == "user":
            raw.append(Segment(text=content, kind=DIRECTION, speaker="user", source_ref=f"msg:{i}"))
        else:
            skipped += 1

    title = (scenario.get("name") or "").strip() or path.stem
    metadata = {
        "scenario_description": scenario.get("description"),
        "user_character": user_char.get("displayName"),
        "user_character_description": user_char.get("description"),
        "exported_at": data.get("exportedAt"),
    }
    return build_chat_document(
        raw, title=title, fmt="fictionlab", path=path, metadata=metadata, skipped=skipped, dedupe=dedupe
    )
