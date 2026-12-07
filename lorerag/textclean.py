"""Text normalisation helpers shared by all adapters and the generator."""

from __future__ import annotations

import re
import unicodedata

_ZERO_WIDTH = re.compile("[\u200b\u200c\u200d\u2060\ufeff]")
_THINK_BLOCK = re.compile(r"<(think|thinking|reasoning)>.*?</\1>", re.IGNORECASE | re.DOTALL)
_HTML_COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)
_HTML_TAG = re.compile(r"</?[a-zA-Z][a-zA-Z0-9]*(?:\s[^<>]*)?/?>")
_SCENE_BREAK = re.compile(r"^\s*(?:[*#~=\-_•·]\s*){3,}\s*$")

# Scraped web-novel boilerplate lines (whole-line matches only).
_BOILERPLATE = re.compile(
    r"^\s*(?:"
    r"(?:translator|editor|tl|tlc|ed|proofreader|translated by|edited by)\s*[:：-].*"
    r"|https?://\S+"
    r"|(?:find|read) (?:authorized|the latest|more) (?:novels?|chapters?).*"
    r"|.*\b(?:webnovel|novelupdates|royalroad|wuxiaworld)\.(?:com|net|org)\b.*"
    r")\s*$",
    re.IGNORECASE,
)

# RPG-style scene headers, e.g. "*Day 0 — Dusk. The Hall of Descent, Aurelheim Palace.*"
_RPG_HEADER = re.compile(
    r"^\s*\*?\s*(?:Day\s+\d+|Location|Time|Scene)\s*[—\-:].*?\*?\s*$",
    re.IGNORECASE,
)


def normalize_text(text: str) -> str:
    """Unicode/whitespace normalisation that keeps paragraph structure intact."""
    text = unicodedata.normalize("NFC", text)
    text = _ZERO_WIDTH.sub("", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\t", " ").replace("\xa0", " ")
    lines = [re.sub(r" {2,}", " ", ln).strip() for ln in text.split("\n")]
    text = "\n".join(lines)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def strip_chat_artifacts(text: str) -> str:
    """Remove reasoning blocks, HTML comments and HTML tags left in chat exports."""
    text = _THINK_BLOCK.sub("", text)
    text = _HTML_COMMENT.sub("", text)
    text = _HTML_TAG.sub("", text)
    return text


def remove_boilerplate(text: str) -> tuple[str, int]:
    """Drop scraped-site boilerplate lines. Returns (text, removed_line_count)."""
    kept, removed = [], 0
    for line in text.split("\n"):
        if line.strip() and _BOILERPLATE.match(line):
            removed += 1
            continue
        kept.append(line)
    return re.sub(r"\n{3,}", "\n\n", "\n".join(kept)).strip(), removed


def is_scene_break(paragraph: str) -> bool:
    return bool(_SCENE_BREAK.match(paragraph))


def strip_markup(text: str) -> str:
    """Remove markdown emphasis and RPG scene headers (used before prose output / LLM)."""
    out = []
    for line in text.splitlines():
        if _RPG_HEADER.match(line):
            continue
        line = re.sub(r"\*\*(.+?)\*\*", r"\1", line)
        line = re.sub(r"\*(.+?)\*", r"\1", line)
        line = re.sub(r"__(.+?)__", r"\1", line)
        out.append(line.replace("`", "").rstrip())
    return re.sub(r"\n{3,}", "\n\n", "\n".join(out)).strip()


def split_paragraphs(text: str) -> list[str]:
    return [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]


def split_sentences(paragraph: str) -> list[str]:
    parts = re.split(
        r"(?:(?<=[.!?…])|(?<=[.!?…][\"'”’)\]]))\s+(?=[\"'“‘(\[]?[A-Z0-9])",
        paragraph,
    )
    return [p for p in parts if p.strip()]


def slugify(name: str, fallback: str = "Untitled_Novel") -> str:
    slug = re.sub(r"[^\w\-]+", "_", name, flags=re.UNICODE).strip("_")
    return slug or fallback
