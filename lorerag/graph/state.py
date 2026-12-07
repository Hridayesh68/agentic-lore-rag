"""LangGraph state definition for the cyclic chapter-generation pipeline."""

from __future__ import annotations

from typing import TypedDict

from lorerag.models import Chunk


class ChapterState(TypedDict, total=False):
    story_id: str
    chunk: Chunk
    min_words: int
    max_words: int
    pov_mode: str
    model: str
    ollama_url: str
    max_attempts: int
    fast_mode: bool

    # Populated across graph nodes
    entities: list[str]
    lore_context: str
    memory_context: str
    draft: str
    word_count: int
    best_draft: str
    best_word_count: int
    attempt: int
    verified: bool
    issues: list[str]
    summary: str
