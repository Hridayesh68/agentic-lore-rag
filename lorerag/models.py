"""Unified data model shared by every ingestion adapter.

Every source (FictionLab, SillyTavern, generic JSON, TXT) is converted into a
``SourceDocument`` holding an ordered list of ``Segment`` objects. Downstream
stages (chunker, generator, and later the RAG memory) only ever see this model,
so adding a new input format never touches the rest of the pipeline.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

# Segment kinds
NARRATIVE = "narrative"   # real story prose (AI/assistant turns, TXT chapters)
DIRECTION = "direction"   # author suggestions / user turns -> reference notes only


def count_words(text: str) -> int:
    return len(text.split())


@dataclass
class Segment:
    text: str
    kind: str = NARRATIVE
    speaker: str | None = None
    # Natural chapter info (TXT sources / JSON "chapters"). Acts as a soft hard-boundary.
    chapter_index: int | None = None
    chapter_title: str | None = None
    source_ref: str = ""          # e.g. "msg:12", "Chapter_01.txt"

    @property
    def words(self) -> int:
        return count_words(self.text)


@dataclass
class SourceDocument:
    title: str
    fmt: str                      # fictionlab | sillytavern | json | txt-file | txt-folder
    path: str
    segments: list[Segment]
    metadata: dict = field(default_factory=dict)
    report: dict = field(default_factory=dict)   # ingestion stats & warnings

    @property
    def narrative(self) -> list[Segment]:
        return [s for s in self.segments if s.kind == NARRATIVE]

    @property
    def directions(self) -> list[Segment]:
        return [s for s in self.segments if s.kind == DIRECTION]

    @property
    def narrative_words(self) -> int:
        return sum(s.words for s in self.narrative)

    @property
    def has_natural_chapters(self) -> bool:
        return any(s.chapter_index is not None for s in self.narrative)


@dataclass
class Chunk:
    index: int                    # 1-based output chapter number
    prose: str
    notes: list[str]
    words: int
    title_hint: str | None = None
    source_refs: list[str] = field(default_factory=list)
    segment_hashes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)
