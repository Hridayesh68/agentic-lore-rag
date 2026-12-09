"""Per-project incremental state tracking (.lorerag_state.json).

Tracks which narrative segments (by content hash) have already been turned into
saved chapters, so re-exporting an updated FictionLab/SillyTavern JSON containing
old + new messages skips all covered content and starts numbering at chapter N+1.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

from lorerag.models import DIRECTION, NARRATIVE, Segment, SourceDocument


def segment_hash(text: str) -> str:
    """Stable SHA-256 of whitespace-normalized segment text."""
    norm = " ".join(text.split())
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()[:16]


@dataclass
class ProjectState:
    story_id: str
    last_chapter_num: int = 0
    processed_hashes: list[str] = field(default_factory=list)
    chapters: dict[str, dict] = field(default_factory=dict)

    @classmethod
    def load(cls, project_dir: Path, story_id: str) -> "ProjectState":
        path = project_dir / ".lorerag_state.json"
        if not path.is_file():
            return cls(story_id=story_id)
        data = json.loads(path.read_text(encoding="utf-8"))
        return cls(
            story_id=data.get("story_id") or story_id,
            last_chapter_num=int(data.get("last_chapter_num") or 0),
            processed_hashes=list(data.get("processed_hashes") or []),
            chapters=dict(data.get("chapters") or {}),
        )

    def save(self, project_dir: Path) -> Path:
        project_dir.mkdir(parents=True, exist_ok=True)
        path = project_dir / ".lorerag_state.json"
        payload = {
            "story_id": self.story_id,
            "last_chapter_num": self.last_chapter_num,
            "processed_hashes": self.processed_hashes,
            "chapters": self.chapters,
        }
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return path

    def record_chapter(self, chapter_num: int, file_path: Path, words: int, seg_hashes: list[str]) -> None:
        seen = set(self.processed_hashes)
        for h in seg_hashes:
            if h not in seen:
                self.processed_hashes.append(h)
                seen.add(h)
        self.last_chapter_num = max(self.last_chapter_num, chapter_num)
        self.chapters[str(chapter_num)] = {
            "file": file_path.name,
            "words": words,
            "segment_hashes": seg_hashes,
        }


def filter_unprocessed_segments(
    doc: SourceDocument,
    state: ProjectState,
) -> tuple[SourceDocument, int]:
    """Return (filtered_doc_with_only_new_segments, skipped_narrative_count).

    Any narrative segment whose normalized hash is already in `state.processed_hashes`
    is skipped, along with direction notes that preceded only skipped narrative.
    """
    if not state.processed_hashes:
        return doc, 0

    seen = set(state.processed_hashes)
    kept: list[Segment] = []
    pending_dirs: list[Segment] = []
    skipped = 0

    for seg in doc.segments:
        if seg.kind == DIRECTION:
            pending_dirs.append(seg)
            continue
        if segment_hash(seg.text) in seen:
            skipped += 1
            pending_dirs.clear()  # direction notes for an already-covered turn
            continue
        if pending_dirs:
            kept.extend(pending_dirs)
            pending_dirs.clear()
        kept.append(seg)

    if pending_dirs:
        kept.extend(pending_dirs)

    filtered = SourceDocument(
        title=doc.title,
        fmt=doc.fmt,
        path=doc.path,
        segments=kept,
        metadata=doc.metadata,
        report=dict(doc.report),
    )
    filtered.report["skipped_covered_segments"] = skipped
    filtered.report["new_narrative_segments"] = len(filtered.narrative)
    filtered.report["new_narrative_words"] = filtered.narrative_words
    return filtered, skipped
