"""Embedded Qdrant Lorebook & Rolling Chapter Memory store."""

from __future__ import annotations

import json
import re
import uuid
from dataclasses import dataclass
from pathlib import Path

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, FieldCondition, Filter, MatchValue, PointStruct, VectorParams

from lorerag.models import SourceDocument, count_words
from lorerag.rag.embeddings import Embedder, get_embedder

LORE_COLLECTION = "lorebook"
MEMORY_COLLECTION = "chapter_memory"


@dataclass
class LoreEntry:
    name: str
    category: str          # character | sect | realm | location | item | rule | world
    content: str
    keys: list[str]
    source: str = "manual"


@dataclass
class ChapterMemory:
    chapter_num: int
    title: str
    summary: str
    characters: list[str]
    state_deltas: str = ""


def _stable_id(namespace: str, key: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"{namespace}:{key}"))


class LoreStore:
    """Manages `lorebook` and `chapter_memory` collections in embedded Qdrant."""

    def __init__(
        self,
        db_path: Path | str | None,
        story_id: str,
        *,
        embedder: Embedder | None = None,
        embed_model: str = "nomic-embed-text",
        ollama_url: str = "http://127.0.0.1:11434",
    ) -> None:
        self.story_id = story_id
        if embedder is not None:
            self.embedder = embedder
            self.embed_backend = type(embedder).__name__
        else:
            self.embedder, self.embed_backend = get_embedder(model=embed_model, base_url=ollama_url)

        if db_path is None or str(db_path) == ":memory:":
            self.client = QdrantClient(location=":memory:")
        else:
            Path(db_path).mkdir(parents=True, exist_ok=True)
            self.client = QdrantClient(path=str(db_path))

        self._ensure_collections()

    def _ensure_collections(self) -> None:
        dim = self.embedder.dim
        existing = {c.name for c in self.client.get_collections().collections}
        for name in (LORE_COLLECTION, MEMORY_COLLECTION):
            if name not in existing:
                self.client.create_collection(
                    collection_name=name,
                    vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
                )

    def _story_filter(self) -> Filter:
        return Filter(must=[FieldCondition(key="story_id", match=MatchValue(value=self.story_id))])

    # ------------------------------------------------------------------
    # Lorebook operations
    # ------------------------------------------------------------------

    def upsert_lore(self, entries: list[LoreEntry]) -> int:
        if not entries:
            return 0
        points: list[PointStruct] = []
        for entry in entries:
            embed_text = f"{entry.name} ({entry.category}): {entry.content} {' '.join(entry.keys)}"
            vec = self.embedder.embed(embed_text)
            pid = _stable_id(f"{self.story_id}:lore", f"{entry.category}:{entry.name.lower()}")
            points.append(
                PointStruct(
                    id=pid,
                    vector=vec,
                    payload={
                        "story_id": self.story_id,
                        "name": entry.name,
                        "category": entry.category,
                        "content": entry.content.strip(),
                        "keys": [k.lower() for k in entry.keys if k.strip()],
                        "source": entry.source,
                    },
                )
            )
        self.client.upsert(collection_name=LORE_COLLECTION, points=points)
        return len(points)

    def import_lorebook_json(self, path: Path) -> int:
        """Import SillyTavern World Info JSON or generic lore JSON list/dict."""
        data = json.loads(path.read_text(encoding="utf-8"))
        entries: list[LoreEntry] = []

        if isinstance(data, dict) and isinstance(data.get("entries"), dict):
            # SillyTavern World Info format
            for item in data["entries"].values():
                if not isinstance(item, dict) or item.get("disable"):
                    continue
                content = (item.get("content") or "").strip()
                if not content:
                    continue
                keys = list(item.get("key") or []) + list(item.get("keysecondary") or [])
                name = (item.get("comment") or (keys[0] if keys else "Lore Entry")).strip()
                entries.append(
                    LoreEntry(
                        name=name,
                        category=str(item.get("category") or "world"),
                        content=content,
                        keys=keys or [name],
                        source=path.name,
                    )
                )
        elif isinstance(data, list):
            for item in data:
                if not isinstance(item, dict):
                    continue
                content = (item.get("content") or item.get("description") or "").strip()
                name = (item.get("name") or item.get("title") or "").strip()
                if not content or not name:
                    continue
                entries.append(
                    LoreEntry(
                        name=name,
                        category=str(item.get("category") or "world"),
                        content=content,
                        keys=list(item.get("keys") or [name]),
                        source=path.name,
                    )
                )
        elif isinstance(data, dict):
            for k, v in data.items():
                if isinstance(v, str) and v.strip():
                    entries.append(LoreEntry(name=k, category="world", content=v.strip(), keys=[k], source=path.name))

        return self.upsert_lore(entries)

    def seed_from_source_doc(self, doc: SourceDocument) -> int:
        """Seed initial lore entries from FictionLab/SillyTavern metadata."""
        entries: list[LoreEntry] = []
        meta = doc.metadata or {}
        if meta.get("scenario_description"):
            entries.append(
                LoreEntry(
                    name="World & Scenario Premise",
                    category="world",
                    content=str(meta["scenario_description"])[:1500],
                    keys=[doc.title, "premise", "scenario"],
                    source="metadata",
                )
            )
        if meta.get("user_character_description"):
            char_name = str(meta.get("user_character") or "Protagonist")
            entries.append(
                LoreEntry(
                    name=char_name,
                    category="character",
                    content=str(meta["user_character_description"])[:1200],
                    keys=[char_name, "protagonist", "mc"],
                    source="metadata",
                )
            )
        return self.upsert_lore(entries)

    def query_lore(self, query_text: str, entities: list[str] | None = None, limit: int = 6) -> list[dict]:
        """Hybrid vector + keyword-trigger retrieval from `lorebook`."""
        q_vec = self.embedder.embed(query_text[:1500])
        hits = self.client.query_points(
            collection_name=LORE_COLLECTION,
            query=q_vec,
            query_filter=self._story_filter(),
            limit=max(limit * 2, 10),
        ).points

        lower_q = query_text.lower()
        lower_ents = {e.lower() for e in (entities or [])}
        scored: list[tuple[float, dict]] = []
        for h in hits:
            pl = h.payload or {}
            score = float(h.score or 0.0)
            keys = [str(k).lower() for k in pl.get("keys", [])]
            # Boost exact key/entity trigger matches (SillyTavern World Info style)
            if any(k in lower_q or k in lower_ents for k in keys):
                score += 0.35
            scored.append((score, pl))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [pl for _, pl in scored[:limit]]

    # ------------------------------------------------------------------
    # Rolling Chapter Memory operations
    # ------------------------------------------------------------------

    def upsert_chapter_memory(self, mem: ChapterMemory) -> None:
        embed_text = f"Chapter {mem.chapter_num} {mem.title}: {mem.summary} {mem.state_deltas}"
        vec = self.embedder.embed(embed_text)
        pid = _stable_id(f"{self.story_id}:mem", f"ch:{mem.chapter_num}")
        self.client.upsert(
            collection_name=MEMORY_COLLECTION,
            points=[
                PointStruct(
                    id=pid,
                    vector=vec,
                    payload={
                        "story_id": self.story_id,
                        "chapter_num": mem.chapter_num,
                        "title": mem.title,
                        "summary": mem.summary.strip(),
                        "characters": mem.characters,
                        "state_deltas": mem.state_deltas.strip(),
                    },
                )
            ],
        )

    def query_chapter_memory(
        self,
        query_text: str,
        *,
        current_chapter: int,
        recent_k: int = 2,
        semantic_k: int = 2,
    ) -> list[dict]:
        """Return immediate previous chapters + semantically relevant earlier chapters."""
        records, _ = self.client.scroll(
            collection_name=MEMORY_COLLECTION,
            scroll_filter=self._story_filter(),
            limit=200,
        )
        past = [r.payload for r in records if r.payload and r.payload.get("chapter_num", 0) < current_chapter]
        if not past:
            return []

        past.sort(key=lambda x: x["chapter_num"])
        selected: dict[int, dict] = {}
        # Always include the most recent chapters for continuity
        for item in past[-recent_k:]:
            selected[item["chapter_num"]] = item

        # Plus semantically relevant earlier chapters
        q_vec = self.embedder.embed(query_text[:1200])
        hits = self.client.query_points(
            collection_name=MEMORY_COLLECTION,
            query=q_vec,
            query_filter=self._story_filter(),
            limit=semantic_k + recent_k,
        ).points
        added = 0
        for h in hits:
            pl = h.payload or {}
            ch_n = pl.get("chapter_num", 0)
            if ch_n < current_chapter and ch_n not in selected:
                selected[ch_n] = pl
                added += 1
                if added >= semantic_k:
                    break

        return [selected[k] for k in sorted(selected)]

    def format_context_bundle(
        self,
        query_text: str,
        *,
        current_chapter: int,
        entities: list[str] | None = None,
        max_words: int = 850,
    ) -> tuple[str, str]:
        """Return (lore_text, memory_text) capped within `max_words` (~1,150 tokens)."""
        lore_hits = self.query_lore(query_text, entities=entities, limit=6)
        mem_hits = self.query_chapter_memory(query_text, current_chapter=current_chapter)

        mem_lines: list[str] = []
        used_words = 0
        mem_budget = int(max_words * 0.55)
        for m in mem_hits:
            line = f"- Ch {m['chapter_num']} ({m['title']}): {m['summary']}"
            if m.get("state_deltas"):
                line += f" [State: {m['state_deltas']}]"
            w = count_words(line)
            if used_words + w > mem_budget and mem_lines:
                break
            mem_lines.append(line)
            used_words += w

        lore_lines: list[str] = []
        for l in lore_hits:
            line = f"- {l['name']} ({l['category']}): {l['content']}"
            w = count_words(line)
            if used_words + w > max_words and lore_lines:
                break
            lore_lines.append(line)
            used_words += w

        return "\n".join(lore_lines), "\n".join(mem_lines)
