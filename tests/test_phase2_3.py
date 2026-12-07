"""Unit tests for Phase 2 (Qdrant Lorebook & Memory) and Phase 3 (Cyclic LangGraph)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from lorerag.graph import compile_chapter_graph, extract_entities_from_text
from lorerag.models import Chunk
from lorerag.rag import ChapterMemory, LocalHashEmbedder, LoreEntry, LoreStore


def _words(n: int, prefix: str = "prose") -> str:
    return " ".join(f"{prefix}{i}" for i in range(n))


class TestPhase2QdrantLoreStore(unittest.TestCase):
    def test_sillytavern_world_info_import_and_hybrid_query(self):
        with tempfile.TemporaryDirectory() as tmp:
            lore_path = Path(tmp) / "world_info.json"
            lore_path.write_text(json.dumps({
                "entries": {
                    "0": {
                        "key": ["Azure Cloud Sect", "Elder Lin"],
                        "keysecondary": ["Qi Condensation"],
                        "comment": "Azure Cloud Sect",
                        "content": "An ancient righteous sect atop Mount Jade. Disciples cultivate Qi Condensation.",
                        "disable": False,
                    },
                    "1": {
                        "key": ["Disabled Entry"],
                        "comment": "Hidden",
                        "content": "Should not be imported",
                        "disable": True,
                    },
                }
            }), encoding="utf-8")

            store = LoreStore(db_path=Path(tmp) / "qdrant", story_id="wuxia_test", embedder=LocalHashEmbedder())
            imported = store.import_lorebook_json(lore_path)
            self.assertEqual(imported, 1)

            hits = store.query_lore("I arrived at the gates of Azure Cloud Sect.", entities=["Azure Cloud Sect"])
            self.assertEqual(len(hits), 1)
            self.assertEqual(hits[0]["name"], "Azure Cloud Sect")

    def test_rolling_chapter_memory_ordering(self):
        store = LoreStore(db_path=":memory:", story_id="mem_test", embedder=LocalHashEmbedder())
        store.upsert_chapter_memory(ChapterMemory(1, "Chapter 1: Awakening", "I awakened my Dantian in Classroom 3-B.", ["Sakura"]))
        store.upsert_chapter_memory(ChapterMemory(2, "Chapter 2: The Hall", "High Priestess Seraphine appraised my rank.", ["Seraphine"]))

        lore_ctx, mem_ctx = store.format_context_bundle("Seraphine spoke in the hall.", current_chapter=3)
        self.assertEqual(lore_ctx, "")
        self.assertIn("Ch 1 (Chapter 1: Awakening)", mem_ctx)
        self.assertIn("Ch 2 (Chapter 2: The Hall)", mem_ctx)


class TestPhase3CyclicLangGraph(unittest.TestCase):
    def test_cyclic_retry_and_memory_propagation(self):
        store = LoreStore(db_path=":memory:", story_id="graph_test", embedder=LocalHashEmbedder())
        store.upsert_lore([
            LoreEntry(
                name="Sakura Hinamori",
                category="character",
                content="Childhood friend who stands beside the protagonist in Classroom 3-B.",
                keys=["Sakura", "Hinamori"],
            )
        ])

        prompts_seen: list[str] = []
        calls = {"n": 0}

        def fake_llm(prompt: str, model: str, url: str) -> str:
            prompts_seen.append(prompt)
            calls["n"] += 1
            if calls["n"] == 1:
                # Too short -> triggers cyclic verify -> draft_chapter retry!
                return "Chapter 1: Short\n\nToo short."
            if calls["n"] == 2:
                # Meets min_words and preserves opening classroom scene
                return (
                    "Chapter 1: The Final Bell\n\n"
                    "The final bell rings across Classroom 3-B as Sakura Hinamori grabs my sleeve. "
                    + _words(1020, "story")
                )
            # Chapter 2 generation
            return (
                "Chapter 2: Golden Light\n\n"
                "Golden runes flare beneath our boots in the Hall of Descent. "
                + _words(1020, "hall")
            )

        graph = compile_chapter_graph(store, llm_fn=fake_llm, use_llm_summary=False)

        ch1 = Chunk(
            index=1,
            prose="The final bell rings across Classroom 3-B as Sakura Hinamori grabs your sleeve. " + _words(900, "src1"),
            notes=["Keep Sakura close"],
            words=912,
        )
        res1 = graph.invoke({
            "story_id": "graph_test",
            "chunk": ch1,
            "min_words": 1000,
            "max_words": 1500,
            "pov_mode": "first",
            "max_attempts": 3,
            "fast_mode": False,
        })
        self.assertTrue(res1["verified"])
        self.assertEqual(res1["attempt"], 2)  # Verified on 2nd cyclic pass
        self.assertGreaterEqual(res1["word_count"], 1000)
        self.assertIn("Sakura Hinamori", prompts_seen[0])  # Lore injected

        # Now run Chapter 2 and verify it receives Chapter 1's memory from Qdrant
        ch2 = Chunk(
            index=2,
            prose="Golden runes flare beneath your boots in the Hall of Descent. " + _words(900, "src2"),
            notes=[],
            words=910,
        )
        res2 = graph.invoke({
            "story_id": "graph_test",
            "chunk": ch2,
            "min_words": 1000,
            "max_words": 1500,
            "pov_mode": "first",
            "max_attempts": 3,
            "fast_mode": False,
        })
        self.assertTrue(res2["verified"])
        self.assertIn("CONTINUITY MEMORY", prompts_seen[2])
        self.assertIn("Ch 1 (Chapter 1: The Final Bell)", prompts_seen[2])

    def test_entity_extractor(self):
        ents = extract_entities_from_text("High Priestess Seraphine stood in Aurelheim Palace beside Ryuji Kurogane.")
        self.assertTrue(any("Seraphine" in e for e in ents))
        self.assertTrue(any("Aurelheim Palace" in e or "Ryuji Kurogane" in e for e in ents))


if __name__ == "__main__":
    unittest.main()
