"""Unit tests for Phase 4 (FastAPI SillyTavern API) and Phase 5 (QLoRA Dataset Builder)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from lorerag.rag import ChapterMemory, LocalHashEmbedder, LoreEntry, LoreStore
from lorerag.server import create_app
from lorerag.training import export_training_jsonl


def _words(n: int, prefix: str = "cultivate") -> str:
    return " ".join(f"{prefix}{i}" for i in range(n))


class TestPhase4FastAPIServer(unittest.TestCase):
    def test_health_models_lore_and_chat_completions(self):
        store = LoreStore(db_path=":memory:", story_id="st_live", embedder=LocalHashEmbedder())
        store.upsert_lore([
            LoreEntry(
                name="Azure Cloud Sect",
                category="sect",
                content="A righteous cultivation sect on Mount Jade.",
                keys=["Azure Cloud Sect"],
            )
        ])
        store.upsert_chapter_memory(
            ChapterMemory(1, "Chapter 1: Qi", "Yang Kai reached Qi Condensation Stage 3.", ["Yang Kai"])
        )

        captured_payloads: list[dict] = []

        def fake_chat(payload: dict) -> str:
            captured_payloads.append(payload)
            return "I stepped past the gates of Azure Cloud Sect, Qi swirling in my dantian."

        app = create_app(store, chat_fn=fake_chat)
        client = TestClient(app)

        # /health
        h = client.get("/health")
        self.assertEqual(h.status_code, 200)
        self.assertEqual(h.json()["story_id"], "st_live")

        # /v1/models
        m = client.get("/v1/models")
        self.assertEqual(m.status_code, 200)
        self.assertEqual(m.json()["object"], "list")

        # Non-streaming /v1/chat/completions
        r = client.post("/v1/chat/completions", json={
            "model": "stheno-8k:latest",
            "messages": [{"role": "user", "content": "Approach the Azure Cloud Sect gates."}],
            "stream": False,
        })
        self.assertEqual(r.status_code, 200)
        body = r.json()
        self.assertIn("Azure Cloud Sect", body["choices"][0]["message"]["content"])
        # Verify RAG context was injected into the system message
        sys_msg = captured_payloads[0]["messages"][0]["content"]
        self.assertIn("Azure Cloud Sect", sys_msg)
        self.assertIn("Qi Condensation Stage 3", sys_msg)

        # Streaming SSE /v1/chat/completions
        rs = client.post("/v1/chat/completions", json={
            "model": "stheno-8k:latest",
            "messages": [{"role": "user", "content": "Continue"}],
            "stream": True,
        })
        self.assertEqual(rs.status_code, 200)
        self.assertIn("chat.completion.chunk", rs.text)
        self.assertIn("data: [DONE]", rs.text)


class TestPhase5DatasetBuilder(unittest.TestCase):
    def test_export_training_jsonl_from_txt_folder(self):
        with tempfile.TemporaryDirectory() as tmp:
            novel_dir = Path(tmp) / "Wuxia_Test"
            novel_dir.mkdir()
            (novel_dir / "Chapter_01.txt").write_text(
                "Chapter 1: Dantian Awakening\n\nLin Feng circulated his Qi inside Azure Cloud Sect. "
                + _words(900, "dao"),
                encoding="utf-8",
            )
            out_jsonl = Path(tmp) / "train.jsonl"
            count, path = export_training_jsonl(novel_dir, out_jsonl, min_words=800, max_words=1500)
            self.assertEqual(count, 1)
            self.assertTrue(path.is_file())
            rec = json.loads(path.read_text(encoding="utf-8").strip())
            self.assertIn("system", rec)
            self.assertIn("instruction", rec)
            self.assertIn("Lin Feng", rec["input"])
            self.assertIn("Dantian Awakening", rec["input"])
            self.assertGreater(len(rec["output"].split()), 800)


if __name__ == "__main__":
    unittest.main()
