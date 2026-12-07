"""Unit tests for Phase 1: universal ingestion, chunker, POV, and fast generator."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from lorerag import generator, pov
from lorerag.chunker import build_chunks
from lorerag.cli import main as cli_main
from lorerag.ingest import load_source
from lorerag.models import DIRECTION, NARRATIVE


def _make_words(n: int, prefix: str = "word") -> str:
    return " ".join(f"{prefix}{i}" for i in range(n))


class TestIngestionAndChunker(unittest.TestCase):
    def test_fictionlab_dedupe_and_notes(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "fl.json"
            data = {
                "app": "FictionLab Chat",
                "scenario": {"name": "Academy Summoning"},
                "messages": [
                    {"role": "assistant", "content": "Classroom 3-B was loud. " + _make_words(600, "intro")},
                    {"role": "user", "content": "Focus on Sakura"},
                    {"role": "user", "content": "Focus on Sakura"},  # exact retry
                    {"role": "assistant", "content": "The golden light flared. " + _make_words(500, "hall")},
                    {"role": "user", "content": "Keep tension high"},
                    {"role": "assistant", "content": "The golden light flared. " + _make_words(600, "hall")},  # retry
                ],
            }
            p.write_text(json.dumps(data), encoding="utf-8")
            doc = load_source(p)
            self.assertEqual(doc.fmt, "fictionlab")
            self.assertEqual(doc.title, "Academy Summoning")
            self.assertEqual(len(doc.narrative), 2)
            self.assertEqual(doc.report["duplicates_collapsed"], 2)

            chunks = build_chunks(doc, min_words=1000, max_words=1500)
            self.assertEqual(len(chunks), 1)
            self.assertIn("Classroom 3-B", chunks[0].prose)
            self.assertEqual(chunks[0].prose.count("The golden light flared"), 1)
            self.assertEqual(len(chunks[0].notes), 2)

    def test_sillytavern_jsonl(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "st_chat.jsonl"
            lines = [
                json.dumps({"user_name": "Hero", "character_name": "Eldrin", "create_date": "2026-12-01"}),
                json.dumps({"name": "Eldrin", "is_user": False, "is_system": False, "mes": "Welcome, {{char}} greets you. " + _make_words(400, "greet")}),
                json.dumps({"name": "System", "is_user": False, "is_system": True, "mes": "Hidden system prompt"}),
                json.dumps({"name": "Hero", "is_user": True, "is_system": False, "mes": "Ask about the sect"}),
                json.dumps({"name": "Eldrin", "is_user": False, "is_system": False, "mes": "The Azure Cloud Sect rules this peak. " + _make_words(700, "sect")}),
            ]
            p.write_text("\n".join(lines), encoding="utf-8")
            doc = load_source(p)
            self.assertEqual(doc.fmt, "sillytavern")
            self.assertEqual(doc.title, "Eldrin")
            self.assertEqual(doc.report["skipped_records"], 1)
            self.assertEqual(len(doc.narrative), 2)
            self.assertEqual(len(doc.directions), 1)
            self.assertNotIn("{{char}}", doc.narrative[0].text)

    def test_sillytavern_json_array(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "st_chat.json"
            data = [
                {"user_name": "Lin", "character_name": "MasterBai"},
                {"name": "MasterBai", "is_user": False, "mes": "Cultivation begins with Qi condensation. " + _make_words(300)},
                {"name": "Lin", "is_user": True, "mes": "Break through to Foundation Establishment"},
            ]
            p.write_text(json.dumps(data), encoding="utf-8")
            doc = load_source(p)
            self.assertEqual(doc.fmt, "sillytavern")
            self.assertEqual(len(doc.narrative), 1)
            self.assertEqual(len(doc.directions), 1)

    def test_generic_json_chapters_and_messages(self):
        with tempfile.TemporaryDirectory() as tmp:
            p1 = Path(tmp) / "chapters.json"
            p1.write_text(json.dumps({
                "title": "Dao Chronicle",
                "chapters": [
                    {"title": "Chapter 1: Awakening", "content": _make_words(1100, "qi")},
                    {"title": "Chapter 2: The Sect", "content": _make_words(1200, "sect")},
                ],
            }), encoding="utf-8")
            doc1 = load_source(p1)
            self.assertEqual(doc1.fmt, "json-chapters")
            chunks1 = build_chunks(doc1, min_words=1000, max_words=1500)
            self.assertEqual(len(chunks1), 2)
            self.assertEqual(chunks1[0].title_hint, "Chapter 1: Awakening")

            p2 = Path(tmp) / "generic_msgs.json"
            p2.write_text(json.dumps({
                "conversation": [
                    {"sender": "user", "text": "Start the tournament"},
                    {"sender": "model", "text": "The arena fell silent. " + _make_words(1050, "arena")},
                ]
            }), encoding="utf-8")
            doc2 = load_source(p2)
            self.assertEqual(doc2.fmt, "json")
            self.assertEqual(len(doc2.narrative), 1)
            self.assertEqual(len(doc2.directions), 1)

    def test_large_single_txt_with_and_without_headings(self):
        with tempfile.TemporaryDirectory() as tmp:
            # With headings
            p_head = Path(tmp) / "big_headed.txt"
            p_head.write_text(
                f"Chapter 1: Dawn\n\n{_make_words(600, 'a')}\n\n"
                f"Chapter 2: Dusk\n\n{_make_words(700, 'b')}\n",
                encoding="utf-8",
            )
            doc_h = load_source(p_head)
            self.assertTrue(doc_h.has_natural_chapters)
            self.assertEqual(doc_h.report["natural_chapters"], 2)

            # Without headings (large continuous TXT)
            p_plain = Path(tmp) / "big_plain.txt"
            paras = [_make_words(250, f"p{i}_") for i in range(16)]  # 4000 words
            p_plain.write_text("\n\n".join(paras), encoding="utf-8")
            doc_p = load_source(p_plain)
            self.assertFalse(doc_p.has_natural_chapters)
            chunks_p = build_chunks(doc_p, min_words=1000, max_words=1500)
            self.assertGreaterEqual(len(chunks_p), 3)
            for c in chunks_p:
                self.assertGreaterEqual(c.words, 1000)

    def test_multi_txt_folder_natural_sort_and_junk_filter(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "My_Novel"
            folder.mkdir()
            (folder / "Chapter_1.txt").write_text("Chapter 1: Start\n\n" + _make_words(1100, "c1"), encoding="utf-8")
            (folder / "Chapter_2.txt").write_text("Chapter 2: Middle\n\n" + _make_words(1100, "c2"), encoding="utf-8")
            (folder / "Chapter_10.txt").write_text("Chapter 10: End\n\n" + _make_words(1100, "c10"), encoding="utf-8")
            (folder / "Chapter_99.txt").write_text("Cover\nhttps://example.com/cover.jpg", encoding="utf-8")

            doc = load_source(folder)
            self.assertEqual(doc.fmt, "txt-folder")
            self.assertEqual(doc.report["files_skipped_as_junk"], ["Chapter_99.txt"])
            self.assertEqual([s.source_ref for s in doc.narrative], ["Chapter_1.txt", "Chapter_2.txt", "Chapter_10.txt"])


class TestPovAndGenerator(unittest.TestCase):
    def test_pov_conversion_preserves_dialogue(self):
        src = 'You step into the hall. Sakura grabs your hand. "Are you okay?" she whispers.'
        self.assertEqual(pov.detect_pov(src), "second")
        out = pov.second_to_first(src)
        self.assertIn("I step into the hall.", out)
        self.assertIn("grabs my hand.", out)
        self.assertIn('"Are you okay?"', out)

    def test_ai_prompt_has_opening_anchor_and_uncensored_rule(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "story.json"
            p.write_text(json.dumps({
                "app": "FictionLab Chat",
                "scenario": {"name": "TestStory"},
                "messages": [
                    {"role": "assistant", "content": "*Day 0 — Classroom 3-B.*\n\nThe final bell rings across Tokyo. " + _make_words(1100)},
                    {"role": "user", "content": "Keep Sakura close"},
                    {"role": "assistant", "content": "Gold light swallows the room. " + _make_words(300)},
                ],
            }), encoding="utf-8")
            doc = load_source(p)
            chunks = build_chunks(doc, min_words=1000, max_words=1600)
            prompt = generator.build_ai_prompt(chunks[0], min_words=1000, max_words=1500)
            self.assertIn("The final bell rings across Tokyo", prompt)
            self.assertIn("Author Direction Notes", prompt)
            self.assertIn("Keep Sakura close", prompt)
            self.assertIn("UNCENSORED", prompt)

    def test_cli_fast_mode_end_to_end(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "in.txt"
            src.write_text("Chapter 1: First Step\n\nYou walk into the courtyard. " + _make_words(1050), encoding="utf-8")
            out_dir = Path(tmp) / "out_chapters"
            rc = cli_main([str(src), "--out", str(out_dir), "--mode", "fast", "--pov", "first", "--non-interactive"])
            self.assertEqual(rc, 0)
            ch1 = out_dir / "chapter_01.txt"
            self.assertTrue(ch1.is_file())
            text = ch1.read_text(encoding="utf-8")
            self.assertTrue(text.startswith("Chapter 1: First Step"))
            self.assertIn("I walk into the courtyard.", text)


if __name__ == "__main__":
    unittest.main()
