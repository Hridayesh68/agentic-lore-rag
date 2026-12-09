"""Unit tests for incremental JSON export resume (.lorerag_state.json)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from lorerag.cli import main as cli_main


def _words(n: int, prefix: str) -> str:
    return " ".join(f"{prefix}{i}" for i in range(n))


class TestIncrementalJsonResume(unittest.TestCase):
    def test_updated_fictionlab_json_skips_old_turns_and_continues_numbering(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            out_dir = tmp_path / "MyNovel" / "chapters"

            v1_msgs = [
                {"role": "assistant", "content": "Classroom 3-B was loud. " + _words(550, "c1a")},
                {"role": "user", "content": "Summon the class"},
                {"role": "assistant", "content": "Golden runes lit the floor. " + _words(550, "c1b")},
            ]
            v1_path = tmp_path / "export_v1.json"
            v1_path.write_text(json.dumps({
                "app": "FictionLab Chat",
                "scenario": {"name": "MyNovel"},
                "messages": v1_msgs,
            }), encoding="utf-8")

            rc1 = cli_main([
                str(v1_path), "--out", str(out_dir), "--name", "MyNovel",
                "--mode", "fast", "--non-interactive",
            ])
            self.assertEqual(rc1, 0)
            self.assertTrue((out_dir / "chapter_01.txt").is_file())
            self.assertFalse((out_dir / "chapter_02.txt").exists())

            # Now simulate a later FictionLab export containing ALL old messages + new messages
            v2_msgs = v1_msgs + [
                {"role": "user", "content": "Enter the Royal Court"},
                {"role": "assistant", "content": "Seraphine stepped onto the dais. " + _words(600, "c2a")},
                {"role": "user", "content": "Appraise Ryuji"},
                {"role": "assistant", "content": "The Eye of Aeloria pulsed bright. " + _words(550, "c2b")},
            ]
            v2_path = tmp_path / "export_v2.json"
            v2_path.write_text(json.dumps({
                "app": "FictionLab Chat",
                "scenario": {"name": "MyNovel"},
                "messages": v2_msgs,
            }), encoding="utf-8")

            rc2 = cli_main([
                str(v2_path), "--out", str(out_dir), "--name", "MyNovel",
                "--mode", "fast", "--non-interactive",
            ])
            self.assertEqual(rc2, 0)
            self.assertTrue((out_dir / "chapter_02.txt").is_file())
            ch2_text = (out_dir / "chapter_02.txt").read_text(encoding="utf-8")
            self.assertIn("Seraphine stepped onto the dais.", ch2_text)
            self.assertNotIn("Classroom 3-B", ch2_text)

            state_data = json.loads((out_dir.parent / ".lorerag_state.json").read_text(encoding="utf-8"))
            self.assertEqual(state_data["last_chapter_num"], 2)
            self.assertEqual(len(state_data["processed_hashes"]), 4)

            # Re-running v2 with no new messages should exit cleanly without creating chapter_03
            rc3 = cli_main([
                str(v2_path), "--out", str(out_dir), "--name", "MyNovel",
                "--mode", "fast", "--non-interactive",
            ])
            self.assertEqual(rc3, 0)
            self.assertFalse((out_dir / "chapter_03.txt").exists())


if __name__ == "__main__":
    unittest.main()
