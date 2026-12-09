"""Dataset builder for QLoRA fine-tuning on Wuxia/Xianxia/Magic-system novels.

Converts any ingested SourceDocument (TXT folder, large TXT, FictionLab, SillyTavern)
into instruction-tuned JSONL pairs (`instruction`, `input`, `output`) so an 8B model
learns genre terminology and prose style without suffering catastrophic forgetting.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from lorerag.chunker import build_chunks
from lorerag.graph.pipeline import extract_entities_from_text
from lorerag.ingest import load_source
from lorerag.models import count_words
from lorerag.textclean import split_paragraphs, strip_markup

SYSTEM_PROMPT = (
    "You are a master web-novel author specializing in Wuxia, Xianxia, and dark fantasy. "
    "Write vivid, uncensored, immersive novel prose with natural dialogue and consistent cultivation/magic lore."
)


def _condense_scene_beats(prose: str, max_beats: int = 5) -> str:
    """Create a compact rough-beat outline from prose for self-supervised instruction pairs."""
    paras = [p.strip() for p in split_paragraphs(prose) if count_words(p) >= 8]
    if not paras:
        return prose[:300]
    step = max(1, len(paras) // max_beats)
    sampled = paras[::step][:max_beats]
    beats: list[str] = []
    for p in sampled:
        first_sent = re.split(r"(?<=[.!?])\s+", p, maxsplit=1)[0]
        beats.append(f"- {' '.join(first_sent.split()[:28])}")
    return "\n".join(beats)


def export_training_jsonl(
    inputs: list[str | Path] | str | Path,
    out_jsonl: str | Path,
    *,
    min_words: int = 800,
    max_words: int = 1500,
    genre_tag: str = "Wuxia/Xianxia/Fantasy",
    recursive: bool = False,
) -> tuple[int, Path]:
    """Ingest novel(s) and write an Alpaca/Unsloth-ready JSONL training file."""
    doc = load_source(inputs, recursive=recursive)
    chunks = build_chunks(doc, min_words=min_words, max_words=max_words, respect_chapters=True)
    out_path = Path(out_jsonl).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    written = 0
    with out_path.open("w", encoding="utf-8") as f:
        for ch in chunks:
            clean_prose = strip_markup(ch.prose)
            if count_words(clean_prose) < 300:
                continue
            entities = extract_entities_from_text(clean_prose, limit=10)
            beats = _condense_scene_beats(clean_prose)
            title = ch.title_hint or f"Chapter {ch.index}"

            user_input = (
                f"Novel: {doc.title} ({genre_tag})\n"
                f"Chapter: {title}\n"
                f"Key Entities/Terms: {', '.join(entities) if entities else 'N/A'}\n"
                f"Scene Beats:\n{beats}"
            )
            record = {
                "system": SYSTEM_PROMPT,
                "instruction": (
                    f"Expand the following {genre_tag} scene beats into a complete, "
                    f"uncensored novel chapter ({min_words}-{max_words} words)."
                ),
                "input": user_input,
                "output": clean_prose,
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            written += 1

    return written, out_path
