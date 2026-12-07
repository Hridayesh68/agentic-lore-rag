# Agentic Lore-RAG & Domain LLM Fine-Tuning

**Target Stack:** Python 3, Ollama (`stheno-8k`), Qdrant, LangGraph, FastAPI, PyTorch / Unsloth (QLoRA + PEFT)

A local-first pipeline that converts **FictionLab** JSON exports, **SillyTavern** JSON/JSONL chat histories, generic JSON logs, and single/multi-file **TXT** novels into polished, lore-consistent novel chapters using a local LLM — with zero external API keys.

---

## Architecture & Interface Choice
- **Terminal-first CLI (`./run.sh`)**: Used for batch ingestion, chunking, and unattended chapter generation (`fast`, `ai`, `ai-batch`). Terminal execution uses minimal RAM/CPU overhead alongside an 8B local model and gives full control over long-running local inference.
- **SillyTavern + FastAPI (Phase 4)**: Instead of building a separate custom web UI, Phase 4 wraps the RAG pipeline in an async FastAPI OpenAI-compatible `/v1/chat/completions` endpoint so **SillyTavern** serves as the live web frontend.

---

## Phase Progress

### Phase 1: Universal Ingestion & Boundary-Aware Pipeline *(Completed)*
**What changed:**
- Added unified data model (`lorerag/models.py`) separating **narrative prose** from **user direction notes** (so user prompts guide the AI without being copied verbatim as prose).
- Built auto-detecting ingestion adapters (`lorerag/ingest/`):
  - **FictionLab JSON** (`fictionlab.py`): Extracts `assistant` turns as prose, `user` turns as direction notes, and collapses retried/duplicate turns (`dedupe.py`).
  - **SillyTavern JSON / JSONL** (`sillytavern.py`): Supports native `.jsonl` and `.json` exports, skips `is_system` hidden prompts, and expands `{{char}}` placeholders.
  - **Generic JSON** (`generic_json.py`): Handles `chapters` arrays, plain string lists, and nested conversation exports.
  - **TXT Novels** (`txt.py`): Supports both a **single large TXT** (splits on chapter headings or paragraph boundaries) and a **folder of chapter TXT files** (natural sort, junk/cover-page filtering, scraped boilerplate removal).
- Built boundary-aware chunker (`lorerag/chunker.py`): Splits on natural chapter, message, and scene-break boundaries to `[min_words, max_words]` with balanced splits and short-tail rebalancing.
- Added POV detection & 2nd-person → 1st-person conversion (`lorerag/pov.py`) that leaves quoted dialogue untouched.
- Built 3-mode generator (`lorerag/generator.py` + `lorerag/cli.py`):
  - `fast`: Pure Python cleaning + POV conversion + Python or optional Ollama title.
  - `ai`: Local Ollama (`stheno-8k:latest`) uncensored 1st-person rewrite with opening-scene anchor, word-count enforcement, and manual review pause.
  - `ai-batch`: Unattended batch generation for all selected chapters without prompts.
- Added `./run.sh` single launcher script, `.gitignore` whitelist (keeps private novels/outputs out of Git), and unit tests (`tests/test_phase1.py`).

**Tech & Process Used (Phase 1):**
- **Tech:** Python 3 standard library only (`json`, `re`, `difflib`, `urllib`, `argparse`, `unittest`) + local Ollama HTTP API (`http://127.0.0.1:11434`). Zero external pip dependencies required for Phase 1.
- **Process:** `load_source()` → `collapse_retries()` → `build_chunks()` → `generate_fast()` / `generate_ai()` → `~/Novels/<story_name>/chapters/chapter_XX.txt`.

### Phase 2: Embedded Qdrant Lorebook & Rolling Chapter Memory *(Completed)*
**What changed:**
- Added `lorerag/rag/embeddings.py`: Supports local Ollama `/api/embed` (`nomic-embed-text`) with automatic fallback to a deterministic 384-dim `LocalHashEmbedder` so vector search works offline or without pulling extra models.
- Added `lorerag/rag/store.py` (`LoreStore`): Embedded local Qdrant (`qdrant_db/`) with two story-scoped collections:
  - `lorebook`: Stores characters, cultivation realms/magic rules, sects, locations, and world premises. Imports **SillyTavern World Info JSON** (`{"entries": ...}`), generic lore JSON, and FictionLab/SillyTavern scenario metadata.
  - `chapter_memory`: Stores per-chapter summaries + active characters after each chapter finishes, so Chapter `N+1` always knows Chapters `1..N`.
- Hybrid retrieval combines cosine vector similarity with SillyTavern-style keyword triggers and caps injected context at ~850 words (~1,150 tokens) to fit cleanly inside `stheno-8k`'s 8K window.

**Tech & Process Used (Phase 2):**
- **Tech:** `qdrant-client` (embedded local disk mode), Ollama `/api/embed` (`nomic-embed-text`) + 384-dim local hash embedder fallback.
- **Process:** `seed_from_source_doc()` / `import_lorebook_json()` → `query_lore()` + `query_chapter_memory()` → `format_context_bundle(max_words=850)`.

### Phase 3: Cyclic LangGraph Pipeline *(Completed)*
**What changed:**
- Added `lorerag/graph/state.py` (`ChapterState`) and `lorerag/graph/pipeline.py` (`compile_chapter_graph()`), replacing the linear generation loop with a 5-node cyclic `StateGraph`:
  1. `extract_entities`: Pulls characters, sects, realms, and locations from the current chunk.
  2. `retrieve_lore`: Queries Qdrant `lorebook` + `chapter_memory` and weaves them into the prompt as subtle continuity reminders (never wiki dumps).
  3. `draft_chapter`: Calls local Ollama (`stheno-8k:latest`) with the uncensored 1st-person prompt and opening-scene anchor.
  4. `verify_chapter` *(cyclic edge)*: Checks `word_count >= min_words`, opening-scene preservation, and zero JSON/role leakage; loops back to `draft_chapter` (up to 3 attempts) with specific fix instructions if any check fails.
  5. `update_memory`: Summarizes the finished chapter and upserts it into Qdrant `chapter_memory` before the next chapter begins.
- Wired `--lorebook`, `--db`, `--embed-model`, and `--no-rag` into `lorerag/cli.py` and updated `./run.sh` to auto-use `.venv/bin/python`.

**Tech & Process Used (Phase 3):**
- **Tech:** `langgraph` (`StateGraph`, conditional cyclic edges), local Ollama (`stheno-8k:latest`).
- **Process:** `START` → `extract_entities` → `retrieve_lore` → `draft_chapter` → `verify_chapter` ↔ (`draft_chapter` on retry) → `update_memory` → `END`.

### Upcoming Phases
- **Phase 4:** Async **FastAPI** OpenAI-compatible streaming backend connected to **SillyTavern**.
- **Phase 5:** **Unsloth QLoRA** fine-tuning notebook for Colab Pro (L4/T4) on Wuxia/Xianxia/magic-system datasets → GGUF export to Ollama.

---

## Quick Start (Phase 1)

Run interactively:
```bash
./run.sh
```

Run unit tests:
```bash
./run.sh --test
```

Inspect any JSON / JSONL / TXT file or folder without generating:
```bash
./run.sh "Summoned_With_a_Class_That_Hates_Me/Summoned_With_a_Class_That_Hates_Me-2026-12-05 (1).json" --inspect
./run.sh "Martial Peak : Reborn As Yang Kai" --inspect
```

Run unattended AI batch generation (`stheno-8k:latest`):
```bash
./run.sh "Summoned_With_a_Class_That_Hates_Me/Summoned_With_a_Class_That_Hates_Me-2026-12-05 (1).json" --mode ai-batch --chapters 12 --min-words 1000 --max-words 1500
```

Run fast Python auto-clean on a TXT folder or SillyTavern JSONL:
```bash
./run.sh "Martial Peak : Reborn As Yang Kai" --mode fast --chapters 5
./run.sh /path/to/sillytavern_chat.jsonl --mode ai-batch
```
