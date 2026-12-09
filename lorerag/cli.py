"""Terminal CLI for Agentic Lore-RAG (Phases 1-3: Ingestion + Qdrant RAG + LangGraph)."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from lorerag import generator, llm
from lorerag.chunker import build_chunks
from lorerag.ingest import FORMATS, load_source
from lorerag.models import count_words
from lorerag.state import ProjectState, filter_unprocessed_segments
from lorerag.textclean import slugify

NOVELS_ROOT = Path.home() / "Novels"


def _prompt(label: str, default: str = "") -> str:
    suffix = f" [{default}]" if default else ""
    val = input(f"{label}{suffix}: ").strip()
    return val if val else default


def _parse_paths_input(raw: str) -> list[str]:
    raw = raw.strip()
    if (raw.startswith('"') and raw.endswith('"')) or (raw.startswith("'") and raw.endswith("'")):
        return [raw[1:-1]]
    return [raw]


def _print_report(doc, chunks) -> None:
    print(f"\nLoaded: {doc.title} ({doc.fmt})")
    for k, v in doc.report.items():
        print(f"  {k}: {v}")
    counts = [c.words for c in chunks]
    print(f"  Planned chapters: {len(chunks)} (word counts: {counts})")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="lorerag",
        description="Agentic Lore-RAG: FictionLab/SillyTavern/JSON/TXT -> Qdrant Lore-RAG -> LangGraph chapters.",
    )
    p.add_argument(
        "inputs",
        nargs="*",
        help="Input file(s) or folder (FictionLab JSON, SillyTavern JSON/JSONL, generic JSON, TXT file or folder)",
    )
    p.add_argument("--format", choices=FORMATS, default="auto", help="Force input format (default: auto)")
    p.add_argument("--name", help="Story/output folder name (default: derived from source)")
    p.add_argument("--out", help="Custom output directory (default: ~/Novels/<name>/chapters)")
    p.add_argument("--chapters", type=int, default=None, help="Number of chapters to generate (0 = all)")
    p.add_argument("--min-words", type=int, default=None, help="Minimum words per chapter (default: 1000)")
    p.add_argument("--max-words", type=int, default=None, help="Maximum words per chapter (default: 1500)")
    p.add_argument(
        "--mode",
        choices=["fast", "ai", "ai-batch"],
        default=None,
        help="fast (Python clean), ai (LangGraph + Ollama with review pause), or ai-batch (unattended)",
    )
    p.add_argument("--ai-title", action="store_true", help="In fast mode, ask local Ollama for chapter titles")
    p.add_argument("--pov", choices=["auto", "first", "keep"], default="auto", help="POV conversion (default: auto)")
    p.add_argument("--rechunk", action="store_true", help="Ignore natural TXT chapter breaks and re-chunk by word count")
    p.add_argument("--no-dedupe", action="store_true", help="Keep retried/duplicate chat turns")
    p.add_argument("--recursive", action="store_true", help="Scan TXT folder recursively")

    # Phase 2 & 3 (Qdrant RAG + LangGraph)
    p.add_argument("--lorebook", help="Path to SillyTavern World Info JSON or custom lore JSON")
    p.add_argument("--db", help="Path to Qdrant storage folder (default: ~/Novels/<name>/qdrant_db)")
    p.add_argument("--embed-model", default="nomic-embed-text", help="Ollama embedding model (default: nomic-embed-text)")
    p.add_argument("--no-rag", action="store_true", help="Disable Qdrant Lore-RAG and chapter memory")

    # Phase 4 (FastAPI SillyTavern Server) & Phase 5 (QLoRA Dataset Export)
    p.add_argument("--serve", action="store_true", help="Start async FastAPI server for SillyTavern (/v1/chat/completions)")
    p.add_argument("--host", default="127.0.0.1", help="FastAPI bind host (default: 127.0.0.1)")
    p.add_argument("--port", type=int, default=8000, help="FastAPI bind port (default: 8000)")
    p.add_argument("--export-dataset", help="Export ingested novel(s) to QLoRA training JSONL path")
    p.add_argument("--genre", default="Wuxia/Xianxia/Fantasy", help="Genre tag for exported QLoRA dataset")

    p.add_argument("--model", default=llm.DEFAULT_MODEL, help=f"Ollama model (default: {llm.DEFAULT_MODEL})")
    p.add_argument("--ollama-url", default=llm.DEFAULT_URL, help=f"Ollama base URL (default: {llm.DEFAULT_URL})")
    p.add_argument("--overwrite", action="store_true", help="Overwrite existing chapter files and ignore saved state")
    p.add_argument("--from-chapter", type=int, default=None, help="Only generate from chapter N onward (1-based)")
    p.add_argument("--inspect", action="store_true", help="Only parse, chunk, and print stats (no generation)")
    p.add_argument("--non-interactive", action="store_true", help="Run without interactive prompts")
    return p


def _init_rag(args: argparse.Namespace, doc, story_slug: str, out_dir: Path):
    """Initialize Qdrant LoreStore + LangGraph compiled graph if enabled."""
    if args.no_rag:
        return None, None
    try:
        from lorerag.graph import compile_chapter_graph
        from lorerag.rag import LoreStore
    except ImportError as exc:
        print(f"Note: RAG dependencies not installed ({exc}). Running without Qdrant/LangGraph.")
        return None, None

    db_path = Path(os.path.expanduser(args.db)).resolve() if args.db else out_dir.parent / "qdrant_db"
    store = LoreStore(
        db_path=db_path,
        story_id=story_slug,
        embed_model=args.embed_model,
        ollama_url=args.ollama_url,
    )
    seeded = store.seed_from_source_doc(doc)

    lore_path = args.lorebook
    if not lore_path and not args.non_interactive and not args.inspect:
        maybe = _prompt("Optional SillyTavern World Info / Lorebook JSON (Enter to skip)", "")
        lore_path = maybe or None

    imported = 0
    if lore_path:
        lp = Path(os.path.expanduser(lore_path)).resolve()
        if lp.is_file():
            imported = store.import_lorebook_json(lp)
        else:
            print(f"Warning: Lorebook not found: {lp}")

    print(f"  Qdrant RAG: {db_path} (embedder: {store.embed_backend}, seeded: {seeded}, imported: {imported})")
    graph = compile_chapter_graph(store)
    return store, graph


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    # Phase 4: Live FastAPI + SillyTavern backend
    if args.serve:
        import uvicorn
        from lorerag.rag import LoreStore
        from lorerag.server import create_app

        story_slug = slugify(args.name or "sillytavern_live")
        db_path = Path(os.path.expanduser(args.db)).resolve() if args.db else NOVELS_ROOT / story_slug / "qdrant_db"
        store = None
        if not args.no_rag:
            store = LoreStore(
                db_path=db_path,
                story_id=story_slug,
                embed_model=args.embed_model,
                ollama_url=args.ollama_url,
            )
            if args.lorebook:
                lp = Path(os.path.expanduser(args.lorebook)).resolve()
                if lp.is_file():
                    n = store.import_lorebook_json(lp)
                    print(f"Imported {n} lorebook entries from {lp.name}")

        app = create_app(store, ollama_url=args.ollama_url, default_model=args.model)
        print("=" * 64)
        print(f"  Agentic Lore-RAG FastAPI Server (SillyTavern OpenAI API)")
        print(f"  URL: http://{args.host}:{args.port}/v1  |  Model: {args.model}")
        print(f"  Story DB: {story_slug} ({db_path})")
        print("=" * 64)
        uvicorn.run(app, host=args.host, port=args.port)
        return 0

    print("=" * 64)
    print("  Agentic Lore-RAG — Universal Novel Pipeline (Phases 1-5)")
    print("=" * 64)

    raw_inputs = args.inputs
    if not raw_inputs:
        if args.non_interactive:
            print("Error: input path required in --non-interactive mode.", file=sys.stderr)
            return 1
        raw_inputs = _parse_paths_input(_prompt("Path to JSON / JSONL / TXT file or chapter folder"))

    # Phase 5: QLoRA JSONL dataset export
    if args.export_dataset:
        from lorerag.training import export_training_jsonl
        count, out_path = export_training_jsonl(
            raw_inputs,
            args.export_dataset,
            min_words=args.min_words or 800,
            max_words=args.max_words or 1500,
            genre_tag=args.genre,
            recursive=args.recursive,
        )
        print(f"Exported {count} QLoRA training record(s) to: {out_path}")
        return 0

    try:
        doc = load_source(
            raw_inputs,
            fmt=args.format,
            dedupe=not args.no_dedupe,
            recursive=args.recursive,
        )
    except Exception as exc:
        print(f"Error loading input: {exc}", file=sys.stderr)
        return 1

    min_words = args.min_words
    if min_words is None:
        min_words = 1000 if args.non_interactive or args.inspect else int(_prompt("Minimum words per chapter", "1000"))

    max_words = args.max_words
    if max_words is None:
        max_words = 1500 if args.non_interactive or args.inspect else int(_prompt("Maximum words per chapter", "1500"))

    default_slug = slugify(doc.title)
    if args.out:
        out_dir = Path(os.path.expanduser(args.out)).resolve()
        story_slug = slugify(args.name or default_slug)
        project_dir = out_dir.parent
    else:
        story_name = args.name or (default_slug if args.non_interactive else _prompt("Story / output folder name", default_slug))
        story_slug = slugify(story_name)
        project_dir = NOVELS_ROOT / "outputs" / story_slug
        out_dir = project_dir / "chapters"

    # Incremental state: skip already-covered segments from earlier JSON exports unless --overwrite
    state = ProjectState.load(project_dir, story_slug)
    start_index = 1
    if not args.overwrite and state.processed_hashes:
        filtered_doc, skipped_segs = filter_unprocessed_segments(doc, state)
        if skipped_segs > 0:
            print(f"\n[Incremental] Found existing project '{story_slug}' (last saved: Chapter {state.last_chapter_num:02d}).")
            print(f"[Incremental] Skipped {skipped_segs} already-covered narrative segment(s).")
            if not filtered_doc.narrative:
                print("[Incremental] No new narrative content in this export — everything is already up to date!")
                return 0
            doc = filtered_doc
            start_index = state.last_chapter_num + 1

    chunks = build_chunks(
        doc,
        min_words=min_words,
        max_words=max_words,
        respect_chapters=not args.rechunk,
        start_index=start_index,
    )
    if args.from_chapter is not None and args.from_chapter > 1:
        chunks = [c for c in chunks if c.index >= args.from_chapter]
    _print_report(doc, chunks)

    if args.inspect:
        return 0
    if not chunks:
        print("No chapters to generate.")
        return 0

    out_dir.mkdir(parents=True, exist_ok=True)

    if args.chapters is not None:
        num_chapters = len(chunks) if args.chapters <= 0 else min(args.chapters, len(chunks))
    elif args.non_interactive:
        num_chapters = len(chunks)
    else:
        ch_in = _prompt(f"Number of chapters to generate (1-{len(chunks)} or 'all')", "all").lower()
        num_chapters = len(chunks) if ch_in in ("all", "a", "") else min(max(1, int(ch_in)), len(chunks))

    mode = args.mode
    if not mode:
        if args.non_interactive:
            mode = "fast"
        else:
            print("\nSelect Mode:")
            print("  [1] fast     — Python auto-clean (strip markup, 1st-person POV, optional AI title)")
            print("  [2] ai       — LangGraph + Qdrant RAG + Ollama (pause after each chapter)")
            print("  [3] ai-batch — LangGraph + Qdrant RAG + Ollama (generate ALL chapters unattended)")
            m_in = _prompt("Mode (1, 2, or 3)", "3").lower()
            mode = {"1": "fast", "fast": "fast", "2": "ai", "ai": "ai"}.get(m_in, "ai-batch")

    is_batch = (mode == "ai-batch") or args.non_interactive
    is_ai = mode in ("ai", "ai-batch")

    use_ai_title = args.ai_title
    if mode == "fast" and not is_batch and not args.ai_title:
        use_ai_title = _prompt("Ask local Ollama for chapter titles? (y/n)", "n").lower() in ("y", "yes")

    store, graph = _init_rag(args, doc, story_slug, out_dir) if is_ai else (None, None)

    print(f"\nOutput folder: {out_dir}")
    print(f"Mode: {mode} | Chapters: {num_chapters} | Words: {min_words}-{max_words} | POV: {args.pov}\n")

    generated: list[Path] = []
    short_warnings: list[tuple[int, int]] = []

    for pos, chunk in enumerate(chunks[:num_chapters], start=1):
        ch_num = chunk.index
        out_file = out_dir / f"chapter_{ch_num:02d}.txt"

        if out_file.exists() and not args.overwrite:
            existing_text = out_file.read_text(encoding="utf-8")
            existing_wc = count_words(existing_text)
            if existing_wc >= min_words:
                print(f"[Chapter {ch_num:02d}] Already exists ({existing_wc} words): {out_file}")
                if is_batch or _prompt("Skip existing chapter? (y/n)", "y").lower() in ("y", "yes"):
                    if store is not None:
                        from lorerag.graph.pipeline import _summarize_fallback, extract_entities_from_text
                        from lorerag.rag import ChapterMemory
                        first_line = (existing_text.splitlines()[0] if existing_text.splitlines() else f"Chapter {ch_num}").strip()
                        store.upsert_chapter_memory(
                            ChapterMemory(
                                chapter_num=ch_num,
                                title=first_line,
                                summary=_summarize_fallback(existing_text, ch_num, first_line),
                                characters=extract_entities_from_text(existing_text),
                            )
                        )
                    generated.append(out_file)
                    continue

        while True:
            print(f"[Chapter {ch_num:02d}] ({pos}/{num_chapters}) Source chunk: {chunk.words} words...")
            if not is_ai:
                chapter_text = generator.generate_fast(
                    chunk,
                    ai_title=use_ai_title,
                    model=args.model,
                    base_url=args.ollama_url,
                    convert_pov=args.pov,
                )
                wc = count_words(chapter_text)
            else:
                try:
                    if graph is not None:
                        result = graph.invoke({
                            "story_id": story_slug,
                            "chunk": chunk,
                            "min_words": min_words,
                            "max_words": max_words,
                            "pov_mode": args.pov,
                            "model": args.model,
                            "ollama_url": args.ollama_url,
                            "max_attempts": 3,
                            "fast_mode": False,
                        })
                        chapter_text = result["draft"]
                        wc = result["word_count"]
                    else:
                        chapter_text, wc = generator.generate_ai(
                            chunk,
                            min_words=min_words,
                            max_words=max_words,
                            model=args.model,
                            base_url=args.ollama_url,
                            pov_mode=args.pov,
                        )
                except llm.OllamaError as exc:
                    print(f"Error: {exc}", file=sys.stderr)
                    return 1

                if wc < min_words:
                    if is_batch:
                        print(f"  Note: Chapter {ch_num:02d} saved at {wc} words (< {min_words} min) — continuing batch.")
                        short_warnings.append((ch_num, wc))
                    else:
                        print(f"  Warning: Chapter {ch_num:02d} has {wc} words (below {min_words}).")
                        choice = input("  [a] accept & save | [r] regenerate | [s] skip: ").strip().lower()
                        if choice == "r":
                            continue
                        if choice == "s":
                            break

            out_file.write_text(chapter_text, encoding="utf-8")
            state.record_chapter(ch_num, out_file, wc, chunk.segment_hashes)
            state.save(project_dir)
            generated.append(out_file)
            print(f"  Saved: {out_file} ({wc} words)")

            if is_batch or ch_num == num_chapters:
                break

            action = input("  Press [Enter] to continue, [r] to regenerate, or [q] to quit: ").strip().lower()
            if action == "r":
                continue
            if action == "q":
                print(f"\nStopped after Chapter {ch_num:02d}. Files saved in {out_dir}")
                return 0
            break

    print("\n" + "=" * 64)
    print(f"Done! Generated {len(generated)} chapter(s) in:\n  {out_dir}")
    if short_warnings:
        warn_str = ", ".join(f"Ch {c:02d} ({w}w)" for c, w in short_warnings)
        print(f"Chapters below {min_words}-word target: {warn_str}")
    print("=" * 64)
    return 0
