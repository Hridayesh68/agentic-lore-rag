"""Cyclic 5-node LangGraph pipeline for Lore-RAG chapter generation.

Nodes:
  1. extract_entities  -> pull character/sect/location/cultivation terms from chunk
  2. retrieve_lore     -> query Qdrant `lorebook` + `chapter_memory` (strict token cap)
  3. draft_chapter     -> build lore-grounded uncensored prompt & call local Ollama
  4. verify_chapter    -> check word count, opening-scene anchor, and no JSON/role leakage
                          (cyclic edge back to `draft_chapter` up to `max_attempts`)
  5. update_memory     -> summarize finished chapter & upsert into Qdrant `chapter_memory`
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Callable

from langgraph.graph import END, START, StateGraph

from lorerag import generator, llm
from lorerag.graph.state import ChapterState
from lorerag.models import Chunk, count_words
from lorerag.rag.store import ChapterMemory, LoreStore
from lorerag.textclean import strip_markup

_SKIP_CAPS = {
    "The", "A", "An", "I", "My", "Me", "You", "Your", "He", "She", "It", "They", "We",
    "This", "That", "These", "Those", "Then", "When", "Where", "While", "After", "Before",
    "Chapter", "Day", "But", "And", "Or", "If", "As", "In", "On", "At", "To", "For",
    "From", "With", "By", "Not", "No", "Yes", "What", "Who", "Why", "How", "All", "Some",
}

_LEAK_RE = re.compile(
    r'("role"\s*:\s*"(?:user|assistant|system)"|\[Context for next segment:|"is_user"\s*:)',
    re.IGNORECASE,
)

LlmFn = Callable[[str, str, str], str]


def extract_entities_from_text(text: str, limit: int = 15) -> list[str]:
    """Extract likely proper nouns, sects, realms, and recurring terms."""
    clean = strip_markup(text)
    # Multi-word capitalized phrases (e.g. "Azure Cloud Sect", "High Priestess Seraphine")
    phrases = re.findall(r"\b[A-Z][a-zA-Z'’\-]+(?:\s+[A-Z][a-zA-Z'’\-]+){1,3}\b", clean)
    singles = re.findall(r"\b[A-Z][a-zA-Z'’\-]{2,}\b", clean)

    counts: Counter[str] = Counter()
    for p in phrases:
        if p.split()[0] not in _SKIP_CAPS:
            counts[p] += 2
    for s in singles:
        if s not in _SKIP_CAPS:
            counts[s] += 1

    return [name for name, _ in counts.most_common(limit)]


def _opening_keywords(prose: str) -> list[str]:
    clean = strip_markup(prose)
    first_chunk = " ".join(clean.split()[:45]).lower()
    words = re.findall(r"[a-z]{4,}", first_chunk)
    stop = {"that", "this", "with", "from", "have", "were", "been", "they", "their", "your", "into", "when", "what"}
    seen: list[str] = []
    for w in words:
        if w not in stop and w not in seen:
            seen.append(w)
        if len(seen) >= 6:
            break
    return seen


def _summarize_fallback(prose: str, chapter_num: int, title: str) -> str:
    """Fast extractive summary if Ollama summarization is skipped or unavailable."""
    lines = [ln.strip() for ln in prose.splitlines() if ln.strip() and not ln.lower().startswith("chapter ")]
    joined = " ".join(lines)
    words = joined.split()
    if len(words) <= 90:
        return joined
    head = " ".join(words[:50])
    tail = " ".join(words[-40:])
    return f"{head} ... {tail}"


def build_rag_prompt(state: ChapterState) -> str:
    """Inject Qdrant lorebook + rolling chapter memory smoothly into the chapter prompt."""
    chunk: Chunk = state["chunk"]
    attempt = state.get("attempt", 0)
    issues = state.get("issues") or []

    base = generator.build_ai_prompt(
        chunk,
        min_words=state.get("min_words", 1000),
        max_words=state.get("max_words", 1500),
        expand_retry=(attempt > 0),
        pov_mode=state.get("pov_mode", "first"),
    )

    rag_sections: list[str] = []
    if state.get("memory_context"):
        rag_sections.append(
            "CONTINUITY MEMORY (events from earlier chapters — use seamlessly to maintain consistency, "
            "do NOT recap or repeat them as new events):\n" + state["memory_context"]
        )
    if state.get("lore_context"):
        rag_sections.append(
            "WORLD & LOREBOOK FACTS (subtle background knowledge — weave naturally into prose, "
            "never sound like a wiki entry):\n" + state["lore_context"]
        )
    if issues and attempt > 0:
        rag_sections.append(
            "FIX THESE ISSUES FROM PREVIOUS DRAFT:\n" + "\n".join(f"- {iss}" for iss in issues)
        )

    if not rag_sections:
        return base

    rag_block = "\n\n".join(rag_sections) + "\n\n"
    return base.replace("Source Narrative (", rag_block + "Source Narrative (", 1)


def compile_chapter_graph(
    store: LoreStore | None,
    *,
    llm_fn: LlmFn | None = None,
    use_llm_summary: bool = True,
):
    """Build and compile the cyclic LangGraph StateGraph for chapter generation."""

    def call_llm(prompt: str, model: str, url: str) -> str:
        if llm_fn is not None:
            return llm_fn(prompt, model, url)
        return llm.generate(prompt, model=model, base_url=url, stream=True)

    def node_extract_entities(state: ChapterState) -> dict:
        chunk: Chunk = state["chunk"]
        entities = extract_entities_from_text(chunk.prose)
        return {"entities": entities, "attempt": 0, "best_draft": "", "best_word_count": 0, "issues": []}

    def node_retrieve_lore(state: ChapterState) -> dict:
        if store is None:
            return {"lore_context": "", "memory_context": ""}
        chunk: Chunk = state["chunk"]
        lore_ctx, mem_ctx = store.format_context_bundle(
            chunk.prose,
            current_chapter=chunk.index,
            entities=state.get("entities") or [],
            max_words=850,
        )
        return {"lore_context": lore_ctx, "memory_context": mem_ctx}

    def node_draft_chapter(state: ChapterState) -> dict:
        chunk: Chunk = state["chunk"]
        attempt = state.get("attempt", 0) + 1
        if state.get("fast_mode"):
            draft = generator.generate_fast(
                chunk,
                model=state.get("model", llm.DEFAULT_MODEL),
                base_url=state.get("ollama_url", llm.DEFAULT_URL),
                convert_pov=state.get("pov_mode", "auto"),
            )
        else:
            prompt = build_rag_prompt(state)
            draft = call_llm(
                prompt,
                state.get("model", llm.DEFAULT_MODEL),
                state.get("ollama_url", llm.DEFAULT_URL),
            ).strip() + "\n"

        wc = count_words(draft)
        best_draft = state.get("best_draft", "")
        best_wc = state.get("best_word_count", 0)
        if wc >= best_wc:
            best_draft, best_wc = draft, wc

        return {
            "draft": draft,
            "word_count": wc,
            "best_draft": best_draft,
            "best_word_count": best_wc,
            "attempt": attempt,
        }

    def node_verify_chapter(state: ChapterState) -> dict:
        if state.get("fast_mode"):
            return {"verified": True, "issues": []}

        draft = state.get("draft", "")
        wc = state.get("word_count", 0)
        min_words = state.get("min_words", 1000)
        chunk: Chunk = state["chunk"]
        issues: list[str] = []

        if wc < min_words:
            issues.append(f"Word count is {wc}, which is below minimum {min_words}.")

        if _LEAK_RE.search(draft):
            issues.append("Output contains raw JSON or role markers; strip all metadata.")

        # Opening scene preservation check: at least 2 of the opening keywords should appear in the first 180 words
        opening_kws = _opening_keywords(chunk.prose)
        if len(opening_kws) >= 3:
            draft_head = " ".join(draft.split()[:180]).lower()
            hits = sum(1 for kw in opening_kws if kw in draft_head)
            if hits < 2:
                issues.append(
                    "Opening scene was skipped or summarized; start directly from the first paragraph of the source."
                )

        verified = len(issues) == 0
        if not verified and state.get("attempt", 1) < state.get("max_attempts", 3):
            print(f"  [Verify] Attempt {state['attempt']} failed ({'; '.join(issues)}). Retrying...")
        return {"verified": verified, "issues": issues}

    def route_after_verify(state: ChapterState) -> str:
        if state.get("verified"):
            return "update_memory"
        if state.get("attempt", 1) < state.get("max_attempts", 3):
            return "draft_chapter"
        return "update_memory"

    def node_update_memory(state: ChapterState) -> dict:
        final_text = state.get("best_draft") or state.get("draft") or ""
        chunk: Chunk = state["chunk"]
        first_line = (final_text.splitlines()[0] if final_text.splitlines() else f"Chapter {chunk.index}").strip()

        summary = ""
        if use_llm_summary and not state.get("fast_mode") and llm_fn is None:
            sum_prompt = (
                "Summarize the key plot events, character changes, powerups, injuries, and current location "
                "from this chapter in 3-5 concise sentences for continuity memory. Output ONLY the summary:\n\n"
                f"{final_text[:3500]}"
            )
            try:
                summary = llm.generate(
                    sum_prompt,
                    model=state.get("model", llm.DEFAULT_MODEL),
                    base_url=state.get("ollama_url", llm.DEFAULT_URL),
                    num_ctx=4096,
                    num_predict=220,
                    stream=False,
                )
            except Exception:
                summary = ""

        if not summary:
            summary = _summarize_fallback(final_text, chunk.index, first_line)

        if store is not None:
            store.upsert_chapter_memory(
                ChapterMemory(
                    chapter_num=chunk.index,
                    title=first_line,
                    summary=summary,
                    characters=state.get("entities") or [],
                )
            )
        return {"summary": summary, "draft": final_text, "word_count": count_words(final_text)}

    graph = StateGraph(ChapterState)
    graph.add_node("extract_entities", node_extract_entities)
    graph.add_node("retrieve_lore", node_retrieve_lore)
    graph.add_node("draft_chapter", node_draft_chapter)
    graph.add_node("verify_chapter", node_verify_chapter)
    graph.add_node("update_memory", node_update_memory)

    graph.add_edge(START, "extract_entities")
    graph.add_edge("extract_entities", "retrieve_lore")
    graph.add_edge("retrieve_lore", "draft_chapter")
    graph.add_edge("draft_chapter", "verify_chapter")
    graph.add_conditional_edges(
        "verify_chapter",
        route_after_verify,
        {"draft_chapter": "draft_chapter", "update_memory": "update_memory"},
    )
    graph.add_edge("update_memory", END)

    return graph.compile()
