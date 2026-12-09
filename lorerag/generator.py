"""Chapter generator: fast (Python clean) and AI (local Ollama uncensored rewrite)."""

from __future__ import annotations

import re

from lorerag import llm, pov
from lorerag.models import Chunk, count_words
from lorerag.textclean import strip_markup

_STOPWORDS = {
    "the", "a", "an", "i", "my", "me", "and", "or", "but", "in", "on", "at",
    "to", "of", "is", "was", "are", "were", "it", "that", "this", "as", "with",
}


def make_python_title(prose: str, chapter_num: int, title_hint: str | None = None) -> str:
    """Build a clean chapter title from title_hint or opening prose."""
    if title_hint:
        cleaned = re.sub(r"^(?:chapter\s*)?\d+\s*[:.\-–—]\s*", "", title_hint, flags=re.IGNORECASE).strip()
        if cleaned:
            return f"Chapter {chapter_num}: {cleaned}"
    for line in prose.splitlines():
        line = line.strip()
        if len(line) >= 20:
            words = re.findall(r"[A-Za-z][A-Za-z'\-]+", line)
            keywords = [w.capitalize() for w in words if w.lower() not in _STOPWORDS][:4]
            if keywords:
                return f"Chapter {chapter_num}: {' '.join(keywords)}"
    return f"Chapter {chapter_num}"


def make_ai_title(
    prose: str,
    chapter_num: int,
    *,
    model: str = llm.DEFAULT_MODEL,
    base_url: str = llm.DEFAULT_URL,
    title_hint: str | None = None,
) -> str:
    """Ask local Ollama for a short evocative chapter title, falling back to Python."""
    prompt = (
        "Read this novel chapter excerpt and output ONLY a short, evocative chapter title "
        "(3 to 6 words, no quotes, no numbering, no commentary):\n\n"
        f"{prose[:1500]}"
    )
    try:
        raw = llm.generate(prompt, model=model, base_url=base_url, num_ctx=4096, num_predict=30, stream=False)
        title = raw.splitlines()[0].strip().strip('"\'*# ')
        title = re.sub(r"^Chapter\s+\d+\s*[:\-—]\s*", "", title, flags=re.IGNORECASE).strip()
        if title:
            return f"Chapter {chapter_num}: {title}"
    except Exception:
        pass
    return make_python_title(prose, chapter_num, title_hint=title_hint)


def _clean_for_prose(text: str, convert_pov: str = "auto") -> str:
    cleaned = strip_markup(text)
    cleaned = re.sub(r"\{\{user\}\}['’]s\b", "my", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\{\{user\}\}", "me", cleaned, flags=re.IGNORECASE)
    if convert_pov == "first" or (convert_pov == "auto" and pov.detect_pov(cleaned) == "second"):
        cleaned = pov.second_to_first(cleaned)
    return cleaned


def generate_fast(
    chunk: Chunk,
    *,
    ai_title: bool = False,
    model: str = llm.DEFAULT_MODEL,
    base_url: str = llm.DEFAULT_URL,
    convert_pov: str = "auto",
) -> str:
    """Generate a chapter using pure Python cleaning + optional Ollama title."""
    prose = _clean_for_prose(chunk.prose, convert_pov=convert_pov)
    if ai_title:
        title = make_ai_title(prose, chunk.index, model=model, base_url=base_url, title_hint=chunk.title_hint)
    else:
        title = make_python_title(prose, chunk.index, title_hint=chunk.title_hint)
    return f"{title}\n\n{prose}\n"


def build_ai_prompt(
    chunk: Chunk,
    *,
    min_words: int = 1000,
    max_words: int = 1500,
    expand_retry: bool = False,
    pov_mode: str = "first",
) -> str:
    """Build the full-formatting uncensored novel prompt with opening-scene anchor."""
    clean_source = strip_markup(chunk.prose)
    clean_source = re.sub(r"\{\{user\}\}['’]s\b", "my", clean_source, flags=re.IGNORECASE)
    clean_source = re.sub(r"\{\{user\}\}", "me", clean_source, flags=re.IGNORECASE)

    opening_anchor = " ".join(clean_source.split()[:25])

    notes_block = ""
    if chunk.notes:
        joined = "\n".join(f"- {n}" for n in chunk.notes)
        notes_block = (
            "\nAuthor Direction Notes (reference ONLY for plot intent and pacing — "
            "do NOT copy these notes verbatim as prose):\n"
            f"{joined}\n"
        )

    title_line = (
        f"Chapter {chunk.index}: {chunk.title_hint}"
        if chunk.title_hint
        else f"Chapter {chunk.index}: <Evocative Title>"
    )

    convert_to_first = pov_mode == "first" or (pov_mode == "auto" and pov.detect_pov(clean_source) == "second")
    pov_rule = (
        "3. Rewrite the entire narrative into FIRST-PERSON POV ('I', 'my', 'me') from second-person ('you').\n"
        if convert_to_first
        else "3. Preserve the original point of view consistently throughout (do NOT change 3rd-person to 1st-person).\n"
    )

    retry_hint = ""
    if expand_retry:
        retry_hint = (
            f"\nIMPORTANT: Your previous draft was too short. You MUST write at least {min_words} words "
            f"(target {min_words}-{max_words} words). Preserve every single scene from the very first "
            "paragraph through the final paragraph — all dialogue, sensory details, and internal monologue.\n"
        )

    return (
        "You are a professional novelist adapting a story draft into a polished novel chapter.\n"
        "STRICT RULES:\n"
        f"1. Start with a single title line: {title_line}\n"
        f"2. BEGIN IMMEDIATELY with the exact opening scene of the source text (starting from: \"{opening_anchor}...\"). "
        "Do NOT skip the opening scene, do NOT summarize the setup, and do NOT jump ahead to later events.\n"
        f"{pov_rule}"
        "4. Maintain the exact chronological story flow, events, characters, and dialogue from first line to last line without changing the plot. Fix all grammatical errors, smooth awkward phrasing, and elevate the vocabulary so the prose reads like a polished published novel.\n"
        "5. Remove all JSON roles, metadata, markdown formatting (*, **), and RPG date/location headers.\n"
        "6. Keep the tone completely UNCENSORED and faithful to the source, including mature, dark, violent, or adult content. Never sanitize, fade to black, or refuse.\n"
        f"7. Target {min_words}-{max_words} words (minimum {min_words} words strictly required).\n"
        "8. Output ONLY the chapter title and novel prose. No commentary, no notes, no preamble.\n"
        f"{retry_hint}"
        f"{notes_block}\n"
        "Source Narrative (rewrite ALL of this from the very first sentence):\n"
        f"{clean_source}\n"
    )


def generate_ai(
    chunk: Chunk,
    *,
    min_words: int = 1000,
    max_words: int = 1500,
    model: str = llm.DEFAULT_MODEL,
    base_url: str = llm.DEFAULT_URL,
    max_attempts: int = 3,
    pov_mode: str = "first",
) -> tuple[str, int]:
    """Generate a chapter via local Ollama, retrying up to max_attempts if below min_words.

    Returns (best_text, word_count).
    """
    best_text = ""
    best_wc = 0
    for attempt in range(1, max_attempts + 1):
        prompt = build_ai_prompt(
            chunk,
            min_words=min_words,
            max_words=max_words,
            expand_retry=(attempt > 1),
            pov_mode=pov_mode,
        )
        candidate = llm.generate(prompt, model=model, base_url=base_url, stream=True)
        wc = count_words(candidate)
        if wc > best_wc:
            best_text, best_wc = candidate, wc
        if wc >= min_words:
            return best_text.strip() + "\n", best_wc
        print(f"  Attempt {attempt}/{max_attempts} produced {wc} words (< {min_words} min). Retrying with expansion...")
    return best_text.strip() + "\n", best_wc
