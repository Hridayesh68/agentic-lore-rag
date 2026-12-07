"""TXT adapters: one large TXT file, a folder of chapter TXT files, or a list of files.

* Single large TXT (tens of thousands of words): if it contains >= 2 chapter headings
  ("Chapter 12: ...", "Prologue", "第12章", "12: Title", "# Chapter 3" ...), it is split
  on them into natural chapters. Otherwise it becomes one narrative block that the
  chunker later splits on paragraph / scene-break boundaries.
* Folder / multiple files: natural-sorted (Chapter_2 before Chapter_10); each file is a
  natural chapter (or several, if it contains headings). Junk files such as scraped
  "Cover + URL" pages are skipped and reported.
"""

from __future__ import annotations

import re
from pathlib import Path

from lorerag.models import NARRATIVE, Segment, SourceDocument, count_words
from lorerag.textclean import normalize_text, remove_boilerplate, split_paragraphs

TXT_EXTENSIONS = {".txt", ".text", ".md"}
JUNK_MIN_WORDS = 40
MAX_HEADING_CHARS = 120

HEADING_RE = re.compile(
    r"""^(?:\#{1,6}\s*)?(?:
        (?:chapter|chap\.?|ch\.?|episode|ep\.?|volume|vol\.?|book|part)\s*[\dIVXLCDM]+\b.*
      | (?:prologue|epilogue|interlude|afterword|foreword|side\s+story|extra\s+chapter)\b.*
      | 第\s*[\d一二三四五六七八九十百千零〇两]+\s*[章节回卷].*
      | \d{1,4}\s*[:.\-–—]\s*[^\s\d].*
    )$""",
    re.IGNORECASE | re.VERBOSE,
)


def natural_key(p: Path):
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", p.name.lower())]


def read_text(path: Path) -> str:
    raw = path.read_bytes()
    for enc in ("utf-8-sig", "utf-8", "cp1252"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("latin-1")


def is_heading(paragraph: str) -> bool:
    line = paragraph.strip()
    return "\n" not in line and len(line) <= MAX_HEADING_CHARS and bool(HEADING_RE.match(line))


def _clean_heading(line: str) -> str:
    return re.sub(r"^#{1,6}\s*", "", line.strip()).strip()


def _drop_repeated_title(title: str, paragraphs: list[str]) -> list[str]:
    """Scraped chapters often repeat their title 2-3 times at the top."""
    norm = " ".join(title.lower().split())
    while paragraphs and " ".join(_clean_heading(paragraphs[0]).lower().split()) == norm:
        paragraphs = paragraphs[1:]
    return paragraphs


def split_into_chapters(text: str) -> list[tuple[str | None, str]]:
    """Split normalised text into [(title, body)] using chapter headings."""
    paragraphs = split_paragraphs(text)
    heading_idx = [i for i, p in enumerate(paragraphs) if is_heading(p)]

    if len(heading_idx) >= 2:
        chapters: list[tuple[str | None, str]] = []
        if heading_idx[0] > 0:                       # preamble before first heading
            chapters.append((None, "\n\n".join(paragraphs[: heading_idx[0]])))
        bounds = heading_idx + [len(paragraphs)]
        for start, end in zip(bounds, bounds[1:]):
            title = _clean_heading(paragraphs[start])
            body = _drop_repeated_title(title, paragraphs[start + 1 : end])
            if body:
                chapters.append((title, "\n\n".join(body)))
            elif chapters and chapters[-1][0] is None:
                continue
        # Reject false positives (numbered lists etc.): real chapters are long.
        bodies = [count_words(b) for _, b in chapters]
        if bodies and sum(bodies) / len(bodies) >= 300:
            return chapters

    if paragraphs and is_heading(paragraphs[0]):
        title = _clean_heading(paragraphs[0])
        return [(title, "\n\n".join(_drop_repeated_title(title, paragraphs[1:])))]
    return [(None, text)]


def _is_junk(text: str) -> bool:
    words = text.split()
    if len(words) < JUNK_MIN_WORDS:
        return True
    urls = sum(1 for w in words if w.startswith(("http://", "https://", "www.")))
    return urls / len(words) > 0.2


def _load_files(files: list[Path], *, title: str, fmt: str, path: Path) -> SourceDocument:
    segments: list[Segment] = []
    skipped: list[str] = []
    boilerplate = 0
    ch_index = 0
    for f in files:
        text, removed = remove_boilerplate(normalize_text(read_text(f)))
        boilerplate += removed
        if _is_junk(text):
            skipped.append(f.name)
            continue
        chapters = split_into_chapters(text)
        natural = len(chapters) > 1 or chapters[0][0] is not None or fmt != "txt-file"
        for ch_title, body in chapters:
            if not body.strip():
                continue
            if natural:
                ch_index += 1
            segments.append(
                Segment(
                    text=body,
                    kind=NARRATIVE,
                    chapter_index=ch_index if natural else None,
                    chapter_title=ch_title or (f.stem.replace("_", " ") if natural and fmt != "txt-file" else None),
                    source_ref=f.name,
                )
            )

    doc = SourceDocument(title=title, fmt=fmt, path=str(path), segments=segments)
    doc.report = {
        "files_read": len(files),
        "files_skipped_as_junk": skipped,
        "boilerplate_lines_removed": boilerplate,
        "natural_chapters": ch_index,
        "narrative_words": doc.narrative_words,
    }
    return doc


def load_file(path: Path) -> SourceDocument:
    return _load_files([path], title=path.stem, fmt="txt-file", path=path)


def load_folder(path: Path, recursive: bool = False) -> SourceDocument:
    pattern = "**/*" if recursive else "*"
    files = sorted(
        (p for p in path.glob(pattern) if p.is_file() and p.suffix.lower() in TXT_EXTENSIONS),
        key=natural_key,
    )
    if not files:
        raise ValueError(f"No .txt/.md files found in folder: {path}")
    return _load_files(files, title=path.name, fmt="txt-folder", path=path)


def load_files(paths: list[Path]) -> SourceDocument:
    files = sorted(paths, key=natural_key)
    parent = files[0].parent
    return _load_files(files, title=parent.name, fmt="txt-folder", path=parent)
