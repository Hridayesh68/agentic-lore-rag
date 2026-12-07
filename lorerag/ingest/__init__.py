"""Universal ingestion entry point: ``load_source(paths)`` auto-detects the format."""

from __future__ import annotations

import json
import re
from pathlib import Path

from lorerag.ingest import fictionlab, generic_json, sillytavern, txt
from lorerag.models import SourceDocument

FORMATS = ("auto", "fictionlab", "sillytavern", "json", "txt")


def _parse_json_or_jsonl(path: Path):
    raw = txt.read_text(path)
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        records = []
        for line in raw.splitlines():
            line = line.strip()
            if line:
                records.append(json.loads(line))   # raises if it is not JSONL either
        return records


def _clean_title(title: str) -> str:
    title = re.sub(r"-\d{4}-\d{2}-\d{2}.*$", "", title)      # export timestamps
    title = re.sub(r"\s*\(\d+\)\s*$", "", title)             # "file (1)"
    return title.strip() or "Untitled Novel"


def load_source(
    paths: list[str | Path] | str | Path,
    fmt: str = "auto",
    *,
    dedupe: bool = True,
    recursive: bool = False,
    include_system: bool = False,
) -> SourceDocument:
    if isinstance(paths, (str, Path)):
        paths = [paths]
    resolved = [Path(p).expanduser().resolve() for p in paths]
    for p in resolved:
        if not p.exists():
            raise FileNotFoundError(p)

    # Several paths -> must be TXT chapter files.
    if len(resolved) > 1:
        bad = [p for p in resolved if p.is_dir() or p.suffix.lower() not in txt.TXT_EXTENSIONS]
        if bad:
            raise ValueError("Multiple inputs are only supported for .txt/.md chapter files.")
        doc = txt.load_files(resolved)
        doc.title = _clean_title(doc.title)
        return doc

    path = resolved[0]
    if path.is_dir():
        doc = txt.load_folder(path, recursive=recursive)
    elif fmt == "txt" or (fmt == "auto" and path.suffix.lower() in txt.TXT_EXTENSIONS):
        doc = txt.load_file(path)
    else:
        data = _parse_json_or_jsonl(path)
        if fmt == "fictionlab" or (fmt == "auto" and fictionlab.detect(data)):
            doc = fictionlab.load(data, path, dedupe=dedupe)
        elif fmt == "sillytavern" or (fmt == "auto" and sillytavern.detect(data)):
            doc = sillytavern.load(data, path, dedupe=dedupe, include_system=include_system)
        else:
            doc = generic_json.load(data, path, dedupe=dedupe)

    doc.title = _clean_title(doc.title)
    if not doc.narrative:
        raise ValueError(f"No narrative text found in {path} (format: {doc.fmt}).")
    return doc


__all__ = ["FORMATS", "load_source"]
