"""Point-of-view detection and rule-based 2nd-person -> 1st-person conversion."""

from __future__ import annotations

import re

_QUOTED = re.compile(r'(".*?"|“.*?”)', re.DOTALL)

FIRST = {"i", "me", "my", "mine", "myself"}
SECOND = {"you", "your", "yours", "yourself"}
THIRD = {"he", "him", "his", "she", "her", "hers", "himself", "herself"}


def detect_pov(text: str) -> str:
    """Return 'first', 'second' or 'third' based on pronouns in narration (not dialogue)."""
    narration = _QUOTED.sub(" ", text)
    words = re.findall(r"[a-z']+", narration.lower())
    total = max(1, len(words))
    first = sum(w in FIRST for w in words)
    second = sum(w in SECOND for w in words)
    third = sum(w in THIRD for w in words)
    if second / total > 0.012 and second >= first:
        return "second"
    if first / total > 0.015 and first >= third * 0.6:
        return "first"
    return "third"


def _match_case(replacement: str, original: str) -> str:
    if original.isupper() and len(original) > 1:
        return replacement.upper()
    if original[:1].isupper():
        return replacement[:1].upper() + replacement[1:]
    return replacement


_OBJECT_PREPS = (
    "to|at|for|with|from|on|in|into|of|by|near|beside|behind|before|toward|towards|against|"
    "around|over|under|between|past|through|upon|about|like|than|as"
)
_OBJECT_VERBS = (
    "drags|pulls|pushes|grabs|holds|watches|sees|tells|asks|gives|hands|shows|leaves|finds|"
    "hits|strikes|catches|saves|helps|warns|calls|meets|passes|follows|blocks|faces|touches|"
    "nudges|bumps|greets|kisses|hugs|stares at|glares at|looks at|smiles at|pins|lifts|carries"
)

_RULES: list[tuple[str, str]] = [
    (r"\{\{user\}\}['’]s\b", "my"),
    (r"\{\{user\}\}", "me"),
    (r"\byou['’]re\b", "I'm"),
    (r"\byou['’]ve\b", "I've"),
    (r"\byou['’]ll\b", "I'll"),
    (r"\byou['’]d\b", "I'd"),
    (r"\byourself\b", "myself"),
    (r"\byours\b", "mine"),
    (r"\byour\b", "my"),
    (r"\byou\s+are\b", "I am"),
    (r"\byou\s+were\b", "I was"),
    (rf"\b({_OBJECT_PREPS})\s+you\b", r"\1 me"),
    (rf"\b({_OBJECT_VERBS})\s+you\b", r"\1 me"),
    (r"\byou\b", "I"),
]


def _convert_narration(segment: str) -> str:
    out = segment
    for pattern, repl in _RULES:
        if r"\1" in repl:
            out = re.sub(pattern, repl, out, flags=re.IGNORECASE)
        else:
            out = re.sub(pattern, lambda m, r=repl: _match_case(r, m.group(0)), out, flags=re.IGNORECASE)
    return out


def second_to_first(text: str) -> str:
    """Convert 2nd-person narration to 1st-person, leaving quoted dialogue untouched."""
    parts = _QUOTED.split(text)
    for i in range(0, len(parts), 2):
        parts[i] = _convert_narration(parts[i])
    return "".join(parts)
