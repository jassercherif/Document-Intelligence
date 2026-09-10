"""Shared text-quality filters for the ingestion pipeline.

Real-world PDFs frequently contain table-of-contents pages whose
entries are visually connected to their page numbers by runs of dot
leaders (``.  .  .  .  .``). These lines are pure noise downstream:

* they must never become heading candidates (a TOC entry repeating a
  chapter title would shadow the real body heading), and
* they must never reach the retrieval index as chunk text.

Both the typography analyzer and the chunker import from this module
so the rule lives in exactly one place.

Implementation note: these helpers are deliberately regex-free.
Naive leader patterns such as ``(?:\\s*\\.)+$`` carry ambiguous nested
quantifiers and can backtrack catastrophically on long leader lines;
the linear scans below cannot.
"""

from __future__ import annotations

# Characters a pure leader line may contain.
_LEADER_CHARS = frozenset(". \t ")

# A leader run must contain at least this many dots.
_MIN_LEADER_DOTS = 3


def is_toc_leader_line(text: str) -> bool:
    """True when `text` is nothing but dot leaders and whitespace."""

    stripped = text.strip()

    if len(stripped) < _MIN_LEADER_DOTS:
        return False

    for char in stripped:
        if char not in _LEADER_CHARS:
            return False

    return stripped.count(".") >= _MIN_LEADER_DOTS


def strip_toc_leaders(text: str) -> str:
    """Remove leader runs attached to the start/end of `text`.

    Only runs of at least ``_MIN_LEADER_DOTS`` dots are removed, so
    ordinary punctuation ("...", "3.14") is left untouched. Returns
    the text unchanged when no leader pattern is present.
    """

    # Trailing run.
    end = len(text)

    while end > 0 and text[end - 1] in _LEADER_CHARS:
        end -= 1

    if text[end:].count(".") >= _MIN_LEADER_DOTS:
        text = text[:end]

    # Leading run.
    start = 0

    while start < len(text) and text[start] in _LEADER_CHARS:
        start += 1

    if text[:start].count(".") >= _MIN_LEADER_DOTS:
        text = text[start:]

    return text
