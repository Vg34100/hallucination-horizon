"""Strict action parsing.

Primary rule (``strict_exact_label/v1``): after stripping surrounding
whitespace, the output must be exactly one permitted action label. Anything
else is a parse failure, recorded as data. There is no fallback: a failure is
never replaced with a random or heuristic move.

``parse_action_lenient`` is a *diagnostic only* (for example, to measure how
many failures are formatting such as ``"N."`` or ``"**N**"``). It never feeds
the primary metrics.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable, Sequence

from state_interface.state import ACTION_DIRECTIONS, ACTIONS

STRICT_PARSER_ID = "strict_exact_label/v1"
LENIENT_PARSER_ID = "lenient_single_label/v1"


@dataclass(frozen=True)
class ParseResult:
    action: str | None
    ok: bool
    failure_reason: str | None = None
    action_set: tuple[str, ...] | None = None  # legal_set parser only


def parse_action_strict(raw: str | None, labels: Sequence[str] = ACTIONS) -> ParseResult:
    if raw is None:
        return ParseResult(None, False, "no_output")
    text = raw.strip()
    if not text:
        return ParseResult(None, False, "empty")
    if text in labels:
        return ParseResult(text, True)
    return ParseResult(None, False, "not_exact_label")


_WRAPPERS = "*`\"' "


def parse_action_lenient(raw: str | None, labels: Sequence[str] = ACTIONS) -> str | None:
    if raw is None:
        return None
    text = raw.strip().strip(_WRAPPERS).rstrip(".").strip(_WRAPPERS)
    if text.upper() in labels:
        return text.upper()
    by_word = {ACTION_DIRECTIONS[a]: a for a in labels if a in ACTION_DIRECTIONS}
    return by_word.get(text.lower())


# ---------------------------------------------------------------------------
# CALIBRATION parser for reasoning elicitation (final_line/v1). Primary rule:
# the last non-empty line, stripped, must be exactly "FINAL: X" with X a
# permitted label. Anything else is a parse failure. No fallback.
# ---------------------------------------------------------------------------
FINAL_LINE_PARSER_ID = "final_line/v1"
LENIENT_FINAL_PARSER_ID = "lenient_any_final/v1"


def parse_action_final_line(raw: str | None, labels: Sequence[str] = ACTIONS) -> ParseResult:
    if raw is None:
        return ParseResult(None, False, "no_output")
    lines = [line.strip() for line in raw.strip().splitlines() if line.strip()]
    if not lines:
        return ParseResult(None, False, "empty")
    m = re.fullmatch(r"FINAL: (\S+)", lines[-1])
    if m and m[1] in labels:
        return ParseResult(m[1], True)
    return ParseResult(None, False, "no_exact_final_line")


def parse_action_lenient_final(raw: str | None, labels: Sequence[str] = ACTIONS) -> str | None:
    """Diagnostic only: last 'final: X' anywhere, ignoring case and markdown."""
    if raw is None:
        return None
    hits = re.findall(r"final\s*(?:answer)?\s*[:\-]\s*[*`\"']*\s*([A-Za-z]+)", raw, flags=re.IGNORECASE)
    for h in reversed(hits):
        if h.upper() in labels:
            return h.upper()
        word = {ACTION_DIRECTIONS[a]: a for a in labels if a in ACTION_DIRECTIONS}.get(h.lower())
        if word:
            return word
    return None


# ---------------------------------------------------------------------------
# CALIBRATION parser for the legal-action extraction diagnostic
# (legal_set_final_line/v1): last non-empty line must be exactly
# "LEGAL: A, B, ..." with distinct permitted labels (any order).
# ---------------------------------------------------------------------------
LEGAL_SET_PARSER_ID = "legal_set_final_line/v1"
LENIENT_LEGAL_PARSER_ID = "lenient_any_legal/v1"


def parse_legal_set(raw: str | None, labels: Sequence[str] = ACTIONS) -> ParseResult:
    if raw is None:
        return ParseResult(None, False, "no_output")
    lines = [line.strip() for line in raw.strip().splitlines() if line.strip()]
    if not lines:
        return ParseResult(None, False, "empty")
    m = re.fullmatch(r"LEGAL: (\S+(?:, \S+)*)", lines[-1])
    if not m:
        return ParseResult(None, False, "no_exact_legal_line")
    items = m[1].split(", ")
    if any(i not in labels for i in items) or len(set(items)) != len(items):
        return ParseResult(None, False, "invalid_or_duplicate_label")
    return ParseResult(None, True, action_set=tuple(a for a in labels if a in items))


def parse_legal_set_lenient(raw: str | None, labels: Sequence[str] = ACTIONS) -> str | None:
    """Diagnostic only: last 'legal: ...' line anywhere, ignoring case/markdown; returns 'N,E' style."""
    if raw is None:
        return None
    hits = re.findall(r"legal\s*(?:moves|actions)?\s*:\s*[*`]*\s*([A-Za-z ,]+)", raw, flags=re.IGNORECASE)
    for h in reversed(hits):
        items = {t.strip().upper() for t in h.split(",") if t.strip()}
        if items and items <= set(labels):
            return ",".join(a for a in labels if a in items)
    return None


# parser id -> (primary parser, lenient diagnostic parser id, lenient parser)
PARSERS: dict[str, tuple[Callable[[str | None], ParseResult], str, Callable[[str | None], str | None]]] = {
    STRICT_PARSER_ID: (parse_action_strict, LENIENT_PARSER_ID, parse_action_lenient),
    FINAL_LINE_PARSER_ID: (parse_action_final_line, LENIENT_FINAL_PARSER_ID, parse_action_lenient_final),
    LEGAL_SET_PARSER_ID: (parse_legal_set, LENIENT_LEGAL_PARSER_ID, parse_legal_set_lenient),
}
TASKS = ("next_action", "legal_moves")
