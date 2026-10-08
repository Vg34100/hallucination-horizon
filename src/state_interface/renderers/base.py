"""Renderer interface and shared decoding helpers.

A renderer is a deterministic pair:

* ``render(state) -> str``: the serialized state block;
* ``decode(text) -> frozenset[Fact]``: a strict parser back to canonical facts.

Decoders are deliberately strict: every line must match a known pattern and no
fact may appear twice. Unrecognised content (e.g. an added hint) is a
``DecodeError``, which makes the equivalence check fail.
"""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from typing import ClassVar, Iterable

from state_interface.state import CanonicalGridState, Fact


class DecodeError(ValueError):
    """Rendered text could not be decoded into canonical facts."""


class Renderer(ABC):
    serializer_id: ClassVar[str]
    version: ClassVar[str]

    @abstractmethod
    def render(self, state: CanonicalGridState) -> str: ...

    @abstractmethod
    def decode(self, text: str) -> frozenset[Fact]: ...

    def expected_facts(self, state: CanonicalGridState) -> frozenset[Fact]:
        """Facts this renderer must encode exactly. v1 renderers expose the
        canonical state only; legal-action-exposing renderers add the derived
        legal-action set (``legal_observation_facts``)."""
        return state.canonical_facts()

    @property
    def qualified_id(self) -> str:
        return f"{self.serializer_id}@{self.version}"


COORD_RE = r"\((-?\d+), (-?\d+)\)"
INT_RE = r"(-?\d+)"
WORD_RE = r"([a-z_]+)"


def legal_action_facts(state: CanonicalGridState) -> frozenset[Fact]:
    """Derived observation facts: one ("legal_action", a) per legal action."""
    from state_interface.gridworld import valid_actions  # noqa: PLC0415

    return frozenset(("legal_action", a) for a in valid_actions(state))


def legal_observation_facts(state: CanonicalGridState) -> frozenset[Fact]:
    return state.canonical_facts() | legal_action_facts(state)


def fmt_coord(c: tuple[int, int]) -> str:
    return f"({c[0]}, {c[1]})"


def full_match(pattern: str, line: str) -> re.Match[str] | None:
    return re.fullmatch(pattern, line)


def unique_factset(facts: Iterable[Fact]) -> frozenset[Fact]:
    facts = list(facts)
    seen: set[Fact] = set()
    for f in facts:
        if f in seen:
            raise DecodeError(f"duplicate fact {f!r}")
        seen.add(f)
    return frozenset(facts)


# Direction words are decoded relative to the *decoded* axis facts, so a
# rendering that pairs "north" with a southward delta is rejected.
_OPPOSITE = {"north": "south", "south": "north", "east": "west", "west": "east"}


def direction_word_for_delta(
    dx: int, dy: int, x_toward: str, y_toward: str
) -> str | None:
    if (dx, dy) == (1, 0):
        return x_toward
    if (dx, dy) == (-1, 0):
        return _OPPOSITE.get(x_toward)
    if (dx, dy) == (0, 1):
        return y_toward
    if (dx, dy) == (0, -1):
        return _OPPOSITE.get(y_toward)
    return None
