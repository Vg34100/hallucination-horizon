"""Canonical fully observable grid state: the single source of truth.

Every serializer renders a ``CanonicalGridState`` and every serializer's
decoder must recover exactly ``state.canonical_facts()``.

Coordinate convention (fixed, shared with the legacy ``core.types``):

* positions are ``(x, y)``;
* ``(0, 0)`` is the north-west corner;
* ``x`` increases toward the east, ``y`` increases toward the south;
* ``N = (0, -1)``, ``S = (0, +1)``, ``E = (+1, 0)``, ``W = (-1, 0)``.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any, Iterable, Mapping

Coord = tuple[int, int]
Fact = tuple[Any, ...]

STATE_SCHEMA_VERSION = "canonical_grid_state/v1"

# Fixed action labels and presentation order for the main experiment.
ACTIONS: tuple[str, ...] = ("N", "S", "E", "W")
ACTION_DELTAS: dict[str, Coord] = {"N": (0, -1), "S": (0, 1), "E": (1, 0), "W": (-1, 0)}
ACTION_DIRECTIONS: dict[str, str] = {"N": "north", "S": "south", "E": "east", "W": "west"}

POSITION_ORDER: tuple[str, str] = ("x", "y")
ORIGIN: Coord = (0, 0)
ORIGIN_CORNER = "north_west"
X_INCREASES_TOWARD = "east"
Y_INCREASES_TOWARD = "south"


class InvalidStateError(ValueError):
    """Raised when a grid state violates structural invariants."""


def coord_sort_key(c: Coord) -> tuple[int, int]:
    """Row-major order (y, then x). Used everywhere walls are listed."""
    return (c[1], c[0])


def _as_coord(value: Any, what: str) -> Coord:
    if not isinstance(value, (tuple, list)) or len(value) != 2:
        raise InvalidStateError(f"{what} must be an (x, y) pair, got {value!r}")
    x, y = value
    for v in (x, y):
        if not isinstance(v, int) or isinstance(v, bool):
            raise InvalidStateError(f"{what} coordinates must be ints, got {value!r}")
    return (x, y)


@dataclass(frozen=True)
class CanonicalGridState:
    """A frozen, fully observable grid decision state.

    ``walls`` is normalised to a sorted, de-duplicated tuple, so two states
    with the same wall set compare (and hash) equal regardless of input order.
    """

    width: int
    height: int
    agent: Coord
    goal: Coord
    walls: tuple[Coord, ...] = ()

    def __post_init__(self) -> None:
        for name in ("width", "height"):
            v = getattr(self, name)
            if not isinstance(v, int) or isinstance(v, bool) or v < 1:
                raise InvalidStateError(f"{name} must be a positive int, got {v!r}")
        agent = _as_coord(self.agent, "agent")
        goal = _as_coord(self.goal, "goal")
        walls = tuple(sorted({_as_coord(w, "wall") for w in self.walls}, key=coord_sort_key))
        object.__setattr__(self, "agent", agent)
        object.__setattr__(self, "goal", goal)
        object.__setattr__(self, "walls", walls)
        for what, c in [("agent", agent), ("goal", goal)] + [("wall", w) for w in walls]:
            if not self.in_bounds(c):
                raise InvalidStateError(f"{what} {c} is outside a {self.width}x{self.height} grid")
        wall_set = set(walls)
        if agent in wall_set:
            raise InvalidStateError(f"agent {agent} is on a wall")
        if goal in wall_set:
            raise InvalidStateError(f"goal {goal} is on a wall")

    def in_bounds(self, c: Coord) -> bool:
        return 0 <= c[0] < self.width and 0 <= c[1] < self.height

    def wall_set(self) -> frozenset[Coord]:
        return frozenset(self.walls)

    # ------------------------------------------------------------------
    # Canonical serialization / hashing
    # ------------------------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        """Stable dict form. Includes the fixed conventions so that changing a
        convention changes every state hash."""
        return {
            "schema": STATE_SCHEMA_VERSION,
            "width": self.width,
            "height": self.height,
            "agent": list(self.agent),
            "goal": list(self.goal),
            "walls": [list(w) for w in self.walls],
            "position_order": list(POSITION_ORDER),
            "origin": list(ORIGIN),
            "origin_corner": ORIGIN_CORNER,
            "x_increases_toward": X_INCREASES_TOWARD,
            "y_increases_toward": Y_INCREASES_TOWARD,
            "action_deltas": {a: list(ACTION_DELTAS[a]) for a in ACTIONS},
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "CanonicalGridState":
        if d.get("schema") != STATE_SCHEMA_VERSION:
            raise InvalidStateError(f"unsupported state schema {d.get('schema')!r}")
        state = cls(
            width=d["width"],
            height=d["height"],
            agent=tuple(d["agent"]),
            goal=tuple(d["goal"]),
            walls=tuple(tuple(w) for w in d["walls"]),
        )
        if state.to_dict() != dict(d):
            raise InvalidStateError("state dict does not match canonical form/conventions")
        return state

    def canonical_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))

    def state_hash(self) -> str:
        return hashlib.sha256(self.canonical_json().encode("utf-8")).hexdigest()

    def state_id(self) -> str:
        """Stable content-derived identifier."""
        return "gs_" + self.state_hash()[:12]

    # ------------------------------------------------------------------
    # Canonical fact set (what every serializer must encode, exactly)
    # ------------------------------------------------------------------
    def canonical_facts(self) -> frozenset[Fact]:
        facts: list[Fact] = [
            ("grid_width", self.width),
            ("grid_height", self.height),
            ("position_order", *POSITION_ORDER),
            ("origin", ORIGIN[0], ORIGIN[1], ORIGIN_CORNER),
            ("x_increases_toward", X_INCREASES_TOWARD),
            ("y_increases_toward", Y_INCREASES_TOWARD),
        ]
        facts += [("action_delta", a, *ACTION_DELTAS[a]) for a in ACTIONS]
        facts.append(("agent", *self.agent))
        facts.append(("goal", *self.goal))
        facts += [("wall", *w) for w in self.walls]
        return frozenset(facts)


def facts_to_state(facts: Iterable[Fact]) -> CanonicalGridState:
    """Rebuild a state from a decoded fact set.

    Raises ``InvalidStateError`` if the facts are incomplete, duplicated, or
    use conventions other than the fixed canonical ones.
    """
    facts = frozenset(facts)
    by_kind: dict[str, list[Fact]] = {}
    for f in facts:
        by_kind.setdefault(f[0], []).append(f)

    def single(kind: str) -> Fact:
        items = by_kind.get(kind, [])
        if len(items) != 1:
            raise InvalidStateError(f"expected exactly one {kind!r} fact, found {len(items)}")
        return items[0]

    width = single("grid_width")[1]
    height = single("grid_height")[1]
    agent = single("agent")[1:]
    goal = single("goal")[1:]
    walls = tuple(f[1:] for f in by_kind.get("wall", []))
    state = CanonicalGridState(width=width, height=height, agent=agent, goal=goal, walls=walls)
    if state.canonical_facts() != facts:
        diff = sorted(map(repr, facts.symmetric_difference(state.canonical_facts())))
        raise InvalidStateError(f"facts are not a canonical state; differing facts: {diff}")
    return state
