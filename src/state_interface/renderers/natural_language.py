"""Canonical natural-language serializer (one sentence per line)."""

from __future__ import annotations

import re

from state_interface.renderers.base import (
    COORD_RE,
    DecodeError,
    Renderer,
    direction_word_for_delta,
    fmt_coord,
    full_match,
    unique_factset,
)
from state_interface.state import (
    ACTION_DELTAS,
    ACTION_DIRECTIONS,
    ACTIONS,
    ORIGIN,
    ORIGIN_CORNER,
    POSITION_ORDER,
    X_INCREASES_TOWARD,
    Y_INCREASES_TOWARD,
    CanonicalGridState,
    Fact,
)


def _join(items: list[str]) -> str:
    if len(items) == 1:
        return items[0]
    if len(items) == 2:
        return f"{items[0]} and {items[1]}"
    return ", ".join(items[:-1]) + f", and {items[-1]}"


def _delta_phrase(dx: int, dy: int) -> str:
    axis, step = ("x", dx) if dx != 0 else ("y", dy)
    return f"{axis} {'increases' if step > 0 else 'decreases'} by {abs(step)}"


class NaturalLanguageRenderer(Renderer):
    serializer_id = "natural_language"
    version = "v1"

    def render(self, state: CanonicalGridState) -> str:
        lines = [
            f"The grid is {state.width} cells wide and {state.height} cells tall.",
            f"Positions are written as ({POSITION_ORDER[0]}, {POSITION_ORDER[1]}).",
            f"Position {fmt_coord(ORIGIN)} is the {ORIGIN_CORNER.replace('_', '-')} corner.",
            f"x increases toward the {X_INCREASES_TOWARD} and y increases toward the {Y_INCREASES_TOWARD}.",
        ]
        for a in ACTIONS:
            dx, dy = ACTION_DELTAS[a]
            lines.append(f"Action {a} moves one cell {ACTION_DIRECTIONS[a]} ({_delta_phrase(dx, dy)}).")
        lines.append(f"The agent is at {fmt_coord(state.agent)}.")
        lines.append(f"The goal is at {fmt_coord(state.goal)}.")
        walls = [fmt_coord(w) for w in state.walls]
        if not walls:
            lines.append("There are no walls.")
        elif len(walls) == 1:
            lines.append(f"There is a wall at {walls[0]}.")
        else:
            lines.append(f"There are walls at {_join(walls)}.")
        return "\n".join(lines)

    def decode(self, text: str) -> frozenset[Fact]:
        return unique_factset(self.decode_lines(text.split("\n"), with_entities=True))

    def decode_lines(self, lines: list[str], with_entities: bool) -> list[Fact]:
        """Decode convention sentences (and, if ``with_entities``, the agent,
        goal and wall sentences). Any other line is a DecodeError."""
        facts: list[Fact] = []
        actions: list[tuple[str, str, str, str, int]] = []
        axes: dict[str, str] = {}
        wall_lines = 0
        for line in lines:
            if m := full_match(r"The grid is (\d+) cells wide and (\d+) cells tall\.", line):
                facts += [("grid_width", int(m[1])), ("grid_height", int(m[2]))]
            elif m := full_match(r"Positions are written as \(([a-z]), ([a-z])\)\.", line):
                facts.append(("position_order", m[1], m[2]))
            elif m := full_match(rf"Position {COORD_RE} is the ([a-z]+)-([a-z]+) corner\.", line):
                facts.append(("origin", int(m[1]), int(m[2]), f"{m[3]}_{m[4]}"))
            elif m := full_match(r"x increases toward the ([a-z]+) and y increases toward the ([a-z]+)\.", line):
                axes = {"x": m[1], "y": m[2]}
                facts += [("x_increases_toward", m[1]), ("y_increases_toward", m[2])]
            elif m := full_match(
                r"Action ([A-Z]) moves one cell ([a-z]+) \(([xy]) (increases|decreases) by (\d+)\)\.", line
            ):
                actions.append((m[1], m[2], m[3], m[4], int(m[5])))
            elif not with_entities:
                raise DecodeError(f"unrecognised line: {line!r}")
            elif m := full_match(rf"The agent is at {COORD_RE}\.", line):
                facts.append(("agent", int(m[1]), int(m[2])))
            elif m := full_match(rf"The goal is at {COORD_RE}\.", line):
                facts.append(("goal", int(m[1]), int(m[2])))
            elif line == "There are no walls.":
                wall_lines += 1
            elif m := full_match(rf"There is a wall at {COORD_RE}\.", line):
                wall_lines += 1
                facts.append(("wall", int(m[1]), int(m[2])))
            elif m := full_match(r"There are walls at (.+)\.", line):
                wall_lines += 1
                facts += self._decode_wall_list(m[1])
            else:
                raise DecodeError(f"unrecognised line: {line!r}")
        if with_entities and wall_lines != 1:
            raise DecodeError(f"expected exactly one wall sentence, found {wall_lines}")
        if not axes:
            raise DecodeError("missing axis sentence")
        for label, word, axis, sign, amount in actions:
            step = amount if sign == "increases" else -amount
            dx, dy = (step, 0) if axis == "x" else (0, step)
            if direction_word_for_delta(dx, dy, axes["x"], axes["y"]) != word:
                raise DecodeError(f"action {label}: direction word {word!r} contradicts delta {(dx, dy)}")
            facts.append(("action_delta", label, dx, dy))
        return facts

    @staticmethod
    def _decode_wall_list(body: str) -> list[Fact]:
        coords = [(int(x), int(y)) for x, y in re.findall(COORD_RE, body)]
        if len(coords) < 2:
            raise DecodeError(f"plural wall sentence lists {len(coords)} walls")
        expected = _join([fmt_coord(c) for c in coords])
        if body != expected:
            raise DecodeError(f"malformed wall list: {body!r}")
        return [("wall", x, y) for x, y in coords]
