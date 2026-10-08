"""Alternative coordinate interfaces (CALIBRATION ONLY; not primary serializers).

Each renders the SAME canonical state through a declared, bijective
coordinate transform. Each decoder parses its own convention strictly,
checks the declared frame, and maps every coordinate back to the canonical
frame (origin north-west, x east, y south). It then emits the canonical fact
set, so ``verify_rendering`` certifies the geometry is unchanged.

* ``natural_language_rowcol@v1``: positions as "row r, column c"; row 0 is
  the top (north) row and column 0 the left (west) column. Canonical
  (x, y) = (column, row).
* ``natural_language_yup@v1``: positions (x, y) with origin at the
  south-west corner and y increasing toward the north. Canonical
  y = (height - 1) - y'.
"""

from __future__ import annotations

import re

from state_interface.renderers.base import DecodeError, Renderer, full_match, unique_factset
from state_interface.renderers.natural_language import NaturalLanguageRenderer, _join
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


def _canonical_convention_facts() -> list[Fact]:
    facts: list[Fact] = [
        ("position_order", *POSITION_ORDER),
        ("origin", ORIGIN[0], ORIGIN[1], ORIGIN_CORNER),
        ("x_increases_toward", X_INCREASES_TOWARD),
        ("y_increases_toward", Y_INCREASES_TOWARD),
    ]
    return facts + [("action_delta", a, *ACTION_DELTAS[a]) for a in ACTIONS]


# ---------------------------------------------------------------- row/column --
_RC = r"row (\d+), column (\d+)"


def _rc(c: tuple[int, int]) -> str:
    return f"row {c[1]}, column {c[0]}"


class RowColumnRenderer(Renderer):
    serializer_id = "natural_language_rowcol"
    version = "v1"

    _ACTION_SENTENCES = {
        "N": "Action N moves one cell north (the row number decreases by 1).",
        "S": "Action S moves one cell south (the row number increases by 1).",
        "E": "Action E moves one cell east (the column number increases by 1).",
        "W": "Action W moves one cell west (the column number decreases by 1).",
    }
    # canonical delta implied by each sentence, checked against ACTION_DELTAS at import
    _SENTENCE_DELTA = {"N": (0, -1), "S": (0, 1), "E": (1, 0), "W": (-1, 0)}

    def render(self, state: CanonicalGridState) -> str:
        lines = [
            f"The grid has {state.height} rows and {state.width} columns.",
            "Positions are written as (row, column).",
            "Row 0 is the top (northernmost) row and column 0 is the left (westernmost) column.",
            "Row numbers increase toward the south (down) and column numbers increase toward the east (right).",
        ]
        lines += [self._ACTION_SENTENCES[a] for a in ACTIONS]
        lines.append(f"The agent is at ({_rc(state.agent)}).")
        lines.append(f"The goal is at ({_rc(state.goal)}).")
        walls = [f"({_rc(w)})" for w in sorted(state.walls, key=lambda w: (w[1], w[0]))]
        if not walls:
            lines.append("There are no walls.")
        elif len(walls) == 1:
            lines.append(f"There is a wall at {walls[0]}.")
        else:
            lines.append(f"There are walls at {_join(walls)}.")
        return "\n".join(lines)

    def decode(self, text: str) -> frozenset[Fact]:
        facts: list[Fact] = []
        seen_fixed: set[str] = set()
        fixed = {
            "Positions are written as (row, column).",
            "Row 0 is the top (northernmost) row and column 0 is the left (westernmost) column.",
            "Row numbers increase toward the south (down) and column numbers increase toward the east (right).",
            *self._ACTION_SENTENCES.values(),
        }
        dims = None
        wall_lines = 0
        for line in text.split("\n"):
            if line in fixed:
                if line in seen_fixed:
                    raise DecodeError(f"duplicate line {line!r}")
                seen_fixed.add(line)
            elif m := full_match(r"The grid has (\d+) rows and (\d+) columns\.", line):
                if dims:
                    raise DecodeError("duplicate grid size")
                dims = (int(m[2]), int(m[1]))  # (width, height)
            elif m := full_match(rf"The agent is at \({_RC}\)\.", line):
                facts.append(("agent", int(m[2]), int(m[1])))
            elif m := full_match(rf"The goal is at \({_RC}\)\.", line):
                facts.append(("goal", int(m[2]), int(m[1])))
            elif line == "There are no walls.":
                wall_lines += 1
            elif m := full_match(rf"There is a wall at \({_RC}\)\.", line):
                wall_lines += 1
                facts.append(("wall", int(m[2]), int(m[1])))
            elif m := full_match(r"There are walls at (.+)\.", line):
                wall_lines += 1
                cells = re.findall(rf"\({_RC}\)", m[1])
                if len(cells) < 2 or m[1] != _join([f"(row {r}, column {c})" for r, c in cells]):
                    raise DecodeError(f"malformed wall list: {m[1]!r}")
                facts += [("wall", int(c), int(r)) for r, c in cells]
            else:
                raise DecodeError(f"unrecognised line: {line!r}")
        if seen_fixed != fixed:
            raise DecodeError(f"missing convention/action sentences: {sorted(fixed - seen_fixed)}")
        if dims is None or wall_lines != 1:
            raise DecodeError("missing grid size or wall sentence")
        facts += [("grid_width", dims[0]), ("grid_height", dims[1])]
        return unique_factset(facts + _canonical_convention_facts())


assert all(RowColumnRenderer._SENTENCE_DELTA[a] == ACTION_DELTAS[a] for a in ACTIONS)
assert all(ACTION_DIRECTIONS[a] in RowColumnRenderer._ACTION_SENTENCES[a] for a in ACTIONS)


# ---------------------------------------------------------------------- y-up --
_YUP_DECLARED = {("origin", 0, 0, "south_west"), ("x_increases_toward", "east"),
                 ("y_increases_toward", "north"), ("position_order", "x", "y")}
_YUP_DELTAS = {("action_delta", "N", 0, 1), ("action_delta", "S", 0, -1),
               ("action_delta", "E", 1, 0), ("action_delta", "W", -1, 0)}


def yup_frame_to_canonical(facts: frozenset[Fact]) -> frozenset[Fact]:
    """Shared y-up -> canonical mapping used by every y-up decoder.

    Requires the exact y-up frame declaration and action deltas, maps
    agent/goal/wall y to height - 1 - y, and returns canonical facts (with the
    canonical convention facts). Any other fact kind is an error.
    """
    declared = {f for f in facts if f[0] in ("origin", "x_increases_toward", "y_increases_toward", "position_order")}
    if declared != _YUP_DECLARED:
        raise DecodeError(f"y-up frame declaration mismatch: {sorted(declared)}")
    deltas = {f for f in facts if f[0] == "action_delta"}
    if deltas != _YUP_DELTAS:
        raise DecodeError(f"y-up action deltas mismatch: {sorted(deltas)}")
    heights = [f[1] for f in facts if f[0] == "grid_height"]
    if len(heights) != 1:
        raise DecodeError("expected exactly one grid height")
    out: list[Fact] = []
    for f in facts:
        if f[0] in ("grid_width", "grid_height"):
            out.append(f)
        elif f[0] in ("agent", "goal", "wall"):
            out.append((f[0], f[1], heights[0] - 1 - f[2]))
        elif f in declared or f in deltas:
            continue
        else:
            raise DecodeError(f"unexpected fact in y-up decoding: {f!r}")
    return unique_factset(out + _canonical_convention_facts())


class YUpRenderer(Renderer):
    """Natural-language sentences in a y-up frame (origin south-west)."""

    serializer_id = "natural_language_yup"
    version = "v1"
    _nl = NaturalLanguageRenderer()

    @staticmethod
    def _to_frame(c: tuple[int, int], height: int) -> tuple[int, int]:
        return (c[0], height - 1 - c[1])

    def render(self, state: CanonicalGridState) -> str:
        h = state.height
        flipped = CanonicalGridState(
            width=state.width, height=h,
            agent=self._to_frame(state.agent, h), goal=self._to_frame(state.goal, h),
            walls=tuple(self._to_frame(w, h) for w in state.walls),
        )
        # Reuse the natural-language sentence shapes; only the frame statements
        # and the entity coordinates change.
        text = self._nl.render(flipped)
        replacements = {
            "Position (0, 0) is the north-west corner.": "Position (0, 0) is the south-west corner.",
            "x increases toward the east and y increases toward the south.":
                "x increases toward the east and y increases toward the north.",
            "Action N moves one cell north (y decreases by 1).": "Action N moves one cell north (y increases by 1).",
            "Action S moves one cell south (y increases by 1).": "Action S moves one cell south (y decreases by 1).",
        }
        for old, new in replacements.items():
            assert old in text
            text = text.replace(old, new)
        return text

    def decode(self, text: str) -> frozenset[Fact]:
        # generic NL decoder (checks direction words vs deltas), then the shared y-up mapping
        return yup_frame_to_canonical(self._nl.decode(text))


# ------------------------------------------------- y-up + legal actions --
_LEGAL_SENTENCE = "Legal actions from the agent's current position: {}."
_NO_LEGAL_SENTENCE = "There are no legal actions from the agent's current position."


def _legal_sentence(state: CanonicalGridState) -> str:
    from state_interface.gridworld import valid_actions  # noqa: PLC0415

    legal = valid_actions(state)
    return _LEGAL_SENTENCE.format(", ".join(legal)) if legal else _NO_LEGAL_SENTENCE


def _decode_legal_sentence(line: str) -> list[Fact]:
    if line == _NO_LEGAL_SENTENCE:
        return []
    m = full_match(r"Legal actions from the agent's current position: ([A-Z](?:, [A-Z])*)\.", line)
    if not m:
        raise DecodeError(f"bad legal-action sentence: {line!r}")
    items = m[1].split(", ")
    if len(set(items)) != len(items) or any(a not in ACTIONS for a in items):
        raise DecodeError(f"invalid legal-action list: {line!r}")
    if items != [a for a in ACTIONS if a in items]:
        raise DecodeError(f"legal actions not in fixed order N, S, E, W: {line!r}")
    return [("legal_action", a) for a in items]


class YUpLegalRenderer(YUpRenderer):
    """CALIBRATION candidate for the frozen POC natural-language interface:
    y-up natural language + the derived legal-action set as one extra sentence
    at the end of the state description. Certified against canonical facts +
    legal-action facts."""

    serializer_id = "natural_language_yup_legal"
    version = "v1"

    def expected_facts(self, state: CanonicalGridState) -> frozenset[Fact]:
        from state_interface.renderers.base import legal_observation_facts  # noqa: PLC0415

        return legal_observation_facts(state)

    def render(self, state: CanonicalGridState) -> str:
        return super().render(state) + "\n" + _legal_sentence(state)

    def decode(self, text: str) -> frozenset[Fact]:
        lines = text.split("\n")
        legal_lines = [l for l in lines if l.startswith("Legal actions from") or l == _NO_LEGAL_SENTENCE]
        if len(legal_lines) != 1 or lines[-1] != legal_lines[0]:
            raise DecodeError("expected exactly one legal-action sentence as the last line")
        return unique_factset(list(super().decode("\n".join(lines[:-1]))) + _decode_legal_sentence(lines[-1]))
