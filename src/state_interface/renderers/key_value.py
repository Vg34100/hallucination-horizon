"""Key-value / list serializer."""

from __future__ import annotations

from state_interface.renderers.base import (
    COORD_RE,
    INT_RE,
    DecodeError,
    Renderer,
    fmt_coord,
    full_match,
    unique_factset,
)
from state_interface.state import (
    ACTION_DELTAS,
    ACTIONS,
    ORIGIN,
    ORIGIN_CORNER,
    POSITION_ORDER,
    X_INCREASES_TOWARD,
    Y_INCREASES_TOWARD,
    CanonicalGridState,
    Fact,
)


class KeyValueRenderer(Renderer):
    serializer_id = "key_value"
    version = "v1"

    def render(self, state: CanonicalGridState) -> str:
        lines = [
            f"grid_width: {state.width}",
            f"grid_height: {state.height}",
            f"position_format: ({POSITION_ORDER[0]}, {POSITION_ORDER[1]})",
            f"origin: {fmt_coord(ORIGIN)} {ORIGIN_CORNER}",
            f"x_increases_toward: {X_INCREASES_TOWARD}",
            f"y_increases_toward: {Y_INCREASES_TOWARD}",
        ]
        for a in ACTIONS:
            dx, dy = ACTION_DELTAS[a]
            lines.append(f"action_{a}: dx={dx}, dy={dy}")
        lines.append(f"agent: {fmt_coord(state.agent)}")
        lines.append(f"goal: {fmt_coord(state.goal)}")
        if state.walls:
            lines.append("walls:")
            lines += [f"- {fmt_coord(w)}" for w in state.walls]
        else:
            lines.append("walls: none")
        return "\n".join(lines)

    def decode(self, text: str) -> frozenset[Fact]:
        facts: list[Fact] = []
        in_wall_list = False
        wall_headers = 0
        for line in text.split("\n"):
            if m := full_match(rf"- {COORD_RE}", line):
                if not in_wall_list:
                    raise DecodeError(f"list item outside walls list: {line!r}")
                facts.append(("wall", int(m[1]), int(m[2])))
                continue
            in_wall_list = False
            if m := full_match(rf"grid_width: {INT_RE}", line):
                facts.append(("grid_width", int(m[1])))
            elif m := full_match(rf"grid_height: {INT_RE}", line):
                facts.append(("grid_height", int(m[1])))
            elif m := full_match(r"position_format: \(([a-z]), ([a-z])\)", line):
                facts.append(("position_order", m[1], m[2]))
            elif m := full_match(rf"origin: {COORD_RE} ([a-z_]+)", line):
                facts.append(("origin", int(m[1]), int(m[2]), m[3]))
            elif m := full_match(r"x_increases_toward: ([a-z]+)", line):
                facts.append(("x_increases_toward", m[1]))
            elif m := full_match(r"y_increases_toward: ([a-z]+)", line):
                facts.append(("y_increases_toward", m[1]))
            elif m := full_match(rf"action_([A-Z]): dx={INT_RE}, dy={INT_RE}", line):
                facts.append(("action_delta", m[1], int(m[2]), int(m[3])))
            elif m := full_match(rf"agent: {COORD_RE}", line):
                facts.append(("agent", int(m[1]), int(m[2])))
            elif m := full_match(rf"goal: {COORD_RE}", line):
                facts.append(("goal", int(m[1]), int(m[2])))
            elif line == "walls:":
                wall_headers += 1
                in_wall_list = True
            elif line == "walls: none":
                wall_headers += 1
            else:
                raise DecodeError(f"unrecognised line: {line!r}")
        if wall_headers != 1:
            raise DecodeError(f"expected exactly one walls entry, found {wall_headers}")
        return unique_factset(facts)
