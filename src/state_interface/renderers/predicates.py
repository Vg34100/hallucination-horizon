"""Predicate / fact serializer (Prolog-like ground facts, one per line).

The prompt wrapper states that every wall is listed, so the absence of
``wall(...)`` facts means the same thing as an empty wall list elsewhere.
"""

from __future__ import annotations

from state_interface.renderers.base import (
    INT_RE,
    DecodeError,
    Renderer,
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


class PredicateRenderer(Renderer):
    serializer_id = "predicates"
    version = "v1"

    def render(self, state: CanonicalGridState) -> str:
        lines = [
            f"grid_width({state.width}).",
            f"grid_height({state.height}).",
            f"position_format({POSITION_ORDER[0]}, {POSITION_ORDER[1]}).",
            f"origin({ORIGIN[0]}, {ORIGIN[1]}, {ORIGIN_CORNER}).",
            f"x_increases_toward({X_INCREASES_TOWARD}).",
            f"y_increases_toward({Y_INCREASES_TOWARD}).",
        ]
        for a in ACTIONS:
            dx, dy = ACTION_DELTAS[a]
            lines.append(f"action_dx({a}, {dx}).")
            lines.append(f"action_dy({a}, {dy}).")
        lines.append(f"agent_at({state.agent[0]}, {state.agent[1]}).")
        lines.append(f"goal_at({state.goal[0]}, {state.goal[1]}).")
        lines += [f"wall({x}, {y})." for x, y in state.walls]
        return "\n".join(lines)

    def decode(self, text: str) -> frozenset[Fact]:
        facts: list[Fact] = []
        dxs: dict[str, int] = {}
        dys: dict[str, int] = {}
        for line in text.split("\n"):
            if m := full_match(rf"grid_width\({INT_RE}\)\.", line):
                facts.append(("grid_width", int(m[1])))
            elif m := full_match(rf"grid_height\({INT_RE}\)\.", line):
                facts.append(("grid_height", int(m[1])))
            elif m := full_match(r"position_format\(([a-z]), ([a-z])\)\.", line):
                facts.append(("position_order", m[1], m[2]))
            elif m := full_match(rf"origin\({INT_RE}, {INT_RE}, ([a-z_]+)\)\.", line):
                facts.append(("origin", int(m[1]), int(m[2]), m[3]))
            elif m := full_match(r"x_increases_toward\(([a-z]+)\)\.", line):
                facts.append(("x_increases_toward", m[1]))
            elif m := full_match(r"y_increases_toward\(([a-z]+)\)\.", line):
                facts.append(("y_increases_toward", m[1]))
            elif m := full_match(rf"action_(dx|dy)\(([A-Z]), {INT_RE}\)\.", line):
                table = dxs if m[1] == "dx" else dys
                if m[2] in table:
                    raise DecodeError(f"duplicate {line!r}")
                table[m[2]] = int(m[3])
            elif m := full_match(rf"agent_at\({INT_RE}, {INT_RE}\)\.", line):
                facts.append(("agent", int(m[1]), int(m[2])))
            elif m := full_match(rf"goal_at\({INT_RE}, {INT_RE}\)\.", line):
                facts.append(("goal", int(m[1]), int(m[2])))
            elif m := full_match(rf"wall\({INT_RE}, {INT_RE}\)\.", line):
                facts.append(("wall", int(m[1]), int(m[2])))
            else:
                raise DecodeError(f"unrecognised line: {line!r}")
        if set(dxs) != set(dys):
            raise DecodeError(f"action_dx/action_dy labels differ: {sorted(dxs)} vs {sorted(dys)}")
        facts += [("action_delta", a, dxs[a], dys[a]) for a in dxs]
        return unique_factset(facts)
