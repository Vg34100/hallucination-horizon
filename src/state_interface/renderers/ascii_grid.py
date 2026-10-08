"""ASCII-grid serializer (CALIBRATION ONLY; not one of the four primary serializers).

The convention sentences are the same as natural_language@v1, followed by a
complete labelled map. The map gives agent, goal and every wall by position,
so the rendering encodes exactly the canonical fact set (certified by
``decode``).
"""

from __future__ import annotations

from state_interface.renderers.base import DecodeError, Renderer, full_match, unique_factset
from state_interface.renderers.natural_language import NaturalLanguageRenderer
from state_interface.state import CanonicalGridState, Fact

_LEGEND = "Map legend: A = agent, G = goal, # = wall, . = open cell."
_CELL = {"A", "G", "#", "."}


class AsciiGridRenderer(Renderer):
    serializer_id = "ascii_grid"
    version = "v1"
    _nl = NaturalLanguageRenderer()

    def render(self, state: CanonicalGridState) -> str:
        header = self._nl.render(state).split("\n")[:8]  # grid, positions, origin, axes, 4 actions
        walls = state.wall_set()
        lines = header + [
            _LEGEND,
            f"Map rows run from y = 0 (north, top) to y = {state.height - 1} (south, bottom); "
            f"columns run from x = 0 (west, left) to x = {state.width - 1} (east, right).",
            "x:   " + " ".join(str(x) for x in range(state.width)),
        ]
        for y in range(state.height):
            cells = []
            for x in range(state.width):
                c = (x, y)
                cells.append("A" if c == state.agent else "G" if c == state.goal else "#" if c in walls else ".")
            lines.append(f"y={y}: " + " ".join(cells))
        return "\n".join(lines)

    def decode(self, text: str) -> frozenset[Fact]:
        lines = text.split("\n")
        try:
            legend_at = lines.index(_LEGEND)
        except ValueError:
            raise DecodeError("missing map legend") from None
        facts = self._nl.decode_lines(lines[:legend_at], with_entities=False)
        dims = {f[0]: f[1] for f in facts if f[0] in ("grid_width", "grid_height")}
        if set(dims) != {"grid_width", "grid_height"}:
            raise DecodeError("missing grid size sentence")
        w, h = dims["grid_width"], dims["grid_height"]
        rest = lines[legend_at + 1 :]
        if len(rest) != 2 + h:
            raise DecodeError(f"expected orientation line, column header and {h} map rows; got {len(rest)} lines")
        m = full_match(r"Map rows run from y = 0 \(north, top\) to y = (\d+) \(south, bottom\); "
                       r"columns run from x = 0 \(west, left\) to x = (\d+) \(east, right\)\.", rest[0])
        if not m or (int(m[1]), int(m[2])) != (h - 1, w - 1):
            raise DecodeError(f"orientation line inconsistent with grid size: {rest[0]!r}")
        if rest[1] != "x:   " + " ".join(str(x) for x in range(w)):
            raise DecodeError(f"bad column header: {rest[1]!r}")
        agents, goals = [], []
        for y, row in enumerate(rest[2:]):
            prefix = f"y={y}: "
            if not row.startswith(prefix):
                raise DecodeError(f"bad row label: {row!r}")
            cells = row[len(prefix):].split(" ")
            if len(cells) != w or any(c not in _CELL for c in cells):
                raise DecodeError(f"bad row {y}: {row!r}")
            for x, c in enumerate(cells):
                if c == "#":
                    facts.append(("wall", x, y))
                elif c == "A":
                    agents.append(("agent", x, y))
                elif c == "G":
                    goals.append(("goal", x, y))
        if len(agents) != 1 or len(goals) != 1:
            raise DecodeError(f"map must contain exactly one A and one G (found {len(agents)}, {len(goals)})")
        return unique_factset(facts + agents + goals)
