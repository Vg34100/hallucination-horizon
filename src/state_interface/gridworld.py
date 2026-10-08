"""Grid dynamics for frozen decision states.

Mirrors the legacy ``core.env_grid.GridEnv`` movement rule (one cell per
action; walls and grid boundaries block movement) but works on immutable
``CanonicalGridState`` values, so a state can never be advanced by accident
while it is being evaluated.
"""

from __future__ import annotations

from collections import deque
from dataclasses import replace
from typing import Any

from state_interface.state import ACTION_DELTAS, ACTIONS, CanonicalGridState, Coord


def successor(state: CanonicalGridState, action: str) -> Coord | None:
    """Agent position after ``action``, or ``None`` if the move is invalid."""
    if action not in ACTION_DELTAS:
        return None
    dx, dy = ACTION_DELTAS[action]
    nxt = (state.agent[0] + dx, state.agent[1] + dy)
    if not state.in_bounds(nxt) or nxt in state.wall_set():
        return None
    return nxt


def valid_actions(state: CanonicalGridState) -> tuple[str, ...]:
    """Valid actions in the fixed ``ACTIONS`` order."""
    return tuple(a for a in ACTIONS if successor(state, a) is not None)


def distances_to_goal(state: CanonicalGridState) -> dict[Coord, int]:
    """BFS distance from every open cell that can reach the goal."""
    walls = state.wall_set()
    dist: dict[Coord, int] = {state.goal: 0}
    queue: deque[Coord] = deque([state.goal])
    while queue:
        cur = queue.popleft()
        for dx, dy in ACTION_DELTAS.values():
            nxt = (cur[0] + dx, cur[1] + dy)
            if nxt in dist or not state.in_bounds(nxt) or nxt in walls:
                continue
            dist[nxt] = dist[cur] + 1
            queue.append(nxt)
    return dist


def with_agent(state: CanonicalGridState, pos: Coord) -> CanonicalGridState:
    """Clone ``state`` with the agent moved to ``pos`` (validated)."""
    return replace(state, agent=pos)


def from_legacy_env(env: Any) -> CanonicalGridState:
    """Adapter for the legacy ``core.env_grid.GridEnv`` (duck-typed).

    Captures the *current* position as the agent. The legacy class keeps a
    mutable wall set (dynamic walls); the returned state is a frozen copy.
    """
    return CanonicalGridState(
        width=env.width,
        height=env.height,
        agent=tuple(env.pos),
        goal=tuple(env.goal),
        walls=tuple(tuple(w) for w in env.walls),
    )


def ascii_debug(state: CanonicalGridState) -> str:
    """Human-readable picture for debugging. NOT one of the primary serializers."""
    walls = state.wall_set()
    rows = []
    for y in range(state.height):
        row = []
        for x in range(state.width):
            c = (x, y)
            row.append("A" if c == state.agent else "G" if c == state.goal else "#" if c in walls else ".")
        rows.append("".join(row))
    return "\n".join(rows)
