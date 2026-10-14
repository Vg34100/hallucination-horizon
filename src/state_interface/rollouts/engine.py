"""Closed-loop episode rules (pure, deterministic, no model code).

``episode_rules/v1`` (fixed before any rollout output; identical for every
serializer):

* The episode starts at a bank start state. At every step the agent receives
  a fresh single-turn observation of the *current* canonical state (no
  history), rendered by the episode's serializer.
* A legal parsed action moves the agent one cell (deterministic transition).
* An illegal parsed action (wall or grid boundary) leaves the agent in place
  and consumes one step.
* An unparseable output leaves the agent in place and consumes one step. It
  is recorded as a parse failure; it is never replaced by a move.
* Reaching the goal ends the episode immediately (success).
* Otherwise the episode ends after ``step_cap(d0) = multiplier * d0 + offset``
  steps (failure, ``step_cap``), where ``d0`` is the start state's
  shortest-path distance. There is no other early termination: loops and
  stalls are measured, not truncated.
* Provider/transport errors are not model outcomes and consume no step: the
  episode is suspended and resumed later with the same sample.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from state_interface.gridworld import distances_to_goal, successor, with_agent
from state_interface.state import ACTIONS, CanonicalGridState, Coord

RULES_VERSION = "episode_rules/v1"
MOVED, ILLEGAL, PARSE_FAILURE = "moved", "illegal", "parse_failure"
GOAL, STEP_CAP = "goal", "step_cap"


def step_cap(shortest_distance: int, multiplier: int, offset: int) -> int:
    return multiplier * shortest_distance + offset


@dataclass(frozen=True)
class Draw:
    """One model decision at the current state: ``parsed_action`` is None for a
    parse failure. ``ref`` identifies the raw sample (for the trajectory log)."""

    parsed_action: str | None
    ref: dict[str, Any] = field(default_factory=dict)


class SuspendEpisode(Exception):
    """Raised by a draw function when no sample can be obtained right now
    (e.g. a transport error). No step is consumed."""


def apply_action(state: CanonicalGridState, action: str | None) -> tuple[CanonicalGridState, str]:
    """Deterministic transition. Returns ``(next state, kind)``."""
    if action is None:
        return state, PARSE_FAILURE
    if action not in ACTIONS:
        raise ValueError(f"parsed action {action!r} is not an action label")
    nxt = successor(state, action)
    if nxt is None:
        return state, ILLEGAL
    return with_agent(state, nxt), MOVED


@dataclass
class EpisodeResult:
    steps: list[dict[str, Any]]
    success: bool
    termination: str
    cap: int
    start_distance: int

    @property
    def n_steps(self) -> int:
        return len(self.steps)


def run_episode(
    start: CanonicalGridState,
    cap: int,
    draw: Callable[[CanonicalGridState, int], Draw],
    on_step: Callable[[dict[str, Any]], None] | None = None,
) -> EpisodeResult:
    """Runs one episode. ``draw(state, step_index)`` returns the decision.

    May raise ``SuspendEpisode`` (propagated; already-emitted steps are kept by
    the caller's log and replayed deterministically on resume).
    """
    dist = distances_to_goal(start)  # walls are static, so one BFS serves the whole episode
    d0 = dist[start.agent]
    if d0 == 0:
        raise ValueError("start state is already at the goal")
    state = start
    visited: set[Coord] = {start.agent}
    steps: list[dict[str, Any]] = []
    termination = STEP_CAP
    for t in range(cap):
        before = state.agent
        d_before = dist[before]
        optimal = tuple(a for a in ACTIONS if (n := successor(state, a)) is not None and dist[n] == d_before - 1)
        valid = tuple(a for a in ACTIONS if successor(state, a) is not None)
        dr = draw(state, t)
        state, kind = apply_action(state, dr.parsed_action)
        after = state.agent
        reached = after == start.goal
        step = {
            "step_index": t,
            "state_id": with_agent(start, before).state_id(),
            "agent_before": list(before),
            "distance_before": d_before,
            "valid_actions": list(valid),
            "optimal_actions": list(optimal),
            "parsed_action": dr.parsed_action,
            "kind": kind,
            "optimal": (dr.parsed_action in optimal) if dr.parsed_action is not None else None,
            "agent_after": list(after),
            "distance_after": dist[after],
            "revisit": kind == MOVED and after in visited,
            "terminal": reached or t == cap - 1,
            "sample_ref": dr.ref,
        }
        visited.add(after)
        steps.append(step)
        if on_step is not None:
            on_step(step)
        if reached:
            termination = GOAL
            break
    return EpisodeResult(steps, termination == GOAL, termination, cap, d0)


def summarize_episode(res: EpisodeResult) -> dict[str, Any]:
    """Per-episode outcome fields (all failure-sensitive metrics derive from these)."""
    st = res.steps
    n = len(st)
    kinds = [s["kind"] for s in st]
    longest_stall = cur = 0
    for k in kinds:
        cur = cur + 1 if k != MOVED else 0
        longest_stall = max(longest_stall, cur)
    final_d = st[-1]["distance_after"] if st else res.start_distance
    return {
        "success": res.success,
        "termination": res.termination,
        "n_steps": n,
        "step_cap": res.cap,
        "start_distance": res.start_distance,
        "final_distance": final_d,
        "steps_to_goal": n if res.success else None,
        "extra_steps": (n - res.start_distance) if res.success else None,
        # Success weighted by (normalised inverse) path length (Anderson et al., 2018); 0 for failures.
        "spl": (res.start_distance / max(res.start_distance, n)) if res.success else 0.0,
        "n_moves": kinds.count(MOVED),
        "n_illegal": kinds.count(ILLEGAL),
        "n_parse_failures": kinds.count(PARSE_FAILURE),
        "n_optimal_steps": sum(bool(s["optimal"]) for s in st),
        "n_revisits": sum(s["revisit"] for s in st),
        "longest_stall": longest_stall,
        "action_sequence": [s["parsed_action"] if s["parsed_action"] is not None else "<parse_failure>" for s in st],
        "position_sequence": [st[0]["agent_before"]] + [s["agent_after"] for s in st] if st else [],
    }
