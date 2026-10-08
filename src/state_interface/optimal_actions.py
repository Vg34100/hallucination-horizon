"""Exact action ground truth for a frozen state.

An action is *optimal* iff it is valid and its successor is exactly one
shortest-path step closer to the goal (distance ``d - 1``). All tied optimal
actions are preserved.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from state_interface.gridworld import distances_to_goal, successor
from state_interface.state import ACTIONS, CanonicalGridState


class UnreachableStateError(ValueError):
    """The goal cannot be reached from the agent position."""


class TerminalStateError(ValueError):
    """The agent is already on the goal; there is no decision to make."""


@dataclass(frozen=True)
class ActionGroundTruth:
    valid_actions: tuple[str, ...]
    optimal_actions: tuple[str, ...]
    shortest_distance: int
    # Distance-to-goal after each action; None when the action is invalid.
    successor_distances: dict[str, int | None]

    def is_valid(self, action: str) -> bool:
        return action in self.valid_actions

    def is_optimal(self, action: str) -> bool:
        return action in self.optimal_actions

    def to_dict(self) -> dict[str, Any]:
        return {
            "valid_actions": list(self.valid_actions),
            "optimal_actions": list(self.optimal_actions),
            "shortest_distance": self.shortest_distance,
            "successor_distances": {a: self.successor_distances[a] for a in ACTIONS},
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ActionGroundTruth":
        return cls(
            valid_actions=tuple(d["valid_actions"]),
            optimal_actions=tuple(d["optimal_actions"]),
            shortest_distance=d["shortest_distance"],
            successor_distances={a: d["successor_distances"][a] for a in ACTIONS},
        )


def compute_ground_truth(state: CanonicalGridState) -> ActionGroundTruth:
    if state.agent == state.goal:
        raise TerminalStateError(f"agent is already at the goal {state.goal}")
    dist = distances_to_goal(state)
    if state.agent not in dist:
        raise UnreachableStateError(f"goal {state.goal} unreachable from {state.agent}")
    d = dist[state.agent]
    succ_dist: dict[str, int | None] = {}
    valid: list[str] = []
    optimal: list[str] = []
    for a in ACTIONS:
        nxt = successor(state, a)
        if nxt is None:
            succ_dist[a] = None
            continue
        valid.append(a)
        # A valid neighbour of a goal-reachable cell is itself goal-reachable.
        succ_dist[a] = dist[nxt]
        if dist[nxt] == d - 1:
            optimal.append(a)
    assert optimal, "a reachable non-terminal state always has an optimal action"
    return ActionGroundTruth(tuple(valid), tuple(optimal), d, succ_dist)
