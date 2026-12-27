"""Gridworld PLACEBO serializer for the POC v2 interface (docs/placebo_v1/SPEC.md). NOT a primary serializer.

``json_keyorder@v2`` is ``json@v2`` with every JSON object's keys in the reverse of their ``json@v2`` order, with
two exceptions: ``legal_actions`` stays the last top-level key, and the ``actions`` map keeps its N, S, E, W order
(the action catalogue order, which ``json@v2`` and the legal-action list share).

JSON object key order carries no meaning, so this is a semantically null surface change:
* every value, coordinate, list and list order is byte-identical to ``json@v2``;
* the line structure is identical (one top-level key per line);
* only the order of keys inside objects changes.

It is the gridworld counterpart of the workflow negative control ``json_keyorder@wf3``. The decoder is strict: the
exact placebo key order is required at every level, then the text is re-expressed in ``json@v2`` key order and
decoded by the strict ``json@v2`` decoder, so the certified fact set is the same as for ``json@v2``.
"""

from __future__ import annotations

import json
from typing import Any

from state_interface.renderers.base import DecodeError, Renderer, legal_observation_facts
from state_interface.renderers.frozen_v2 import JsonV2
from state_interface.state import ACTIONS, CanonicalGridState, Fact

# json@v2 order: grid, position_format, origin, axes, actions, agent, goal, walls, legal_actions
TOP = ["walls", "goal", "agent", "actions", "axes", "origin", "position_format", "grid", "legal_actions"]
INNER = {
    "grid": ["height", "width"],
    "origin": ["corner", "position"],
    "axes": ["y_increases_toward", "x_increases_toward"],
}
DELTA = ["dy", "dx"]
V2_TOP = ["grid", "position_format", "origin", "axes", "actions", "agent", "goal", "walls", "legal_actions"]
V2_INNER = {k: list(reversed(v)) for k, v in INNER.items()}
V2_DELTA = list(reversed(DELTA))


def _pairs(text: str) -> Any:
    """json.loads keeping every object as an ordered list of (key, value) pairs."""
    try:
        return json.loads(text, object_pairs_hook=lambda pairs: pairs)
    except json.JSONDecodeError as e:
        raise DecodeError(f"invalid JSON: {e}") from e


def _keys(obj: Any, expected: list[str], where: str) -> dict[str, Any]:
    if not isinstance(obj, list) or not all(isinstance(p, tuple) and len(p) == 2 for p in obj):
        raise DecodeError(f"{where}: expected an object")
    keys = [k for k, _ in obj]
    if keys != expected:
        raise DecodeError(f"{where}: placebo key order expected {expected}, got {keys}")
    return dict(obj)


def _dump(v: Any) -> str:
    return json.dumps(v, separators=(", ", ": "))


class JsonKeyOrderV2(Renderer):
    serializer_id = "json_keyorder"
    version = "v2"
    _base = JsonV2()

    def expected_facts(self, state: CanonicalGridState) -> frozenset[Fact]:
        return legal_observation_facts(state)

    def render(self, state: CanonicalGridState) -> str:
        # Start from the exact json@v2 rendering so every value is byte-identical, then reorder keys only.
        src: dict[str, Any] = json.loads(self._base.render(state))
        lines = []
        for k in TOP:
            v = src[k]
            if k in INNER:
                text = "{" + ", ".join(f"{json.dumps(i)}: {_dump(v[i])}" for i in INNER[k]) + "}"
            elif k == "actions":
                text = "{" + ", ".join(
                    f"{json.dumps(a)}: {{" + ", ".join(f"{json.dumps(d)}: {_dump(v[a][d])}" for d in DELTA) + "}"
                    for a in v) + "}"
            else:
                text = _dump(v)
            lines.append(f"  {json.dumps(k)}: {text}")
        return "{\n" + ",\n".join(lines) + "\n}"

    def decode(self, text: str) -> frozenset[Fact]:
        top = _keys(_pairs(text), TOP, "top level")
        canon: dict[str, Any] = {}
        for k in V2_TOP:
            v = top[k]
            if k in INNER:
                d = _keys(v, INNER[k], k)
                canon[k] = {i: d[i] for i in V2_INNER[k]}
            elif k == "actions":
                labels = [a for a, _ in v] if isinstance(v, list) else None
                if labels != list(ACTIONS):
                    raise DecodeError(f"actions: expected labels in order {list(ACTIONS)}, got {labels}")
                canon[k] = {}
                for a, delta in v:
                    d = _keys(delta, DELTA, f"actions.{a}")
                    canon[k][a] = {i: d[i] for i in V2_DELTA}
            else:
                canon[k] = v
        rebuilt = "{\n" + ",\n".join(f"  {json.dumps(k)}: {_dump(canon[k])}" for k in V2_TOP) + "\n}"
        return self._base.decode(rebuilt)


PLACEBO_V2 = (JsonKeyOrderV2(),)
