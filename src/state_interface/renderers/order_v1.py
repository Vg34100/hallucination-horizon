"""Key-order study serializers for the POC v2 interface (docs/order_v1/SPEC.md). NOT primary serializers.

Every serializer here is ``json@v2`` with only JSON object key order changed. Every value, coordinate, list and
list order is byte-identical to ``json@v2``, there is one top-level key per line, ``legal_actions`` is always the
last top-level key, and the ``actions`` map always keeps its N, S, E, W order. Key order carries no meaning in
JSON, so each is a semantically null surface change, like the placebo ``json_keyorder@v2`` (placebo v1).

The placebo v1 order changed two things at once. The arms below separate them:

* ``json_toporder@v2``: only the top-level order is changed, to the placebo order (state content ``walls``,
  ``goal``, ``agent`` first; frame information last). Inner objects keep the json@v2 order.
* ``json_innerorder@v2``: only the inner orders are changed, to the placebo order (``grid``, ``origin``, ``axes``
  and every action delta reversed). The top level keeps the json@v2 order.
* ``json_perm1@v2``, ``json_perm2@v2``: two top-level orders drawn once with ``random.Random(20261229)`` from the
  permutations of the 8 non-``legal_actions`` keys, excluding json@v2 and the placebo order, then fixed here as
  literals. Inner objects keep the json@v2 order. They are not chosen to test any hypothesis.

Decoders are strict: the arm's exact key order is required at every level, then the text is re-expressed in
``json@v2`` key order and decoded by the strict ``json@v2`` decoder.
"""

from __future__ import annotations

import json
from typing import Any

from state_interface.renderers.base import DecodeError, Renderer, legal_observation_facts
from state_interface.renderers.frozen_v2 import JsonV2
from state_interface.renderers.placebo_v2 import (
    DELTA as PLACEBO_DELTA,
    INNER as PLACEBO_INNER,
    TOP as PLACEBO_TOP,
    V2_DELTA,
    V2_INNER,
    V2_TOP,
    _dump,
    _keys,
    _pairs,
)
from state_interface.state import ACTIONS, CanonicalGridState, Fact

PERM1_TOP = ["actions", "grid", "goal", "agent", "walls", "position_format", "origin", "axes", "legal_actions"]
PERM2_TOP = ["goal", "agent", "origin", "walls", "position_format", "axes", "actions", "grid", "legal_actions"]


class JsonOrderV2(Renderer):
    """json@v2 with a given top-level key order and either the json@v2 or the placebo inner orders."""

    version = "v2"
    _base = JsonV2()

    def __init__(self, serializer_id: str, top: list[str], placebo_inner: bool) -> None:
        if sorted(top) != sorted(V2_TOP) or top[-1] != "legal_actions":
            raise ValueError(f"bad top order {top}")
        self.serializer_id = serializer_id
        self.top = list(top)
        self.inner = PLACEBO_INNER if placebo_inner else V2_INNER
        self.delta = PLACEBO_DELTA if placebo_inner else V2_DELTA

    def expected_facts(self, state: CanonicalGridState) -> frozenset[Fact]:
        return legal_observation_facts(state)

    def render(self, state: CanonicalGridState) -> str:
        src: dict[str, Any] = json.loads(self._base.render(state))
        lines = []
        for k in self.top:
            v = src[k]
            if k in self.inner:
                text = "{" + ", ".join(f"{json.dumps(i)}: {_dump(v[i])}" for i in self.inner[k]) + "}"
            elif k == "actions":
                text = "{" + ", ".join(
                    f"{json.dumps(a)}: {{" + ", ".join(f"{json.dumps(d)}: {_dump(v[a][d])}" for d in self.delta) + "}"
                    for a in v) + "}"
            else:
                text = _dump(v)
            lines.append(f"  {json.dumps(k)}: {text}")
        return "{\n" + ",\n".join(lines) + "\n}"

    def decode(self, text: str) -> frozenset[Fact]:
        top = _keys(_pairs(text), self.top, "top level")
        canon: dict[str, Any] = {}
        for k in V2_TOP:
            v = top[k]
            if k in self.inner:
                d = _keys(v, self.inner[k], k)
                canon[k] = {i: d[i] for i in V2_INNER[k]}
            elif k == "actions":
                labels = [a for a, _ in v] if isinstance(v, list) else None
                if labels != list(ACTIONS):
                    raise DecodeError(f"actions: expected labels in order {list(ACTIONS)}, got {labels}")
                canon[k] = {}
                for a, delta in v:
                    d = _keys(delta, self.delta, f"actions.{a}")
                    canon[k][a] = {i: d[i] for i in V2_DELTA}
            else:
                canon[k] = v
        rebuilt = "{\n" + ",\n".join(f"  {json.dumps(k)}: {_dump(canon[k])}" for k in V2_TOP) + "\n}"
        return self._base.decode(rebuilt)


ORDER_V1 = (
    JsonOrderV2("json_toporder", PLACEBO_TOP, placebo_inner=False),
    JsonOrderV2("json_innerorder", V2_TOP, placebo_inner=True),
    JsonOrderV2("json_perm1", PERM1_TOP, placebo_inner=False),
    JsonOrderV2("json_perm2", PERM2_TOP, placebo_inner=False),
)
