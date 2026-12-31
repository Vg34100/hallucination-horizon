"""Single-swap study serializers for the POC v2 interface (docs/swap_v1/SPEC.md). NOT primary serializers.

Each serializer is ``json@v2`` with exactly ONE inner object's key order reversed. Every other key order, every
value, list, list order and the line structure are byte-identical to ``json@v2``. Key order carries no meaning in
JSON, so each is a semantically null surface change.

``json_innerorder@v2`` (order study v1) reverses all four at once and cost about 14 points of optimal-action rate.
These arms split it:

* ``json_swapgrid@v2``:   ``grid``   ``{"width", "height"}``  -> ``{"height", "width"}``
* ``json_swaporigin@v2``: ``origin`` ``{"position", "corner"}`` -> ``{"corner", "position"}``
* ``json_swapaxes@v2``:   ``axes``   ``{"x_increases_toward", "y_increases_toward"}`` -> y first
* ``json_swapdelta@v2``:  every action delta ``{"dx", "dy"}`` -> ``{"dy", "dx"}``

Decoders are strict: the arm's exact key order is required at every level, then the text is re-expressed in
``json@v2`` key order and decoded by the strict ``json@v2`` decoder.
"""

from __future__ import annotations

import json
from typing import Any

from state_interface.renderers.base import DecodeError, Renderer, legal_observation_facts
from state_interface.renderers.frozen_v2 import JsonV2
from state_interface.renderers.placebo_v2 import V2_DELTA, V2_INNER, V2_TOP, _dump, _keys, _pairs
from state_interface.state import ACTIONS, CanonicalGridState, Fact

SWAPS = ("grid", "origin", "axes", "delta")


class JsonSwapV2(Renderer):
    """json@v2 with one inner object (``grid``, ``origin``, ``axes``) or every action delta (``delta``) reversed."""

    version = "v2"
    _base = JsonV2()

    def __init__(self, swap: str) -> None:
        if swap not in SWAPS:
            raise ValueError(f"unknown swap {swap}")
        self.swap = swap
        self.serializer_id = f"json_swap{swap}"
        self.inner = {k: (list(reversed(v)) if k == swap else list(v)) for k, v in V2_INNER.items()}
        self.delta = list(reversed(V2_DELTA)) if swap == "delta" else list(V2_DELTA)

    def expected_facts(self, state: CanonicalGridState) -> frozenset[Fact]:
        return legal_observation_facts(state)

    def render(self, state: CanonicalGridState) -> str:
        src: dict[str, Any] = json.loads(self._base.render(state))
        lines = []
        for k in V2_TOP:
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
        top = _keys(_pairs(text), V2_TOP, "top level")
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


SWAP_V1 = tuple(JsonSwapV2(s) for s in SWAPS)
