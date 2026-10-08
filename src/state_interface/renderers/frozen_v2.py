"""Frozen POC v2 PRIMARY serializers: y-up coordinates + explicit legal-action set.

All four expose exactly the same observation facts:

* grid width/height;
* the y-up convention (origin south-west, x east, y north, positions (x, y));
* N/S/E/W action semantics in that frame (N: dy=+1, S: dy=-1, E: dx=+1, W: dx=-1);
* agent, goal, and the complete wall set, mechanically transformed as
  y' = height - 1 - y from the canonical (north-west origin) state;
* the exact legal-action set at the agent's position, in fixed order N, S, E, W.

Nothing else: no optimal actions, distances, successor distances or hints.

Each decoder parses its own format strictly (any unrecognised line or key is
an error), verifies the declared y-up frame and action semantics, maps
coordinates back to the canonical frame, and returns canonical facts plus
``("legal_action", a)`` facts. Equivalence certification compares that set
with ``legal_observation_facts(state)``.

``natural_language@v2`` is byte-identical to the calibration-tested
``natural_language_yup_legal@v1`` (enforced by a test).
"""

from __future__ import annotations

import json
from typing import Any

from state_interface.renderers.base import DecodeError, Renderer, legal_observation_facts, unique_factset
from state_interface.renderers.coordinate_frames import YUpLegalRenderer, yup_frame_to_canonical
from state_interface.renderers.json_state import JsonRenderer, _no_duplicate_keys
from state_interface.renderers.key_value import KeyValueRenderer
from state_interface.renderers.predicates import PredicateRenderer
from state_interface.state import ACTIONS, CanonicalGridState, Fact


def to_yup(state: CanonicalGridState) -> CanonicalGridState:
    """Same geometry expressed in y-up coordinates (a container for rendering only)."""
    h = state.height
    f = lambda c: (c[0], h - 1 - c[1])  # noqa: E731
    return CanonicalGridState(width=state.width, height=h, agent=f(state.agent), goal=f(state.goal),
                              walls=tuple(f(w) for w in state.walls))


def legal_list(state: CanonicalGridState) -> list[str]:
    from state_interface.gridworld import valid_actions  # noqa: PLC0415

    return list(valid_actions(state))


def _replace_exactly_once(text: str, pairs: list[tuple[str, str]]) -> str:
    for old, new in pairs:
        if text.count(old) != 1:
            raise AssertionError(f"expected exactly one {old!r} in v1 rendering")
        text = text.replace(old, new)
    return text


def _check_legal_items(items: list[str], where: str) -> list[Fact]:
    if len(set(items)) != len(items) or any(a not in ACTIONS for a in items):
        raise DecodeError(f"{where}: invalid legal-action list {items!r}")
    if items != [a for a in ACTIONS if a in items]:
        raise DecodeError(f"{where}: legal actions not in fixed order N, S, E, W: {items!r}")
    return [("legal_action", a) for a in items]


class _V2(Renderer):
    version = "v2"

    def expected_facts(self, state: CanonicalGridState) -> frozenset[Fact]:
        return legal_observation_facts(state)


class NaturalLanguageV2(YUpLegalRenderer):
    serializer_id = "natural_language"
    version = "v2"


class JsonV2(_V2):
    serializer_id = "json"
    _v1 = JsonRenderer()

    def render(self, state: CanonicalGridState) -> str:
        text = _replace_exactly_once(self._v1.render(to_yup(state)), [
            ('"corner": "north_west"', '"corner": "south_west"'),
            ('"y_increases_toward": "south"', '"y_increases_toward": "north"'),
            ('"N": {"dx": 0, "dy": -1}', '"N": {"dx": 0, "dy": 1}'),
            ('"S": {"dx": 0, "dy": 1}', '"S": {"dx": 0, "dy": -1}'),
        ])
        assert text.endswith("\n}")
        return text[:-2] + f',\n  "legal_actions": {json.dumps(legal_list(state))}\n}}'

    def decode(self, text: str) -> frozenset[Fact]:
        try:
            obj: dict[str, Any] = json.loads(text, object_pairs_hook=_no_duplicate_keys)
        except json.JSONDecodeError as e:
            raise DecodeError(f"invalid JSON: {e}") from e
        if not isinstance(obj, dict) or "legal_actions" not in obj:
            raise DecodeError("missing legal_actions")
        legal = obj.pop("legal_actions")
        if not isinstance(legal, list) or not all(isinstance(a, str) for a in legal):
            raise DecodeError(f"legal_actions must be a list of labels, got {legal!r}")
        frame_facts = self._v1.decode(json.dumps(obj))  # strict v1 structure checks (exact key sets etc.)
        return unique_factset(list(yup_frame_to_canonical(frame_facts)) + _check_legal_items(legal, "json"))


class KeyValueV2(_V2):
    serializer_id = "key_value"
    _v1 = KeyValueRenderer()

    def render(self, state: CanonicalGridState) -> str:
        text = _replace_exactly_once(self._v1.render(to_yup(state)), [
            ("origin: (0, 0) north_west", "origin: (0, 0) south_west"),
            ("y_increases_toward: south", "y_increases_toward: north"),
            ("action_N: dx=0, dy=-1", "action_N: dx=0, dy=1"),
            ("action_S: dx=0, dy=1", "action_S: dx=0, dy=-1"),
        ])
        legal = legal_list(state)
        return text + "\nlegal_actions: " + (", ".join(legal) if legal else "none")

    def decode(self, text: str) -> frozenset[Fact]:
        lines = text.split("\n")
        legal_lines = [l for l in lines if l.startswith("legal_actions:")]
        if len(legal_lines) != 1 or lines[-1] != legal_lines[0]:
            raise DecodeError("expected exactly one legal_actions line, as the last line")
        value = lines[-1][len("legal_actions: "):] if lines[-1].startswith("legal_actions: ") else None
        if value is None:
            raise DecodeError(f"malformed legal_actions line: {lines[-1]!r}")
        items = [] if value == "none" else value.split(", ")
        frame_facts = self._v1.decode("\n".join(lines[:-1]))
        return unique_factset(list(yup_frame_to_canonical(frame_facts)) + _check_legal_items(items, "key_value"))


class PredicatesV2(_V2):
    serializer_id = "predicates"
    _v1 = PredicateRenderer()

    def render(self, state: CanonicalGridState) -> str:
        text = _replace_exactly_once(self._v1.render(to_yup(state)), [
            ("origin(0, 0, north_west).", "origin(0, 0, south_west)."),
            ("y_increases_toward(south).", "y_increases_toward(north)."),
            ("action_dy(N, -1).", "action_dy(N, 1)."),
            ("action_dy(S, 1).", "action_dy(S, -1)."),
        ])
        legal = legal_list(state)
        tail = [f"legal_action({a})." for a in legal] if legal else ["no_legal_actions."]
        return text + "\n" + "\n".join(tail)

    def decode(self, text: str) -> frozenset[Fact]:
        import re  # noqa: PLC0415

        lines = text.split("\n")
        legal_items, rest, none_lines = [], [], 0
        for l in lines:
            if m := re.fullmatch(r"legal_action\(([A-Z])\)\.", l):
                legal_items.append(m[1])
            elif l == "no_legal_actions.":
                none_lines += 1
            elif l.startswith("legal_action") or l.startswith("no_legal"):
                raise DecodeError(f"malformed legal-action line: {l!r}")
            else:
                rest.append(l)
        if (none_lines and legal_items) or none_lines > 1 or (not legal_items and not none_lines):
            raise DecodeError("legal actions must be listed (or no_legal_actions. given exactly once)")
        frame_facts = self._v1.decode("\n".join(rest))
        return unique_factset(list(yup_frame_to_canonical(frame_facts)) + _check_legal_items(legal_items, "predicates"))


FROZEN_V2 = (NaturalLanguageV2(), JsonV2(), KeyValueV2(), PredicatesV2())
