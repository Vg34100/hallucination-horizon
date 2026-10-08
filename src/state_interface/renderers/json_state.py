"""JSON serializer: one top-level key per line, compact values."""

from __future__ import annotations

import json
from typing import Any

from state_interface.renderers.base import DecodeError, Renderer, unique_factset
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

_TOP_KEYS = ["grid", "position_format", "origin", "axes", "actions", "agent", "goal", "walls"]


def _no_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise DecodeError(f"duplicate JSON key {k!r}")
        out[k] = v
    return out


def _expect_keys(obj: Any, keys: list[str], where: str) -> dict[str, Any]:
    if not isinstance(obj, dict) or sorted(obj) != sorted(keys):
        raise DecodeError(f"{where}: expected keys {keys}, got {obj!r}")
    return obj


def _int(v: Any, where: str) -> int:
    if not isinstance(v, int) or isinstance(v, bool):
        raise DecodeError(f"{where}: expected int, got {v!r}")
    return v


def _pair(v: Any, where: str) -> tuple[int, int]:
    if not isinstance(v, list) or len(v) != 2:
        raise DecodeError(f"{where}: expected [x, y], got {v!r}")
    return (_int(v[0], where), _int(v[1], where))


def _str(v: Any, where: str) -> str:
    if not isinstance(v, str):
        raise DecodeError(f"{where}: expected string, got {v!r}")
    return v


class JsonRenderer(Renderer):
    serializer_id = "json"
    version = "v1"

    def render(self, state: CanonicalGridState) -> str:
        obj = {
            "grid": {"width": state.width, "height": state.height},
            "position_format": list(POSITION_ORDER),
            "origin": {"position": list(ORIGIN), "corner": ORIGIN_CORNER},
            "axes": {"x_increases_toward": X_INCREASES_TOWARD, "y_increases_toward": Y_INCREASES_TOWARD},
            "actions": {a: {"dx": ACTION_DELTAS[a][0], "dy": ACTION_DELTAS[a][1]} for a in ACTIONS},
            "agent": list(state.agent),
            "goal": list(state.goal),
            "walls": [list(w) for w in state.walls],
        }
        body = ",\n".join(
            f"  {json.dumps(k)}: {json.dumps(obj[k], separators=(', ', ': '))}" for k in _TOP_KEYS
        )
        return "{\n" + body + "\n}"

    def decode(self, text: str) -> frozenset[Fact]:
        try:
            obj = json.loads(text, object_pairs_hook=_no_duplicate_keys)
        except json.JSONDecodeError as e:
            raise DecodeError(f"invalid JSON: {e}") from e
        obj = _expect_keys(obj, _TOP_KEYS, "top level")
        grid = _expect_keys(obj["grid"], ["width", "height"], "grid")
        origin = _expect_keys(obj["origin"], ["position", "corner"], "origin")
        axes = _expect_keys(obj["axes"], ["x_increases_toward", "y_increases_toward"], "axes")
        pos_fmt = obj["position_format"]
        if not isinstance(pos_fmt, list) or len(pos_fmt) != 2:
            raise DecodeError(f"position_format: expected two names, got {pos_fmt!r}")
        ox, oy = _pair(origin["position"], "origin.position")
        facts: list[Fact] = [
            ("grid_width", _int(grid["width"], "grid.width")),
            ("grid_height", _int(grid["height"], "grid.height")),
            ("position_order", _str(pos_fmt[0], "position_format"), _str(pos_fmt[1], "position_format")),
            ("origin", ox, oy, _str(origin["corner"], "origin.corner")),
            ("x_increases_toward", _str(axes["x_increases_toward"], "axes")),
            ("y_increases_toward", _str(axes["y_increases_toward"], "axes")),
            ("agent", *_pair(obj["agent"], "agent")),
            ("goal", *_pair(obj["goal"], "goal")),
        ]
        actions = obj["actions"]
        if not isinstance(actions, dict):
            raise DecodeError(f"actions: expected object, got {actions!r}")
        for label, delta in actions.items():
            delta = _expect_keys(delta, ["dx", "dy"], f"actions.{label}")
            facts.append(("action_delta", label, _int(delta["dx"], "dx"), _int(delta["dy"], "dy")))
        if not isinstance(obj["walls"], list):
            raise DecodeError("walls: expected list")
        facts += [("wall", *_pair(w, "walls[]")) for w in obj["walls"]]
        return unique_factset(facts)
