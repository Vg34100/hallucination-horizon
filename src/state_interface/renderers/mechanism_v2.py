"""Mechanism experiment v2 serializers (docs/mechanism_v2/EXPERIMENT_SPEC.md). NOT primary serializers.

Identical to ``*@mech1`` except for ONE documented design fix (audit finding M1): in ``mech1`` each convention
listed the walls sorted in its OWN frame (row-major by (y, x)). The y-up list therefore ran south → north and the
y-down list north → south: the convention contrast also changed the order in which the physical walls were
presented.

In ``mech2`` every cell lists the walls in ONE physical order: the frozen y-up order, i.e. south row first, then
west → east within a row.
* The y-up cells are unchanged and byte-identical to ``*@mech1`` and to the frozen ``*@v2`` serializers.
* The y-down cells list the same physical walls in the same sequence, written in y-down coordinates. Their y
  values therefore appear in descending order.
* The convention contrast now changes only the frame declaration, the N/S delta signs and the y values. Wall
  presentation order is held fixed.

Decoders are strict:
* the base decoder must succeed;
* the wall sequence must equal the physical order implied by the decoded wall set;
* for labelled variants, the axis-labelling bijection of ``mech1`` must hold.
"""

from __future__ import annotations

import re

from state_interface.renderers.base import DecodeError, Renderer, legal_observation_facts
from state_interface.renderers.mechanism_v1 import _BASES, _LABELLED_PAIR, label_axes, unlabel_axes
from state_interface.renderers.natural_language import _join, fmt_coord
from state_interface.state import CanonicalGridState, Fact

VERSION = "mech2"


def _physical_order(walls, height: int) -> list[tuple[int, int]]:
    """Canonical (y-down) wall coordinates in the frozen y-up presentation order: by (y_up, x) = (H-1-y, x)."""
    return sorted(walls, key=lambda w: (height - 1 - w[1], w[0]))


class _PhysicalOrderYDown(Renderer):
    """Wraps a y-down base renderer and rewrites only its wall list into the physical (y-up) order."""

    version = VERSION

    def __init__(self, base: Renderer, fmt: str) -> None:
        self._base = base
        self.fmt = fmt
        self.serializer_id = f"_{fmt}_ydown_physical_base"

    def expected_facts(self, state: CanonicalGridState) -> frozenset[Fact]:
        return legal_observation_facts(state)

    def render(self, state: CanonicalGridState) -> str:
        text = self._base.render(state)
        walls = _physical_order(state.walls, state.height)  # y-down = canonical coordinates
        if len(walls) < 2:
            return text  # zero or one wall: order is trivially identical
        if self.fmt == "natural_language":
            new = f"There are walls at {_join([fmt_coord(w) for w in walls])}."
            lines = [new if l.startswith("There are walls at ") else l for l in text.split("\n")]
            return "\n".join(lines)
        lines = text.split("\n")
        idx = [i for i, l in enumerate(lines) if l.startswith("wall(")]
        assert idx == list(range(idx[0], idx[0] + len(idx))), "wall lines must be contiguous"
        lines[idx[0]: idx[-1] + 1] = [f"wall({x}, {y})." for x, y in walls]
        return "\n".join(lines)

    def decode(self, text: str) -> frozenset[Fact]:
        facts = self._base.decode(text)
        height = next(f[1] for f in facts if f[0] == "grid_height")
        if self.fmt == "natural_language":
            line = next((l for l in text.split("\n") if l.startswith("There are walls at ")), "")
            listed = [(int(a), int(b)) for a, b in re.findall(r"\((-?\d+), (-?\d+)\)", line)]
        else:
            listed = [(int(a), int(b)) for a, b in re.findall(r"^wall\((-?\d+), (-?\d+)\)\.$", text, re.M)]
        if listed != _physical_order(listed, height):
            raise DecodeError("mech2 y-down wall list is not in the physical (y-up) order")
        return facts


class MechanismV2Variant(Renderer):
    version = VERSION

    def __init__(self, serializer_id: str, base: Renderer, labelled: bool, fmt: str, convention: str) -> None:
        self.serializer_id = serializer_id
        self._base = base
        self.labelled = labelled
        self.fmt = fmt
        self.convention = convention

    def expected_facts(self, state: CanonicalGridState) -> frozenset[Fact]:
        return legal_observation_facts(state)

    def render(self, state: CanonicalGridState) -> str:
        text = self._base.render(state)
        return label_axes(text) if self.labelled else text

    def decode(self, text: str) -> frozenset[Fact]:
        if self.labelled:
            text = unlabel_axes(text)
        elif _LABELLED_PAIR.search(text):
            raise DecodeError("bare-tuple rendering contains an axis-labelled pair")
        return self._base.decode(text)


_BASES_V2 = {
    ("natural_language", "yup"): _BASES[("natural_language", "yup")],
    ("natural_language", "ydown"): _PhysicalOrderYDown(_BASES[("natural_language", "ydown")], "natural_language"),
    ("predicates", "yup"): _BASES[("predicates", "yup")],
    ("predicates", "ydown"): _PhysicalOrderYDown(_BASES[("predicates", "ydown")], "predicates"),
}

MECHANISM_V2: tuple[MechanismV2Variant, ...] = tuple(
    MechanismV2Variant(f"{fmt}_{conv}_{'labelled' if lab else 'bare'}", _BASES_V2[(fmt, conv)], lab, fmt, conv)
    for fmt in ("natural_language", "predicates") for conv in ("yup", "ydown") for lab in (False, True)
)
