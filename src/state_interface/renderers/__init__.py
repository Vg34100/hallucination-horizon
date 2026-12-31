"""Serializer registry."""

from __future__ import annotations

from state_interface.renderers.ascii_grid import AsciiGridRenderer
from state_interface.renderers.base import DecodeError, Renderer
from state_interface.renderers.coordinate_frames import RowColumnRenderer, YUpLegalRenderer, YUpRenderer
from state_interface.renderers.frozen_v2 import FROZEN_V2
from state_interface.renderers.json_state import JsonRenderer
from state_interface.renderers.key_value import KeyValueRenderer
from state_interface.renderers.natural_language import NaturalLanguageRenderer
from state_interface.renderers.mechanism_v1 import MECHANISM_V1
from state_interface.renderers.mechanism_v2 import MECHANISM_V2
from state_interface.renderers.placebo_v2 import PLACEBO_V2
from state_interface.renderers.order_v1 import ORDER_V1
from state_interface.renderers.swap_v1 import SWAP_V1
from state_interface.renderers.predicates import PredicateRenderer

PRIMARY_SERIALIZERS: tuple[str, ...] = ("natural_language", "json", "key_value", "predicates")
# Frozen POC v2 interface (y-up + explicit legal-action set). Referenced as "id@version".
PRIMARY_SERIALIZERS_V2: tuple[str, ...] = ("natural_language@v2", "json@v2", "key_value@v2", "predicates@v2")
# Certified-equivalent but used only in calibration diagnostics, never in the primary POC.
CALIBRATION_SERIALIZERS: tuple[str, ...] = ("ascii_grid", "natural_language_rowcol", "natural_language_yup",
                                             "natural_language_yup_legal")
# Mechanism experiment v1 (convention x axis labelling; docs/mechanism_v1/). Never primary serializers.
MECHANISM_SERIALIZERS_V1: tuple[str, ...] = tuple(r.qualified_id for r in MECHANISM_V1)
# Mechanism v2: mech1 with the wall list in one physical order under both conventions (docs/mechanism_v2/).
MECHANISM_SERIALIZERS_V2: tuple[str, ...] = tuple(r.qualified_id for r in MECHANISM_V2)
# Gridworld placebo (semantically null JSON key reordering of json@v2; docs/placebo_v1/). Never a primary serializer.
PLACEBO_SERIALIZERS_V2: tuple[str, ...] = tuple(r.qualified_id for r in PLACEBO_V2)
ORDER_SERIALIZERS_V1: tuple[str, ...] = tuple(r.qualified_id for r in ORDER_V1)
SWAP_SERIALIZERS_V1: tuple[str, ...] = tuple(r.qualified_id for r in SWAP_V1)

_REGISTRY: dict[str, Renderer] = {
    r.serializer_id: r
    for r in (NaturalLanguageRenderer(), JsonRenderer(), KeyValueRenderer(), PredicateRenderer(), AsciiGridRenderer(),
              RowColumnRenderer(), YUpRenderer(), YUpLegalRenderer())
}


# Versioned registry: "id@version" -> renderer. A bare id means the v1 renderer
# registered in _REGISTRY, so all pre-v2 configs and run identities are unchanged.
_VERSIONED: dict[str, Renderer] = {r.qualified_id: r for r in list(_REGISTRY.values()) + list(FROZEN_V2) + list(MECHANISM_V1) + list(MECHANISM_V2) + list(PLACEBO_V2) + list(ORDER_V1) + list(SWAP_V1)}


def get_renderer(serializer_ref: str) -> Renderer:
    """``"natural_language"`` (v1) or ``"natural_language@v2"``."""
    table = _VERSIONED if "@" in serializer_ref else _REGISTRY
    try:
        return table[serializer_ref]
    except KeyError:
        raise KeyError(f"unknown serializer {serializer_ref!r}; known: {sorted(_VERSIONED)}") from None


def all_renderers() -> list[Renderer]:
    return [_REGISTRY[s] for s in PRIMARY_SERIALIZERS]


__all__ = ["DecodeError", "Renderer", "PRIMARY_SERIALIZERS", "PRIMARY_SERIALIZERS_V2", "CALIBRATION_SERIALIZERS", "MECHANISM_SERIALIZERS_V1", "PLACEBO_SERIALIZERS_V2", "ORDER_SERIALIZERS_V1", "SWAP_SERIALIZERS_V1", "get_renderer", "all_renderers"]
