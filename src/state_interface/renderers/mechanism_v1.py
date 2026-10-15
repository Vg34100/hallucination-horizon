"""Mechanism experiment v1 serializers (docs/mechanism_v1/EXPERIMENT_SPEC.md). NOT primary serializers.

A 2 x 2 family per format (natural language, predicates). It crosses
* vertical sign convention: y-up (origin south-west, y increases north; the frozen POC v2 frame) vs
  y-down (origin north-west, y increases south; the canonical frame); and
* coordinate axis labelling: bare tuples "(3, 2)" vs axis-labelled "(x=3, y=2)".

Every variant exposes exactly the facts of the frozen v2 interface: grid size, frame declaration,
N/S/E/W deltas in that frame, agent, goal, every wall, and the exact legal-action set. All
coordinates are transformed consistently; the physical problem and the correct actions are identical.
The (y-up, bare) cell is byte-identical to the frozen ``*@v2`` serializer (tested).

Decoders are strict: the labelled variants must label EVERY coordinate pair (no bare pair may remain),
and re-applying the forward transform to the inverse must reproduce the text exactly. The result is
then decoded by the base decoder and mapped to canonical facts plus legal-action facts.
"""

from __future__ import annotations

import re

from state_interface.renderers.base import DecodeError, Renderer, legal_observation_facts, unique_factset
from state_interface.renderers.coordinate_frames import _decode_legal_sentence, _legal_sentence
from state_interface.renderers.frozen_v2 import NaturalLanguageV2, PredicatesV2, _check_legal_items, legal_list
from state_interface.renderers.natural_language import NaturalLanguageRenderer
from state_interface.renderers.predicates import PredicateRenderer
from state_interface.state import CanonicalGridState, Fact

VERSION = "mech1"

# ------------------------------------------------------------------ y-down + legal (canonical frame) --


class _NaturalLanguageYDownLegal(Renderer):
    """v1 natural language (canonical y-down frame) + the same legal-action sentence as v2."""

    serializer_id = "_nl_ydown_legal_base"
    version = VERSION
    _nl = NaturalLanguageRenderer()

    def expected_facts(self, state: CanonicalGridState) -> frozenset[Fact]:
        return legal_observation_facts(state)

    def render(self, state: CanonicalGridState) -> str:
        return self._nl.render(state) + "\n" + _legal_sentence(state)

    def decode(self, text: str) -> frozenset[Fact]:
        lines = text.split("\n")
        if not lines[-1].startswith(("Legal actions from", "There are no legal actions")):
            raise DecodeError("expected the legal-action sentence as the last line")
        if any(l.startswith("Legal actions from") for l in lines[:-1]):
            raise DecodeError("duplicate legal-action sentence")
        return unique_factset(list(self._nl.decode("\n".join(lines[:-1]))) + _decode_legal_sentence(lines[-1]))


class _PredicatesYDownLegal(Renderer):
    """v1 predicates (canonical y-down frame) + the same legal-action tail as predicates@v2."""

    serializer_id = "_pred_ydown_legal_base"
    version = VERSION
    _p = PredicateRenderer()

    def expected_facts(self, state: CanonicalGridState) -> frozenset[Fact]:
        return legal_observation_facts(state)

    def render(self, state: CanonicalGridState) -> str:
        legal = legal_list(state)
        tail = [f"legal_action({a})." for a in legal] if legal else ["no_legal_actions."]
        return self._p.render(state) + "\n" + "\n".join(tail)

    def decode(self, text: str) -> frozenset[Fact]:
        lines = text.split("\n")
        legal_items, rest, none_lines = [], [], 0
        for l in lines:
            if m := re.fullmatch(r"legal_action\(([A-Z])\)\.", l):
                legal_items.append(m[1])
            elif l == "no_legal_actions.":
                none_lines += 1
            elif l.startswith(("legal_action", "no_legal")):
                raise DecodeError(f"malformed legal-action line: {l!r}")
            else:
                rest.append(l)
        if (none_lines and legal_items) or none_lines > 1 or (not legal_items and not none_lines):
            raise DecodeError("legal actions must be listed (or no_legal_actions. given exactly once)")
        return unique_factset(list(self._p.decode("\n".join(rest))) + _check_legal_items(legal_items, "predicates"))


# ------------------------------------------------------------------ axis labelling --
_BARE_PAIR = re.compile(r"\((-?\d+), (-?\d+)([,)])")
_LABELLED_PAIR = re.compile(r"\(x=(-?\d+), y=(-?\d+)([,)])")


def label_axes(text: str) -> str:
    """'(3, 2)' -> '(x=3, y=2)'; also the leading pair inside 'origin(0, 0, south_west)'."""
    return _BARE_PAIR.sub(r"(x=\1, y=\2\3", text)


def unlabel_axes(text: str) -> str:
    if _BARE_PAIR.search(text):
        raise DecodeError("axis-labelled rendering contains an unlabelled coordinate pair")
    out = _LABELLED_PAIR.sub(r"(\1, \2\3", text)
    if label_axes(out) != text:
        raise DecodeError("axis labelling is not an exact bijection of the text")
    return out


class MechanismVariant(Renderer):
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


_BASES = {
    ("natural_language", "yup"): NaturalLanguageV2(),
    ("natural_language", "ydown"): _NaturalLanguageYDownLegal(),
    ("predicates", "yup"): PredicatesV2(),
    ("predicates", "ydown"): _PredicatesYDownLegal(),
}

MECHANISM_V1: tuple[MechanismVariant, ...] = tuple(
    MechanismVariant(f"{fmt}_{conv}_{'labelled' if lab else 'bare'}", _BASES[(fmt, conv)], lab, fmt, conv)
    for fmt in ("natural_language", "predicates") for conv in ("yup", "ydown") for lab in (False, True)
)
