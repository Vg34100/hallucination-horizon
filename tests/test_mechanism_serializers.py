"""Mechanism v1 serializers: certified equivalence, exact factor manipulation, strict decoding."""

import pytest

from state_interface.renderers import MECHANISM_SERIALIZERS_V1, get_renderer
from state_interface.renderers.base import DecodeError, legal_observation_facts
from state_interface.renderers.mechanism_v1 import MECHANISM_V1, label_axes
from state_interface.state_bank import load_state_bank
from state_interface.verification import verify_rendering

BANK = "data/state_banks/final_competence_v1.jsonl"  # consumed calibration states; any solvable states will do


@pytest.fixture(scope="module")
def states():
    recs, _ = load_state_bank(BANK)
    return [r.state for r in recs]


def test_eight_variants_registered():
    assert len(MECHANISM_SERIALIZERS_V1) == 8
    assert {(r.fmt, r.convention, r.labelled) for r in MECHANISM_V1} == {
        (f, c, l) for f in ("natural_language", "predicates") for c in ("yup", "ydown") for l in (False, True)}


def test_all_variants_certified_equivalent(states):
    for st in states:
        facts = {get_renderer(s).decode(get_renderer(s).render(st)) for s in MECHANISM_SERIALIZERS_V1}
        assert facts == {legal_observation_facts(st)}
        for s in MECHANISM_SERIALIZERS_V1:
            assert verify_rendering(st, get_renderer(s)).ok, s


def test_yup_bare_cells_are_byte_identical_to_frozen_v2(states):
    for st in states:
        assert get_renderer("natural_language_yup_bare@mech1").render(st) == get_renderer("natural_language@v2").render(st)
        assert get_renderer("predicates_yup_bare@mech1").render(st) == get_renderer("predicates@v2").render(st)


def test_factors_change_only_what_they_should(states):
    import re
    for st in states:
        for fmt in ("natural_language", "predicates"):
            up = get_renderer(f"{fmt}_yup_bare@mech1").render(st)
            down = get_renderer(f"{fmt}_ydown_bare@mech1").render(st)
            # same number of lines and same line "shapes" once digits and frame words are masked
            mask = lambda t: re.sub(r"-?\d+", "#", t).replace("south_west", "C").replace("north_west", "C") \
                .replace("south-west", "C").replace("north-west", "C")
            m_up, m_down = mask(up), mask(down)
            assert len(up.split("\n")) == len(down.split("\n"))
            diff = [(a, b) for a, b in zip(m_up.split("\n"), m_down.split("\n")) if a != b]
            # only the y-axis direction statement and the N/S delta statements differ (NL: wording; predicates: sign)
            assert len(diff) <= 3 and all(("north" in a or "y " in a or "dy" in a) for a, _ in diff), diff
            # labelling only inserts "x=" and "y=" before coordinates
            for conv in ("yup", "ydown"):
                bare = get_renderer(f"{fmt}_{conv}_bare@mech1").render(st)
                lab = get_renderer(f"{fmt}_{conv}_labelled@mech1").render(st)
                assert lab.replace("x=", "").replace("y=", "") == bare and lab == label_axes(bare)


def test_strict_decoders_reject_mixed_or_tampered_labelling(states):
    st = states[0]
    lab = get_renderer("predicates_yup_labelled@mech1")
    text = lab.render(st)
    mixed = text.replace("agent_at(x=", "agent_at(", 1).replace(", y=", ", ", 1)
    with pytest.raises(DecodeError):
        lab.decode(mixed)
    bare = get_renderer("predicates_yup_bare@mech1")
    with pytest.raises(DecodeError):
        bare.decode(text)
    # a y-up decoder must reject a y-down rendering (frame declaration mismatch)
    with pytest.raises(DecodeError):
        get_renderer("natural_language_yup_bare@mech1").decode(get_renderer("natural_language_ydown_bare@mech1").render(st))
    # the y-down decoder rejects a missing legal-action sentence
    t = get_renderer("natural_language_ydown_bare@mech1").render(st)
    with pytest.raises(DecodeError):
        get_renderer("natural_language_ydown_bare@mech1").decode("\n".join(t.split("\n")[:-1]))
