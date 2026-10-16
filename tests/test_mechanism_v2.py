"""Mechanism v2 serializers: mech1 plus ONE fix, a physical wall order shared by both conventions (audit M1)."""

import re

import pytest

from state_interface.renderers import MECHANISM_SERIALIZERS_V1, MECHANISM_SERIALIZERS_V2, get_renderer
from state_interface.renderers.base import DecodeError, legal_observation_facts
from state_interface.state_bank import load_state_bank
from state_interface.verification import verify_rendering

BANKS = ("data/state_banks/final_competence_v1.jsonl", "data/state_banks/mechanism_v1.jsonl")


@pytest.fixture(scope="module")
def states():
    return [r.state for b in BANKS for r in load_state_bank(b)[0]]


def _walls(text: str) -> list[tuple[int, int]]:
    line = next((l for l in text.split("\n") if l.startswith("There are walls at ")), None)
    pairs = re.findall(r"\((?:x=)?(-?\d+), (?:y=)?(-?\d+)\)", line) if line else re.findall(r"^wall\((?:x=)?(-?\d+), (?:y=)?(-?\d+)\)\.$", text, re.M)
    return [(int(a), int(b)) for a, b in pairs]


def test_registered_and_certified(states):
    assert len(MECHANISM_SERIALIZERS_V2) == 8 and all(s.endswith("@mech2") for s in MECHANISM_SERIALIZERS_V2)
    for st in states:
        for s in MECHANISM_SERIALIZERS_V2:
            r = get_renderer(s)
            assert r.decode(r.render(st)) == legal_observation_facts(st)
            assert verify_rendering(st, r).ok


def test_yup_cells_identical_to_mech1_and_ydown_differs_only_in_wall_order(states):
    for st in states:
        for s2 in MECHANISM_SERIALIZERS_V2:
            t2 = get_renderer(s2).render(st)
            t1 = get_renderer(s2.replace("@mech2", "@mech1")).render(st)
            if "_yup_" in s2:
                assert t2 == t1
            else:
                assert sorted(_walls(t2)) == sorted(_walls(t1))
                strip = lambda t: [l for l in t.split("\n") if not (l.startswith("wall(") or l.startswith("There are walls"))]
                assert strip(t2) == strip(t1)


def test_physical_wall_sequence_matches_across_conventions(states):
    for st in states:
        h = st.height
        for fmt in ("natural_language", "predicates"):
            for lab in ("bare", "labelled"):
                up = _walls(get_renderer(f"{fmt}_yup_{lab}@mech2").render(st))
                down = _walls(get_renderer(f"{fmt}_ydown_{lab}@mech2").render(st))
                # y-up coordinate (x, y) is the same cell as y-down (x, H-1-y): the sequences must match cell by cell
                assert [(x, h - 1 - y) for x, y in up] == down


def test_decoder_rejects_frame_sorted_wall_order(states):
    st = next(s for s in states if len(s.walls) >= 3 and len({w[1] for w in s.walls}) >= 2)
    for fmt in ("natural_language", "predicates"):
        r2 = get_renderer(f"{fmt}_ydown_bare@mech2")
        mech1_text = get_renderer(f"{fmt}_ydown_bare@mech1").render(st)  # frame-sorted order
        assert mech1_text != r2.render(st)
        with pytest.raises(DecodeError):
            r2.decode(mech1_text)


def test_labelling_still_exact_bijection(states):
    st = states[0]
    r = get_renderer("predicates_ydown_labelled@mech2")
    text = r.render(st)
    assert "(x=" in text and not re.search(r"\(\d+, \d+\)", text)
    with pytest.raises(DecodeError):
        r.decode(text.replace("(x=", "(", 1).replace("y=", "", 1))
    assert set(MECHANISM_SERIALIZERS_V1) & set(MECHANISM_SERIALIZERS_V2) == set()
