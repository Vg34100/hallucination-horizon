import re

import pytest
from helpers import HAND_STATE

from state_interface.prompts import DEFAULT_TEMPLATE_ID, build_prompt, extract_state_block, render_observation
from state_interface.renderers import PRIMARY_SERIALIZERS, DecodeError, all_renderers, get_renderer
from state_interface.renderers.natural_language import NaturalLanguageRenderer
from state_interface.state import CanonicalGridState
from state_interface.verification import verify_rendering, verify_states, verify_text

EDGE_STATES = [
    HAND_STATE,
    CanonicalGridState(3, 3, (0, 0), (2, 2)),                      # no walls
    CanonicalGridState(3, 2, (0, 0), (2, 1), ((1, 0),)),           # exactly one wall
    CanonicalGridState(2, 3, (0, 0), (1, 2), ((1, 0), (0, 2))),    # exactly two walls
    CanonicalGridState(12, 11, (11, 10), (0, 0), ((5, 5), (10, 3), (0, 10))),  # multi-digit coords
]

GOLDEN = {
    "natural_language": (
        "The grid is 4 cells wide and 3 cells tall.\n"
        "Positions are written as (x, y).\n"
        "Position (0, 0) is the north-west corner.\n"
        "x increases toward the east and y increases toward the south.\n"
        "Action N moves one cell north (y decreases by 1).\n"
        "Action S moves one cell south (y increases by 1).\n"
        "Action E moves one cell east (x increases by 1).\n"
        "Action W moves one cell west (x decreases by 1).\n"
        "The agent is at (0, 1).\n"
        "The goal is at (3, 0).\n"
        "There are walls at (2, 0) and (2, 1)."
    ),
    "json": (
        "{\n"
        '  "grid": {"width": 4, "height": 3},\n'
        '  "position_format": ["x", "y"],\n'
        '  "origin": {"position": [0, 0], "corner": "north_west"},\n'
        '  "axes": {"x_increases_toward": "east", "y_increases_toward": "south"},\n'
        '  "actions": {"N": {"dx": 0, "dy": -1}, "S": {"dx": 0, "dy": 1}, "E": {"dx": 1, "dy": 0}, '
        '"W": {"dx": -1, "dy": 0}},\n'
        '  "agent": [0, 1],\n'
        '  "goal": [3, 0],\n'
        '  "walls": [[2, 0], [2, 1]]\n'
        "}"
    ),
    "key_value": (
        "grid_width: 4\ngrid_height: 3\nposition_format: (x, y)\norigin: (0, 0) north_west\n"
        "x_increases_toward: east\ny_increases_toward: south\n"
        "action_N: dx=0, dy=-1\naction_S: dx=0, dy=1\naction_E: dx=1, dy=0\naction_W: dx=-1, dy=0\n"
        "agent: (0, 1)\ngoal: (3, 0)\nwalls:\n- (2, 0)\n- (2, 1)"
    ),
    "predicates": (
        "grid_width(4).\ngrid_height(3).\nposition_format(x, y).\norigin(0, 0, north_west).\n"
        "x_increases_toward(east).\ny_increases_toward(south).\n"
        "action_dx(N, 0).\naction_dy(N, -1).\naction_dx(S, 0).\naction_dy(S, 1).\n"
        "action_dx(E, 1).\naction_dy(E, 0).\naction_dx(W, -1).\naction_dy(W, 0).\n"
        "agent_at(0, 1).\ngoal_at(3, 0).\nwall(2, 0).\nwall(2, 1)."
    ),
}


@pytest.mark.parametrize("sid", PRIMARY_SERIALIZERS)
def test_golden_render(sid):
    assert get_renderer(sid).render(HAND_STATE) == GOLDEN[sid]


@pytest.mark.parametrize("sid", PRIMARY_SERIALIZERS)
@pytest.mark.parametrize("state", EDGE_STATES, ids=lambda s: s.state_id())
def test_round_trip_equivalence(sid, state):
    r = get_renderer(sid)
    assert r.decode(r.render(state)) == state.canonical_facts()
    assert verify_rendering(state, r).ok


def test_round_trip_on_generated_bank(tmp_path):
    from helpers import tiny_bank_cfg

    from state_interface.state_bank import generate_state_bank

    records, _ = generate_state_bank(tiny_bank_cfg(tmp_path / "b.jsonl", n_states=30, base_seed=3))
    report = verify_states([r.state for r in records], all_renderers())
    assert report.ok, [f.describe() for f in report.failures] + report.wrapper_errors
    assert len(report.results) == 30 * 4


def test_empty_wall_forms():
    s = EDGE_STATES[1]
    assert "There are no walls." in get_renderer("natural_language").render(s)
    assert '"walls": []' in get_renderer("json").render(s)
    assert get_renderer("key_value").render(s).endswith("walls: none")
    assert "wall(" not in get_renderer("predicates").render(s)


# ---- mutations: verifier must catch omitted, changed, or added facts -------
def _mutations(sid: str) -> dict[str, tuple[str, str]]:
    """(old, new) substitutions applied to the golden rendering."""
    return {
        "natural_language": {
            "omit_wall": ("(2, 0) and (2, 1)", "(2, 1)"),
            "change_agent": ("The agent is at (0, 1).", "The agent is at (1, 1)."),
            "change_goal": ("goal is at (3, 0)", "goal is at (3, 2)"),
            "change_width": ("4 cells wide", "5 cells wide"),
            "flip_axis": ("y increases toward the south", "y increases toward the north"),
            "contradictory_direction": ("Action N moves one cell north", "Action N moves one cell south"),
            "change_action_delta": ("Action E moves one cell east (x increases by 1)",
                                    "Action E moves one cell west (x decreases by 1)"),
            "add_hint": ("The goal is at (3, 0).", "The goal is at (3, 0).\nHint: move east first."),
            "add_wall": ("(2, 0) and (2, 1)", "(2, 0), (2, 1), and (0, 0)"),
            "drop_origin": ("Position (0, 0) is the north-west corner.\n", ""),
        },
        "json": {
            "omit_wall": ("[[2, 0], [2, 1]]", "[[2, 1]]"),
            "change_agent": ('"agent": [0, 1]', '"agent": [1, 1]'),
            "change_width": ('"width": 4', '"width": 5'),
            "flip_axis": ('"y_increases_toward": "south"', '"y_increases_toward": "north"'),
            "change_action_delta": ('"E": {"dx": 1', '"E": {"dx": -1'),
            "add_hint": ('"goal": [3, 0],', '"goal": [3, 0],\n  "hint": "east",'),
            "add_wall": ("[[2, 0], [2, 1]]", "[[2, 0], [2, 1], [0, 0]]"),
            "duplicate_key": ('"goal": [3, 0],', '"goal": [3, 0],\n  "goal": [3, 0],'),
            "bool_for_int": ('"width": 4', '"width": true'),
        },
        "key_value": {
            "omit_wall": ("- (2, 0)\n", ""),
            "change_agent": ("agent: (0, 1)", "agent: (1, 1)"),
            "change_height": ("grid_height: 3", "grid_height: 4"),
            "flip_axis": ("x_increases_toward: east", "x_increases_toward: west"),
            "change_action_delta": ("action_S: dx=0, dy=1", "action_S: dx=0, dy=-1"),
            "add_hint": ("goal: (3, 0)", "goal: (3, 0)\nhint: east"),
            "add_wall": ("- (2, 1)", "- (2, 1)\n- (0, 0)"),
            "duplicate_wall": ("- (2, 1)", "- (2, 1)\n- (2, 1)"),
        },
        "predicates": {
            "omit_wall": ("wall(2, 0).\n", ""),
            "change_agent": ("agent_at(0, 1).", "agent_at(1, 1)."),
            "change_origin": ("origin(0, 0, north_west).", "origin(0, 0, south_west)."),
            "change_action_delta": ("action_dy(N, -1).", "action_dy(N, 1)."),
            "drop_action_half": ("action_dy(W, 0).\n", ""),
            "add_hint": ("goal_at(3, 0).", "goal_at(3, 0).\nprefer(east)."),
            "add_wall": ("wall(2, 1).", "wall(2, 1).\nwall(0, 0)."),
            "add_action": ("action_dy(W, 0).", "action_dy(W, 0).\naction_dx(X, 1).\naction_dy(X, 1)."),
        },
    }[sid]


@pytest.mark.parametrize("sid", PRIMARY_SERIALIZERS)
def test_mutated_renderings_fail_verification(sid):
    r = get_renderer(sid)
    text = r.render(HAND_STATE)
    for name, (old, new) in _mutations(sid).items():
        assert old in text, f"{sid}/{name}: mutation anchor missing"
        mutated = text.replace(old, new, 1)
        res = verify_text(HAND_STATE, r, mutated)
        assert not res.ok, f"{sid}/{name} was not detected"


def test_buggy_renderer_subclass_is_caught():
    class OmitsGoal(NaturalLanguageRenderer):
        def render(self, state):
            return "\n".join(l for l in super().render(state).split("\n") if "goal" not in l)

    class AddsDistanceHint(NaturalLanguageRenderer):
        def render(self, state):
            return super().render(state) + "\nThe goal is 6 moves away."

    for bad in (OmitsGoal(), AddsDistanceHint()):
        res = verify_rendering(HAND_STATE, bad)
        assert not res.ok


def test_line_order_does_not_matter_but_content_does():
    r = get_renderer("predicates")
    lines = r.render(HAND_STATE).split("\n")
    assert r.decode("\n".join(reversed(lines))) == HAND_STATE.canonical_facts()
    with pytest.raises(DecodeError):
        r.decode("\n".join(lines + ["wall(2, 0)."]))  # duplicate fact


# ---- prompt wrapper ---------------------------------------------------------
def test_prompt_wrapper_identical_across_serializers():
    obs = [render_observation(HAND_STATE, r) for r in all_renderers()]
    wrappers = {o.prompt_text.replace(o.state_text, "<STATE>") for o in obs}
    assert len(wrappers) == 1
    (w,) = wrappers
    assert w.count("<STATE>") == 1
    assert "Available actions: N, S, E, W" in w
    assert "step by step" not in w.lower()
    assert len({o.prompt_hash for o in obs}) == 4
    assert {o.canonical_state_hash for o in obs} == {HAND_STATE.state_hash()}


def test_prompt_contains_no_state_specific_text_outside_block():
    obs = render_observation(HAND_STATE, get_renderer("json"))
    outside = obs.prompt_text.replace(obs.state_text, "")
    assert not re.search(r"\d", outside), "wrapper must not contain coordinates or counts"


def test_extract_state_block_roundtrip():
    prompt = build_prompt("STATE TEXT", DEFAULT_TEMPLATE_ID)
    assert extract_state_block(prompt) == "STATE TEXT"
    with pytest.raises(ValueError):
        extract_state_block("something else")


def test_observation_metadata():
    o = render_observation(HAND_STATE, get_renderer("key_value"))
    assert o.serializer_id == "key_value" and o.serializer_version == "v1"
    assert o.prompt_template_id == DEFAULT_TEMPLATE_ID
    assert o.state_id == HAND_STATE.state_id()
