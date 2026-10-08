import pytest

from state_interface.parsing import parse_action_lenient, parse_action_strict


@pytest.mark.parametrize("raw,expected", [("N", "N"), ("S", "S"), (" E\n", "E"), ("\tW ", "W")])
def test_strict_accepts_exact_labels(raw, expected):
    r = parse_action_strict(raw)
    assert r.ok and r.action == expected and r.failure_reason is None


@pytest.mark.parametrize("raw,reason", [
    (None, "no_output"),
    ("", "empty"),
    ("   ", "empty"),
    ("n", "not_exact_label"),
    ("N.", "not_exact_label"),
    ("**N**", "not_exact_label"),
    ("North", "not_exact_label"),
    ("N or E", "not_exact_label"),
    ("I choose E", "not_exact_label"),
    ("E\nbecause the goal is east", "not_exact_label"),
    ("NE", "not_exact_label"),
    ("X", "not_exact_label"),
    ('{"action": "N"}', "not_exact_label"),
])
def test_strict_rejects_everything_else(raw, reason):
    r = parse_action_strict(raw)
    assert not r.ok
    assert r.action is None
    assert r.failure_reason == reason


def test_strict_never_invents_an_action():
    # Same garbage, many times: always None, never a substitute move.
    assert {parse_action_strict("I am not sure").action for _ in range(100)} == {None}


@pytest.mark.parametrize("raw,expected", [
    ("N.", "N"), ("**E**", "E"), ("`s`", "S"), ("north", "N"), ("'W'", "W"),
    ("N or E", None), ("I choose E", None), ("", None), (None, None),
])
def test_lenient_diagnostic(raw, expected):
    assert parse_action_lenient(raw) == expected
