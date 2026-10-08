import pytest
from helpers import HAND_STATE

from state_interface.gridworld import ascii_debug, from_legacy_env, successor, valid_actions, with_agent
from state_interface.optimal_actions import TerminalStateError, UnreachableStateError, compute_ground_truth
from state_interface.state import CanonicalGridState, InvalidStateError, facts_to_state


# ---------------------------------------------------------------- state ----
def test_walls_are_normalised_and_order_independent():
    a = CanonicalGridState(4, 3, (0, 1), (3, 0), ((2, 1), (2, 0)))
    b = CanonicalGridState(4, 3, (0, 1), (3, 0), [(2, 0), (2, 1), (2, 0)])
    assert a == b
    assert a.walls == ((2, 0), (2, 1))  # row-major
    assert a.state_hash() == b.state_hash()


def test_hash_is_stable_golden_value():
    # If this fails, the canonical serialization changed: every state id in
    # every bank and run changes too. Bump STATE_SCHEMA_VERSION deliberately.
    assert HAND_STATE.canonical_json() == (
        '{"action_deltas":{"E":[1,0],"N":[0,-1],"S":[0,1],"W":[-1,0]},"agent":[0,1],"goal":[3,0],'
        '"height":3,"origin":[0,0],"origin_corner":"north_west","position_order":["x","y"],'
        '"schema":"canonical_grid_state/v1","walls":[[2,0],[2,1]],"width":4,'
        '"x_increases_toward":"east","y_increases_toward":"south"}'
    )
    assert HAND_STATE.state_hash() == HAND_STATE.state_hash()
    assert HAND_STATE.state_id() == "gs_" + HAND_STATE.state_hash()[:12]


def test_hash_changes_with_any_fact():
    h = HAND_STATE.state_hash()
    assert with_agent(HAND_STATE, (1, 1)).state_hash() != h
    assert CanonicalGridState(4, 3, (0, 1), (3, 0), ((2, 1),)).state_hash() != h
    assert CanonicalGridState(5, 3, (0, 1), (3, 0), ((2, 1), (2, 0))).state_hash() != h


def test_dict_roundtrip():
    assert CanonicalGridState.from_dict(HAND_STATE.to_dict()) == HAND_STATE
    d = HAND_STATE.to_dict()
    d["origin_corner"] = "south_west"
    with pytest.raises(InvalidStateError):
        CanonicalGridState.from_dict(d)


@pytest.mark.parametrize("kwargs", [
    dict(width=0, height=3, agent=(0, 0), goal=(1, 1)),
    dict(width=3, height=3, agent=(3, 0), goal=(1, 1)),
    dict(width=3, height=3, agent=(0, 0), goal=(1, 1), walls=((0, 0),)),
    dict(width=3, height=3, agent=(0, 0), goal=(1, 1), walls=((1, 1),)),
    dict(width=3, height=3, agent=(0, 0), goal=(1, 1), walls=((5, 5),)),
    dict(width=3, height=3, agent=(0.0, 0), goal=(1, 1)),
])
def test_invalid_states_rejected(kwargs):
    with pytest.raises(InvalidStateError):
        CanonicalGridState(**kwargs)


def test_facts_roundtrip_and_rejects_extra_facts():
    facts = HAND_STATE.canonical_facts()
    assert facts_to_state(facts) == HAND_STATE
    with pytest.raises(InvalidStateError):
        facts_to_state(facts | {("hint", "go east")})
    with pytest.raises(InvalidStateError):
        facts_to_state(facts - {("agent", 0, 1)})


def test_legacy_env_adapter():
    class FakeEnv:
        width, height, pos, goal, walls = 4, 3, (0, 1), (3, 0), {(2, 0), (2, 1)}

    assert from_legacy_env(FakeEnv()) == HAND_STATE


# ------------------------------------------------------------ dynamics ----
def test_successor_and_valid_actions():
    # Agent (0,1): N->(0,0) open, S->(0,2) open, E->(1,1) open, W out of bounds.
    assert valid_actions(HAND_STATE) == ("N", "S", "E")
    assert successor(HAND_STATE, "W") is None
    assert successor(HAND_STATE, "E") == (1, 1)
    s = with_agent(HAND_STATE, (1, 1))
    assert successor(s, "E") is None  # wall at (2,1)
    assert successor(s, "X") is None


def test_ascii_debug():
    assert ascii_debug(HAND_STATE) == "..#G\nA.#.\n...."


# --------------------------------------------------------- ground truth ----
def test_hand_ground_truth_unique_optimal():
    # The wall column x=2 is open only at y=2, so the shortest path is
    # (0,1)->(0,2)|(1,1)... distance 6: e.g. S,E,E,E,N,N or E,S,E,E,N,N.
    gt = compute_ground_truth(HAND_STATE)
    assert gt.shortest_distance == 6
    assert gt.valid_actions == ("N", "S", "E")
    assert gt.successor_distances == {"N": 7, "S": 5, "E": 5, "W": None}
    assert gt.optimal_actions == ("S", "E")  # tied
    assert gt.is_optimal("S") and gt.is_optimal("E")
    assert not gt.is_optimal("N") and gt.is_valid("N")
    assert not gt.is_valid("W")


def test_tied_optimal_actions_open_grid():
    s = CanonicalGridState(3, 3, agent=(0, 0), goal=(2, 2))
    gt = compute_ground_truth(s)
    assert gt.shortest_distance == 4
    assert gt.optimal_actions == ("S", "E")
    assert gt.valid_actions == ("S", "E")


def test_tie_around_obstacle():
    #   y\x 0 1 2
    #   0   . . .
    #   1   . A .      goal (1,3) is directly south but (1,2) is a wall;
    #   2   . # .      going W or E costs 4, going N costs 6
    #   3   . G .
    s = CanonicalGridState(3, 4, agent=(1, 1), goal=(1, 3), walls=((1, 2),))
    gt = compute_ground_truth(s)
    assert gt.shortest_distance == 4
    assert gt.optimal_actions == ("E", "W")
    # Remove the north escape too: still a tie, nothing truncated.
    s2 = CanonicalGridState(3, 4, agent=(1, 1), goal=(1, 3), walls=((1, 2), (1, 0)))
    assert compute_ground_truth(s2).optimal_actions == ("E", "W")


def _reference_distance(state, start):
    """Independent O(n^3) relaxation, deliberately not BFS."""
    INF = 10**9
    cells = [(x, y) for x in range(state.width) for y in range(state.height) if (x, y) not in state.wall_set()]
    dist = {c: INF for c in cells}
    dist[state.goal] = 0
    for _ in range(len(cells)):
        for (x, y) in cells:
            for n in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
                if n in dist and dist[n] + 1 < dist[(x, y)]:
                    dist[(x, y)] = dist[n] + 1
    return dist.get(start, INF)


def test_ground_truth_matches_independent_reference_on_random_layouts():
    import random

    rng = random.Random(0)
    checked_ties = checked_unreachable = 0
    for _ in range(300):
        w, h = rng.randint(2, 6), rng.randint(2, 6)
        walls = [(x, y) for x in range(w) for y in range(h) if rng.random() < 0.3]
        open_cells = [(x, y) for x in range(w) for y in range(h) if (x, y) not in set(walls)]
        if len(open_cells) < 2:
            continue
        agent, goal = rng.sample(open_cells, 2)
        s = CanonicalGridState(w, h, agent, goal, tuple(walls))
        d = _reference_distance(s, agent)
        if d >= 10**9:
            with pytest.raises(UnreachableStateError):
                compute_ground_truth(s)
            checked_unreachable += 1
            continue
        gt = compute_ground_truth(s)
        assert gt.shortest_distance == d
        expected = tuple(a for a in ("N", "S", "E", "W")
                         if (n := successor(s, a)) is not None and _reference_distance(s, n) == d - 1)
        assert gt.optimal_actions == expected
        checked_ties += len(expected) > 1
    assert checked_ties > 10 and checked_unreachable > 5


def test_detour_where_greedy_move_is_suboptimal():
    #   y\x 0 1 2
    #   0   A # G
    #   1   . # .
    #   2   . . .
    s = CanonicalGridState(3, 3, agent=(0, 0), goal=(2, 0), walls=((1, 0), (1, 1)))
    gt = compute_ground_truth(s)
    assert gt.shortest_distance == 6
    assert gt.optimal_actions == ("S",)
    assert gt.valid_actions == ("S",)


def test_unreachable_state_rejected():
    s = CanonicalGridState(3, 3, agent=(0, 0), goal=(2, 2), walls=((1, 0), (1, 1), (1, 2)))
    with pytest.raises(UnreachableStateError):
        compute_ground_truth(s)


def test_terminal_state_rejected():
    with pytest.raises(TerminalStateError):
        compute_ground_truth(CanonicalGridState(3, 3, agent=(1, 1), goal=(1, 1)))
