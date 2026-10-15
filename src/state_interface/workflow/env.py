"""Permission-aware workflow environment (``workflow_env/v1``): a deterministic, local tool/API simulation.

An agent must complete goal tasks in a small job system. Tools (actions):

* ``RUN <task>``: legal iff the task is not done, every prerequisite task is done, and the agent holds
  the permission the task requires (if any). Effect: the task becomes done; any permission the task
  *revokes* is removed from the agent.
* ``GRANT <permission>``: legal iff the permission is not held and the remaining credits cover its
  cost. Effect: the permission is held; credits decrease by its cost.

The objective is to complete every goal task. It is verifiable from the state. The reasoning needed
is dependency resolution (backward chaining over prerequisites), satisfying tool preconditions,
budgeting a consumable resource, and ordering around revocations. Credits only ever decrease and
revocations are permanent, so some legal actions lead to dead ends from which the goal is
unreachable. No spatial coordinates are involved.

Ground truth comes from an exact BFS over the finite reachable state space. An action is optimal iff
it is legal and its successor's shortest distance to the goal is d - 1 (all ties kept); a legal
action whose successor cannot reach the goal is a dead-end action.
"""

from __future__ import annotations

import hashlib
import json
import random
from collections import deque
from dataclasses import dataclass, field, replace
from typing import Any

ENV_VERSION = "workflow_env/v1"


@dataclass(frozen=True)
class Task:
    name: str
    deps: tuple[str, ...] = ()
    perm: str | None = None
    revokes: tuple[str, ...] = ()


@dataclass(frozen=True)
class WorkflowState:
    """Canonical state: static spec (tasks, permission costs, goal) plus dynamic facts."""

    tasks: tuple[Task, ...]
    perm_costs: tuple[tuple[str, int], ...]
    goal: tuple[str, ...]
    done: frozenset[str] = frozenset()
    held: frozenset[str] = frozenset()
    credits: int = 0

    def __post_init__(self) -> None:
        names = [t.name for t in self.tasks]
        perms = [p for p, _ in self.perm_costs]
        if len(set(names)) != len(names) or len(set(perms)) != len(perms):
            raise ValueError("duplicate task or permission name")
        if names != sorted(names, key=_natural) or perms != sorted(perms, key=_natural):
            raise ValueError("tasks and permissions must be in canonical (natural) order")
        for t in self.tasks:
            if any(d not in names for d in t.deps) or (t.perm is not None and t.perm not in perms):
                raise ValueError(f"task {t.name}: unknown dependency or permission")
            if any(p not in perms for p in t.revokes) or list(t.deps) != sorted(t.deps, key=_natural):
                raise ValueError(f"task {t.name}: bad revokes or unsorted deps")
        if not self.goal or any(g not in names for g in self.goal) or list(self.goal) != sorted(self.goal, key=_natural):
            raise ValueError("goal must be a non-empty sorted list of known tasks")
        if not self.done <= set(names) or not self.held <= set(perms) or self.credits < 0:
            raise ValueError("bad dynamic state")
        _check_acyclic(self.tasks)

    # ----------------------------------------------------------- identity --
    def to_dict(self) -> dict[str, Any]:
        return {
            "tasks": [{"name": t.name, "deps": list(t.deps), "perm": t.perm, "revokes": list(t.revokes)} for t in self.tasks],
            "perm_costs": [[p, c] for p, c in self.perm_costs],
            "goal": list(self.goal),
            "done": sorted(self.done, key=_natural),
            "held": sorted(self.held, key=_natural),
            "credits": self.credits,
        }

    @staticmethod
    def from_dict(d: dict[str, Any]) -> WorkflowState:
        return WorkflowState(
            tasks=tuple(Task(t["name"], tuple(t["deps"]), t["perm"], tuple(t["revokes"])) for t in d["tasks"]),
            perm_costs=tuple((p, int(c)) for p, c in d["perm_costs"]), goal=tuple(d["goal"]),
            done=frozenset(d["done"]), held=frozenset(d["held"]), credits=int(d["credits"]))

    def canonical_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))

    def state_hash(self) -> str:
        return hashlib.sha256(self.canonical_json().encode()).hexdigest()

    def state_id(self) -> str:
        return "wf_" + self.state_hash()[:12]

    # -------------------------------------------------------------- facts --
    def canonical_facts(self) -> frozenset[tuple]:
        """The complete decision-relevant information, as a set of ground facts."""
        f: list[tuple] = []
        for t in self.tasks:
            f.append(("task", t.name))
            f += [("requires_task", t.name, d) for d in t.deps]
            if t.perm is not None:
                f.append(("requires_permission", t.name, t.perm))
            f += [("revokes", t.name, p) for p in t.revokes]
        for p, c in self.perm_costs:
            f += [("permission", p), ("cost", p, c)]
        f += [("goal", g) for g in self.goal]
        f += [("done", t) for t in self.done]
        f += [("held", p) for p in self.held]
        f.append(("credits", self.credits))
        return frozenset(f)

    @property
    def task_map(self) -> dict[str, Task]:
        return {t.name: t for t in self.tasks}

    @property
    def cost_map(self) -> dict[str, int]:
        return dict(self.perm_costs)

    def dynamic_key(self) -> tuple:
        return (self.done, self.held, self.credits)

    def is_goal(self) -> bool:
        return set(self.goal) <= self.done


def _natural(s: str) -> tuple:
    return (s.rstrip("0123456789"), int(s[len(s.rstrip("0123456789")):] or 0))


def _check_acyclic(tasks: tuple[Task, ...]) -> None:
    deps = {t.name: set(t.deps) for t in tasks}
    seen: set[str] = set()
    while len(seen) < len(deps):
        ready = [n for n, d in deps.items() if n not in seen and d <= seen]
        if not ready:
            raise ValueError("dependency graph has a cycle")
        seen.update(ready)


# ------------------------------------------------------------------ actions --
def all_actions(s: WorkflowState) -> list[str]:
    """Fixed presentation order: RUN actions in task order, then GRANT actions in permission order."""
    return [f"RUN {t.name}" for t in s.tasks] + [f"GRANT {p}" for p, _ in s.perm_costs]


def is_legal(s: WorkflowState, action: str) -> bool:
    kind, _, arg = action.partition(" ")
    if kind == "RUN" and arg in s.task_map:
        t = s.task_map[arg]
        return arg not in s.done and set(t.deps) <= s.done and (t.perm is None or t.perm in s.held)
    if kind == "GRANT" and arg in s.cost_map:
        return arg not in s.held and s.credits >= s.cost_map[arg]
    return False


def legal_actions(s: WorkflowState) -> list[str]:
    return [a for a in all_actions(s) if is_legal(s, a)]


def apply(s: WorkflowState, action: str) -> WorkflowState:
    if not is_legal(s, action):
        raise ValueError(f"illegal action {action!r}")
    kind, _, arg = action.partition(" ")
    if kind == "RUN":
        return replace(s, done=s.done | {arg}, held=s.held - set(s.task_map[arg].revokes))
    return replace(s, held=s.held | {arg}, credits=s.credits - s.cost_map[arg])


# ------------------------------------------------------------- ground truth --
@dataclass(frozen=True)
class GroundTruth:
    shortest_distance: int | None  # None: unsolvable
    legal_actions: tuple[str, ...]
    successor_distances: dict[str, int | None] = field(hash=False)
    optimal_actions: tuple[str, ...]
    dead_end_actions: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {"shortest_distance": self.shortest_distance, "legal_actions": list(self.legal_actions),
                "successor_distances": self.successor_distances, "optimal_actions": list(self.optimal_actions),
                "dead_end_actions": list(self.dead_end_actions)}


def distances(s: WorkflowState) -> dict[tuple, int]:
    """Exact shortest distance to the goal for every state reachable from ``s`` (unsolvable states omitted)."""
    start = s.dynamic_key()
    states = {start: s}
    succ: dict[tuple, list[tuple]] = {}
    q = deque([start])
    while q:
        k = q.popleft()
        cur = states[k]
        succ[k] = []
        if cur.is_goal():
            continue  # episodes end at the goal
        for a in legal_actions(cur):
            nxt = apply(cur, a)
            nk = nxt.dynamic_key()
            succ[k].append(nk)
            if nk not in states:
                states[nk] = nxt
                q.append(nk)
    pred: dict[tuple, list[tuple]] = {k: [] for k in states}
    for k, vs in succ.items():
        for v in vs:
            pred[v].append(k)
    dist = {k: 0 for k, st in states.items() if st.is_goal()}
    q = deque(dist)
    while q:
        k = q.popleft()
        for p in pred[k]:
            if p not in dist:
                dist[p] = dist[k] + 1
                q.append(p)
    return dist


def ground_truth(s: WorkflowState) -> GroundTruth:
    dist = distances(s)
    d = dist.get(s.dynamic_key())
    legal = legal_actions(s)
    succ = {a: dist.get(apply(s, a).dynamic_key()) for a in legal}
    optimal = tuple(a for a in legal if d is not None and succ[a] == d - 1)
    dead = tuple(a for a in legal if succ[a] is None)
    return GroundTruth(d, tuple(legal), succ, optimal, dead)


# ------------------------------------------------------------- generation --
@dataclass(frozen=True)
class GeneratorConfig:
    name: str
    base_seed: int
    n_states: int
    n_tasks: tuple[int, int] = (5, 7)
    n_perms: tuple[int, int] = (2, 3)
    min_distance: int = 3
    max_distance: int = 7
    min_legal: int = 2
    dead_end_fraction: float = 0.5  # target share of states with >= 1 legal dead-end action
    max_attempts: int = 200000
    exclude_hashes: frozenset[str] = frozenset()
    # Generator knobs added for the wf2 calibration banks (docs/workflow_v1/DESIGN_v2_AMENDMENT.md). The defaults
    # reproduce the wf1 generator exactly (same RNG call sequence, same banks).
    dep_choices: tuple[int, ...] = (0, 1, 1, 2)  # number of prerequisites, drawn uniformly from this list
    perm_prob: float = 0.55  # P(task requires a permission)
    revoke_prob: float = 0.25  # P(task revokes a permission)
    goal_choices: tuple[int, ...] = (1, 1, 2)  # number of goal tasks (among sink tasks)
    held_prob: float = 0.25  # P(permission initially held)
    credits: tuple[int, int] = (1, 6)
    max_optimal_fraction: float = 1.0  # reject states where |optimal| / |legal| exceeds this (1.0: off)


def _random_spec(rng: random.Random, cfg: GeneratorConfig) -> WorkflowState:
    n_t, n_p = rng.randint(*cfg.n_tasks), rng.randint(*cfg.n_perms)
    names = [f"T{i}" for i in range(1, n_t + 1)]
    perms = [f"P{i}" for i in range(1, n_p + 1)]
    # random DAG over a random topological order, so task numbering does not reveal the order
    order = names[:]
    rng.shuffle(order)
    tasks = []
    for name in names:
        earlier = order[: order.index(name)]
        deps = tuple(sorted(rng.sample(earlier, min(len(earlier), rng.choice(list(cfg.dep_choices)))), key=_natural))
        perm = rng.choice(perms) if rng.random() < cfg.perm_prob else None
        revokes = (rng.choice(perms),) if rng.random() < cfg.revoke_prob else ()
        tasks.append(Task(name, deps, perm, revokes))
    costs = tuple((p, rng.randint(1, 3)) for p in perms)
    sinks = [t for t in names if not any(t in x.deps for x in tasks)]
    goal = tuple(sorted(rng.sample(sinks, min(len(sinks), rng.choice(list(cfg.goal_choices)))), key=_natural))
    held = frozenset(p for p in perms if rng.random() < cfg.held_prob)
    credits = rng.randint(*cfg.credits)
    return WorkflowState(tuple(tasks), costs, goal, frozenset(), held, credits)


def generate_bank(cfg: GeneratorConfig) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Deterministic, model-independent bank of solvable states, stratified by dead-end presence."""
    rng = random.Random(cfg.base_seed)
    want_dead = round(cfg.n_states * cfg.dead_end_fraction)
    quota = {True: want_dead, False: cfg.n_states - want_dead}
    out, seen = [], set(cfg.exclude_hashes)
    rej: dict[str, int] = {}
    for attempt in range(cfg.max_attempts):
        if len(out) == cfg.n_states:
            break
        s = _random_spec(rng, cfg)
        h = s.state_hash()
        gt = ground_truth(s)
        reason = None
        if h in seen:
            reason = "duplicate_or_excluded"
        elif gt.shortest_distance is None:
            reason = "unsolvable"
        elif not cfg.min_distance <= gt.shortest_distance <= cfg.max_distance:
            reason = "distance_out_of_range"
        elif len(gt.legal_actions) < cfg.min_legal:
            reason = "too_few_legal"
        elif len(gt.optimal_actions) == len(gt.legal_actions):
            reason = "no_wrong_choice"
        elif len(gt.optimal_actions) / len(gt.legal_actions) > cfg.max_optimal_fraction:
            reason = "optimal_fraction_too_high"
        elif quota[bool(gt.dead_end_actions)] == 0:
            reason = "stratum_full"
        if reason:
            rej[reason] = rej.get(reason, 0) + 1
            continue
        quota[bool(gt.dead_end_actions)] -= 1
        seen.add(h)
        out.append({"state_id": s.state_id(), "state_hash": h, "state": s.to_dict(), "ground_truth": gt.to_dict(),
                    "metadata": {"n_tasks": len(s.tasks), "n_perms": len(s.perm_costs),
                                 "has_dead_end_action": bool(gt.dead_end_actions),
                                 "has_tied_optimal": len(gt.optimal_actions) > 1,
                                 "n_legal": len(gt.legal_actions), "attempt": attempt}})
    if len(out) < cfg.n_states:
        raise RuntimeError(f"could only generate {len(out)} states: {rej}")
    stats = {"env_version": ENV_VERSION, "config": {**cfg.__dict__, "exclude_hashes": len(cfg.exclude_hashes)},
             "rejections": rej}
    return out, stats
