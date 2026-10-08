"""Model-independent bank of frozen, solvable decision states.

States are sampled from seeded random wall layouts (never from any model's
trajectories). Each candidate attempt uses its own RNG derived from
``(generator id, base seed, attempt index)``, so a bank is reproducible
byte-for-byte from its config. Unreachable, duplicate and out-of-range states
are rejected and counted.
"""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from state_interface.config import StateBankConfig
from state_interface.optimal_actions import ActionGroundTruth, UnreachableStateError, compute_ground_truth
from state_interface.state import ACTION_DELTAS, ACTIONS, STATE_SCHEMA_VERSION, CanonicalGridState

GENERATOR_ID = "uniform_random_walls/v1"
BANK_RECORD_SCHEMA = "state_bank_record/v1"


class StateBankError(RuntimeError):
    pass


@dataclass(frozen=True)
class StateRecord:
    state_id: str
    bank_index: int
    state: CanonicalGridState
    state_hash: str
    ground_truth: ActionGroundTruth
    metadata: dict[str, Any]
    source: dict[str, Any]

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "schema": BANK_RECORD_SCHEMA,
            "state_id": self.state_id,
            "bank_index": self.bank_index,
            "canonical_state_hash": self.state_hash,
            "state": self.state.to_dict(),
            "ground_truth": self.ground_truth.to_dict(),
            "metadata": self.metadata,
            "source": self.source,
        }

    @classmethod
    def from_json_dict(cls, d: dict[str, Any], verify: bool = True) -> "StateRecord":
        if d.get("schema") != BANK_RECORD_SCHEMA:
            raise StateBankError(f"unsupported bank record schema {d.get('schema')!r}")
        state = CanonicalGridState.from_dict(d["state"])
        rec = cls(
            state_id=d["state_id"],
            bank_index=d["bank_index"],
            state=state,
            state_hash=d["canonical_state_hash"],
            ground_truth=ActionGroundTruth.from_dict(d["ground_truth"]),
            metadata=d["metadata"],
            source=d["source"],
        )
        if verify:
            if state.state_hash() != rec.state_hash or state.state_id() != rec.state_id:
                raise StateBankError(f"{rec.state_id}: stored hash/id does not match state content")
            if compute_ground_truth(state) != rec.ground_truth:
                raise StateBankError(f"{rec.state_id}: stored ground truth does not match recomputation")
            if describe_state(state, rec.ground_truth) != rec.metadata:
                raise StateBankError(f"{rec.state_id}: stored metadata does not match recomputation")
        return rec


def describe_state(state: CanonicalGridState, gt: ActionGroundTruth) -> dict[str, Any]:
    """Model-independent difficulty metadata."""
    manhattan = abs(state.agent[0] - state.goal[0]) + abs(state.agent[1] - state.goal[1])
    improving = []
    for a in gt.valid_actions:
        dx, dy = ACTION_DELTAS[a]
        nxt = (state.agent[0] + dx, state.agent[1] + dy)
        if abs(nxt[0] - state.goal[0]) + abs(nxt[1] - state.goal[1]) < manhattan:
            improving.append(a)
    detour = gt.shortest_distance - manhattan
    n_cells = state.width * state.height
    return {
        "width": state.width,
        "height": state.height,
        "shortest_distance": gt.shortest_distance,
        "manhattan_distance": manhattan,
        "detour": detour,
        "branching_factor": len(gt.valid_actions),
        "n_optimal_actions": len(gt.optimal_actions),
        "has_tied_optimal": len(gt.optimal_actions) > 1,
        "wall_count": len(state.walls),
        "wall_density": round(len(state.walls) / n_cells, 6),
        "manhattan_improving_actions": improving,
        # True when no Manhattan-improving move is optimal: a naive
        # "head toward the goal" policy cannot pick an optimal action here.
        "greedy_misleading": not any(a in gt.optimal_actions for a in improving),
        "difficulty_class": "detour" if detour > 0 else "direct",
    }


def _attempt_seed(base_seed: int, attempt: int) -> int:
    digest = hashlib.sha256(f"{GENERATOR_ID}|{base_seed}|{attempt}".encode()).hexdigest()
    return int(digest[:16], 16)


def _sample_candidate(rng: random.Random, cfg: StateBankConfig) -> CanonicalGridState | None:
    width, height = rng.choice(cfg.grid_sizes)
    density = rng.choice(cfg.wall_densities)
    cells = [(x, y) for y in range(height) for x in range(width)]
    walls = [c for c in cells if rng.random() < density]
    wall_set = set(walls)
    open_cells = [c for c in cells if c not in wall_set]
    if len(open_cells) < 2:
        return None
    agent, goal = rng.sample(open_cells, 2)
    return CanonicalGridState(width=width, height=height, agent=agent, goal=goal, walls=tuple(walls))


def generate_state_bank(cfg: StateBankConfig) -> tuple[list[StateRecord], dict[str, Any]]:
    """Returns ``(records, generation_stats)``."""
    quotas: dict[Any, int] | None = None
    joint = cfg.tied_fraction is not None
    if joint:
        # Joint (difficulty_class, tie) quotas, largest-remainder over the product of marginals.
        fd = cfg.detour_fraction if cfg.detour_fraction is not None else 0.5
        cells = {(c, t): cfg.n_states * (fd if c == "detour" else 1 - fd)
                 * (cfg.tied_fraction if t else 1 - cfg.tied_fraction)
                 for c in ("direct", "detour") for t in (False, True)}
        if cfg.balance_unique_direction:
            # unique-optimal cells are split equally by the optimal action; tied cells are not
            cells = {k2: v2 for (c, t), v in cells.items()
                     for k2, v2 in ([((c, t, a), v / len(ACTIONS)) for a in ACTIONS] if not t else [((c, t, None), v)])}
        quotas = {k: int(v) for k, v in cells.items()}
        for k in sorted(cells, key=lambda k: (-(cells[k] - quotas[k]), repr(k)))[: cfg.n_states - sum(quotas.values())]:
            quotas[k] += 1
        filled: dict[Any, int] = {k: 0 for k in quotas}
    else:
        if cfg.detour_fraction is not None:
            n_detour = round(cfg.n_states * cfg.detour_fraction)
            quotas = {"detour": n_detour, "direct": cfg.n_states - n_detour}
        filled = {"detour": 0, "direct": 0}
    rejections = {"too_few_open_cells": 0, "unreachable": 0, "distance_out_of_range": 0,
                  "branching_too_low": 0, "duplicate": 0, "stratum_full": 0}
    if cfg.max_branching_factor is not None:
        rejections["branching_too_high"] = 0
    excluded: set[str] = set()
    for other in cfg.exclude_banks:
        excluded |= {json.loads(line)["canonical_state_hash"] for line in Path(other).read_text().splitlines()}
    if cfg.exclude_banks:
        rejections["in_excluded_bank"] = 0
    if cfg.require_aligned_straight:
        rejections["not_aligned_straight"] = 0
    if cfg.min_adjacent_walls is not None:
        rejections["too_few_adjacent_walls"] = 0
    action_quota: dict[str, int] | None = None
    if cfg.balance_optimal_action:
        if cfg.n_states % len(ACTIONS):
            raise StateBankError("balance_optimal_action needs n_states divisible by 4")
        action_quota = {a: cfg.n_states // len(ACTIONS) for a in ACTIONS}
        action_filled = {a: 0 for a in ACTIONS}
        rejections["not_unique_optimal"] = 0
        rejections["action_quota_full"] = 0
    seen: set[str] = set()
    records: list[StateRecord] = []
    attempt = 0
    while len(records) < cfg.n_states:
        if attempt >= cfg.max_attempts:
            raise StateBankError(
                f"bank {cfg.name!r}: only {len(records)}/{cfg.n_states} states after {attempt} attempts "
                f"(rejections: {rejections}); relax the constraints or raise max_attempts"
            )
        seed = _attempt_seed(cfg.base_seed, attempt)
        attempt += 1
        state = _sample_candidate(random.Random(seed), cfg)
        if state is None:
            rejections["too_few_open_cells"] += 1
            continue
        try:
            gt = compute_ground_truth(state)
        except UnreachableStateError:
            rejections["unreachable"] += 1
            continue
        d = gt.shortest_distance
        if d < cfg.min_distance or (cfg.max_distance is not None and d > cfg.max_distance):
            rejections["distance_out_of_range"] += 1
            continue
        if len(gt.valid_actions) < cfg.min_branching_factor:
            rejections["branching_too_low"] += 1
            continue
        if cfg.max_branching_factor is not None and len(gt.valid_actions) > cfg.max_branching_factor:
            rejections["branching_too_high"] += 1
            continue
        h = state.state_hash()
        if h in seen:
            rejections["duplicate"] += 1
            continue
        if h in excluded:
            rejections["in_excluded_bank"] += 1
            continue
        if cfg.require_aligned_straight:
            aligned = state.agent[0] == state.goal[0] or state.agent[1] == state.goal[1]
            manhattan = abs(state.agent[0] - state.goal[0]) + abs(state.agent[1] - state.goal[1])
            if not (aligned and gt.shortest_distance == manhattan):  # aligned + no detour = open straight line
                rejections["not_aligned_straight"] += 1
                continue
        if cfg.min_adjacent_walls is not None:
            walls = state.wall_set()
            adj = sum((state.agent[0] + dx, state.agent[1] + dy) in walls for dx, dy in ACTION_DELTAS.values())
            if adj < cfg.min_adjacent_walls:
                rejections["too_few_adjacent_walls"] += 1
                continue
        if action_quota is not None:
            if len(gt.optimal_actions) != 1:
                rejections["not_unique_optimal"] += 1
                continue
            if action_filled[gt.optimal_actions[0]] >= action_quota[gt.optimal_actions[0]]:
                rejections["action_quota_full"] += 1
                continue
        meta = describe_state(state, gt)
        if joint and cfg.balance_unique_direction:
            cls = (meta["difficulty_class"], meta["has_tied_optimal"],
                   None if meta["has_tied_optimal"] else gt.optimal_actions[0])
        elif joint:
            cls = (meta["difficulty_class"], meta["has_tied_optimal"])
        else:
            cls = meta["difficulty_class"]
        if quotas is not None and filled[cls] >= quotas[cls]:
            rejections["stratum_full"] += 1
            continue
        seen.add(h)
        filled[cls] += 1
        if action_quota is not None:
            action_filled[gt.optimal_actions[0]] += 1
        records.append(
            StateRecord(
                state_id=state.state_id(),
                bank_index=len(records),
                state=state,
                state_hash=h,
                ground_truth=gt,
                metadata=meta,
                source={"generator": GENERATOR_ID, "bank": cfg.name, "base_seed": cfg.base_seed,
                        "attempt": attempt - 1, "attempt_seed": seed},
            )
        )
    counts = ({"|".join([k[0], "tied" if k[1] else "unique"] + ([k[2]] if len(k) > 2 and k[2] else [])): v
               for k, v in filled.items()} if joint else filled)
    stats = {"attempts": attempt, "rejections": rejections, "difficulty_class_counts": counts}
    return records, stats


def _records_jsonl(records: list[StateRecord]) -> str:
    return "".join(json.dumps(r.to_json_dict(), sort_keys=True) + "\n" for r in records)


def manifest_path(bank_path: Path) -> Path:
    return bank_path.with_name(bank_path.name.removesuffix(".jsonl") + ".manifest.json")


def build_manifest(cfg: StateBankConfig, records: list[StateRecord], stats: dict[str, Any]) -> dict[str, Any]:
    body = _records_jsonl(records)
    summary_keys = ("shortest_distance", "branching_factor", "n_optimal_actions")
    dists: dict[str, dict[str, int]] = {k: {} for k in summary_keys}
    for r in records:
        for k in summary_keys:
            v = str(r.metadata[k])
            dists[k][v] = dists[k].get(v, 0) + 1
    return {
        "bank_name": cfg.name,
        "generator": GENERATOR_ID,
        "state_schema": STATE_SCHEMA_VERSION,
        "record_schema": BANK_RECORD_SCHEMA,
        "config": cfg.to_dict(),
        "n_states": len(records),
        "jsonl_sha256": hashlib.sha256(body.encode("utf-8")).hexdigest(),
        "generation_stats": stats,
        "distributions": {k: dict(sorted(v.items(), key=lambda kv: int(kv[0]))) for k, v in dists.items()},
        "n_tied_optimal_states": sum(r.metadata["has_tied_optimal"] for r in records),
        "n_greedy_misleading_states": sum(r.metadata["greedy_misleading"] for r in records),
    }


def write_state_bank(
    cfg: StateBankConfig, records: list[StateRecord], stats: dict[str, Any], force: bool = False
) -> tuple[Path, str]:
    """Write bank + manifest. Returns ``(path, status)`` where status is
    ``created``, ``unchanged`` or ``overwritten``. Refuses to replace a
    different existing bank unless ``force``."""
    path = Path(cfg.path)
    body = _records_jsonl(records)
    manifest = json.dumps(build_manifest(cfg, records, stats), indent=2, sort_keys=True) + "\n"
    status = "created"
    if path.exists():
        if path.read_text(encoding="utf-8") == body:
            status = "unchanged"
        elif not force:
            raise StateBankError(
                f"{path} exists with different content; refusing to overwrite (use --force, and note that "
                f"runs referencing the old bank will refuse to resume)"
            )
        else:
            status = "overwritten"
    path.parent.mkdir(parents=True, exist_ok=True)
    if status != "unchanged":
        path.write_text(body, encoding="utf-8")
    manifest_path(path).write_text(manifest, encoding="utf-8")
    return path, status


def load_state_bank(path: str | Path, verify: bool = True) -> tuple[list[StateRecord], dict[str, Any]]:
    path = Path(path)
    if not path.exists():
        raise StateBankError(f"state bank {path} not found; run `generate-states` first")
    body = path.read_text(encoding="utf-8")
    mpath = manifest_path(path)
    if not mpath.exists():
        raise StateBankError(f"manifest {mpath} not found")
    manifest = json.loads(mpath.read_text(encoding="utf-8"))
    if hashlib.sha256(body.encode("utf-8")).hexdigest() != manifest["jsonl_sha256"]:
        raise StateBankError(f"{path} does not match the sha256 in its manifest")
    records = [StateRecord.from_json_dict(json.loads(line), verify=verify) for line in body.splitlines()]
    if [r.bank_index for r in records] != list(range(len(records))):
        raise StateBankError(f"{path}: bank indices are not 0..n-1")
    if len({r.state_id for r in records}) != len(records):
        raise StateBankError(f"{path}: duplicate state ids")
    return records, manifest

