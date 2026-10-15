"""Matched-state and episode metrics for workflow runs (``wf_analysis/v1``). Standard library only.

The estimands are the POC v2 ones, applied to workflow actions:
* exact-action disagreement: same serializer (unbiased over distinct pairs) and cross serializer (all
  pairs of distinct serializers); excess = cross - same, per state, then averaged over states;
* decision-quality disagreement: the same on categories {optimal, suboptimal, dead_end, illegal,
  parse_failure};
* rates by serializer.

CIs are percentile bootstraps over states. The p-value is a one-sided state-stratified permutation test
that shuffles serializer labels within each state.
"""

from __future__ import annotations

import json
import random
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from statistics import mean
from typing import Any


def _same(xs: list[str]) -> float:
    pairs = list(combinations(xs, 2))
    return sum(a != b for a, b in pairs) / len(pairs)


def _cross(groups: list[list[str]]) -> float:
    tot = n = 0
    for g1, g2 in combinations(groups, 2):
        for a in g1:
            for b in g2:
                tot += a != b
                n += 1
    return tot / n


def state_excess(cells: dict[str, list[str]]) -> tuple[float, float, float]:
    groups = [cells[k] for k in sorted(cells)]
    same = mean(_same(g) for g in groups)
    cross = _cross(groups)
    return same, cross, cross - same


def _boot(vals: list[float], rng: random.Random, b: int = 2000) -> list[float]:
    n = len(vals)
    reps = sorted(mean(rng.choice(vals) for _ in range(n)) for _ in range(b))
    return [reps[int(0.025 * (b - 1))], reps[int(0.975 * (b - 1))]]


def excess_analysis(by_state: dict[str, dict[str, list[str]]], seed: int, n_perm: int = 1000, n_boot: int = 2000) -> dict[str, Any]:
    rng = random.Random(seed)
    per = {s: state_excess(c) for s, c in by_state.items()}
    obs = mean(v[2] for v in per.values())
    perm_ge = 0
    for _ in range(n_perm):
        tot = []
        for cells in by_state.values():
            keys = sorted(cells)
            pool = [x for k in keys for x in cells[k]]
            rng.shuffle(pool)
            sizes = [len(cells[k]) for k in keys]
            shuffled, i = {}, 0
            for k, n in zip(keys, sizes):
                shuffled[k] = pool[i:i + n]
                i += n
            tot.append(state_excess(shuffled)[2])
        perm_ge += mean(tot) >= obs - 1e-12
    return {"same": mean(v[0] for v in per.values()), "cross": mean(v[1] for v in per.values()), "excess": obs,
            "excess_ci95": _boot([v[2] for v in per.values()], rng, n_boot),
            "p_one_sided": (perm_ge + 1) / (n_perm + 1), "n_states": len(per)}


def analyze_run(run_dir: str | Path, seed: int = 0, n_perm: int = 1000) -> dict[str, Any]:
    run_dir = Path(run_dir)
    cfg = json.loads((run_dir / "config.json").read_text())["config"]
    k = cfg["samples_per_cell"]
    samples = [json.loads(l) for l in (run_dir / "samples.jsonl").read_text().splitlines()]
    start = defaultdict(dict)
    for r in samples:
        s0, ser, sid = r["pool_key"]
        if s0 == sid and r["index"] < k:
            start[s0].setdefault(ser, {})[r["index"]] = r
    exact = {s: {ser: [c[i]["parsed_action"] or "<parse_failure>" for i in range(k)] for ser, c in d.items()} for s, d in start.items()}
    quality = {s: {ser: [c[i]["category"] for i in range(k)] for ser, c in d.items()} for s, d in start.items()}
    sers = sorted(next(iter(exact.values())))
    rates = {ser: {cat: mean(sum(x == cat for x in quality[s][ser]) / k for s in quality)
                   for cat in ("optimal", "suboptimal", "dead_end", "illegal", "parse_failure")} for ser in sers}
    out: dict[str, Any] = {"n_states": len(exact), "samples_per_cell": k,
                           "exact": excess_analysis(exact, seed, n_perm), "quality": excess_analysis(quality, seed + 1, n_perm),
                           "rates_by_serializer": rates}
    ep_path = run_dir / "episodes.jsonl"
    if ep_path.exists():
        eps = [json.loads(l) for l in ep_path.read_text().splitlines()]
        by = defaultdict(lambda: defaultdict(list))
        for e in eps:
            by[e["serializer"]][e["start_id"]].append(e)
        out["episodes"] = {ser: {"success": mean(mean(x["success"] for x in v) for v in d.values()),
                                 "entered_dead_end": mean(mean(x["entered_dead_end_at"] is not None for x in v) for v in d.values()),
                                 "spl": mean(mean((x["d0"] / max(x["d0"], x["n_steps"])) * x["success"] for x in v) for v in d.values()),
                                 "n_episodes": sum(len(v) for v in d.values())}
                           for ser, d in by.items()}
    return out
