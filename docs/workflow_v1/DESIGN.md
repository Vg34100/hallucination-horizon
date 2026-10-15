# workflow_env v1: a non-gridworld task family for matched-state interface sensitivity

Status: **CPU prototype implemented and tested (2026-10-14).**
* A calibration-only bank exists.
* A bounded real-model feasibility pilot is configured but **not run**. It must wait until the Phi-4
  replication has finished.
* No paper-evaluation bank exists yet.

## 1. Goal

Test whether the POC v2 phenomenon is specific to spatial gridworlds. The phenomenon: certified
information-equivalent observations change an agent's action distribution beyond same-format resampling, and
change its decision quality. The new task family needs different reasoning: dependencies and tool preconditions,
not geometry.

## 2. Candidates considered

| candidate | reasoning required | exact optimal action? | implementation risk | overlap and risks |
|---|---|---|---|---|
| **Permission-aware task-dependency workflow** (chosen) | backward chaining over prerequisites, tool preconditions, a consumable budget, revocation ordering | **yes**: BFS over a small finite state space; ties kept; dead ends identified | low (about 400 lines + tests) | resembles ToolSandbox-style "implicit state dependencies" and STRIPS planning. Neither is used for matched-state interface sensitivity |
| Inventory / order processing | allocation, stock arithmetic | only with a defined cost model; many near-ties | medium | τ-bench-like retail. Domain semantics invite prior-knowledge shortcuts |
| Resource allocation / scheduling | constraint satisfaction, packing | often NP-hard in general; fine for tiny instances, but action order is arbitrary, so ties dominate | medium | single-step decisions are less meaningful (order-free) |
| Simulated booking | slot search, constraints | yes, but usually shallow (one or two decisions) | low | weak multi-step planning |
| Existing tool benchmarks (τ-bench, ToolSandbox, AppWorld) | rich | **no** exact per-step optimal action; LLM user simulators; evaluated by final-state diff | high (port + certification of four formats) | strong benchmark identity, but they do not allow certified matched-state rendering without a rewrite |

**Choice: the permission-aware workflow.** It gives the clearest contribution for the least complexity:

1. The canonical state is a small, fully typed fact set: tasks, prerequisites, required and revoked permissions,
   costs, goal, completed tasks, held permissions, credits.
2. Every action has explicit preconditions and a deterministic effect.
3. Exact ground truth comes from BFS: optimal actions (ties kept), suboptimal-but-recoverable, **dead-end**
   (legal, but the goal becomes unreachable), illegal, and parse failure. This gives a richer decision-quality
   scale than the gridworld.
4. The decisions need non-spatial planning. Typical traps:
   * spending credits on an unneeded permission;
   * running a task that revokes a permission still needed;
   * running independent work before an ordering-critical step.
5. It is a local simulation. No external calls or transactions.

## 3. Specification (implemented)

**Environment.** `src/state_interface/workflow/env.py`:

| item | content |
|---|---|
| state | `WorkflowState` (canonical JSON, SHA-256, id `wf_<hash12>`); 5–7 tasks, 2–3 permissions, costs 1–3, credits 1–6, 1–2 goal tasks |
| `RUN <task>` | legal iff not done, all prerequisites done, and the required permission held. Effect: done, and revoked permissions removed |
| `GRANT <perm>` | legal iff not held and credits ≥ cost. Effect: held; credits −= cost |
| goal | all goal tasks done |

**Ground truth** (`ground_truth`): exact BFS over the reachable state space, giving distances,
`optimal_actions` (successor distance d−1, all ties kept) and `dead_end_actions`.

**Generator** (`generate_bank`):
* deterministic from a seed and model-independent;
* random DAGs over a hidden topological order, so task numbering does not reveal the order;
* rejects unsolvable states, distances outside [3, 7], fewer than 2 legal actions, and states where every legal
  action is optimal;
* stratified 50/50 by whether a legal dead-end action exists;
* excludes listed banks.

**Serializers** (`render.py`, `*@wf1`): natural language, JSON, key-value, predicates.
* Each encodes exactly `observation_facts(state)`: the canonical facts plus the legal-action set, as in the
  frozen POC v2 interface.
* Each has a strict decoder, and certification is mechanical.
* Tests drop every line and apply value, name and action mutations plus added hints. Every mutation is caught.

**Prompt and parser.**
* Prompt `wf_brief_reasoning_final/v1` states the tool semantics once, in a byte-identical wrapper.
* Parser `wf_final_line/v1` is strict: `FINAL: RUN T3` or `FINAL: GRANT P1`, naming an action in the catalogue.
  There is never a fallback.

**Runner** (`run.py`, `wf_runner/v1`). The rollout v1 design:
* per-observation sample pools, refilled 5 at a time on the frozen batched HF path;
* single-step matched data = the first 5 pool samples at each start state;
* memoryless closed-loop episodes with cap 2·d0+4;
* illegal actions and parse failures consume a step;
* dead-end entry is logged;
* content-addressed run ids;
* resume replays stored samples and is identical to an uninterrupted run (tested).

**Metrics** (`metrics.py`): exact and decision-quality excess (POC v2 estimand), with state bootstrap CIs and a
within-state permutation test; rates by serializer; episode success, dead-end entry and SPL.

## 4. Verification (CPU)

* `tests/test_workflow_env.py` (11 tests) covers:
  * legality and effects;
  * hand-checked ground truth including ties, dead ends and an ordering trap;
  * unsolvable, cyclic and invalid states rejected;
  * the bank recomputed and certified;
  * the wrapper byte-identical across formats;
  * every mutation caught;
  * the strict parser;
  * deterministic generation with exclusion;
  * runner resume identity;
  * a deterministic first-legal agent giving exactly zero excess;
  * a positive control, where a predicates-only noise agent is detected with p < 0.01.
* Fake-oracle smoke on all 24 calibration states × 4 formats × 5 samples + 2 episodes per cell runs in 3.6 s. The
  analysis runs end to end. It is not evidence.
* Calibration bank `data/workflow_banks/workflow_calib_v1.jsonl`:
  * 24 states, seed 20261016, read-only;
  * 12 with a dead-end action and 14 with tied optima;
  * d0: 3 → 7 states, 4 → 7, 5 → 5, 6 → 4, 7 → 1;
  * 96/96 renderings certified.

## 5. Real-model feasibility pilot (prepared, not run)

**Config.** `configs/workflow_v1/workflow_pilot_qwen14b.json`.
* Frozen POC v2 model and decoding: Qwen2.5-14B NF4, T 0.7, 1024 tokens, batched sampler.
* The first 8 calibration states × 4 formats × 5 single-step samples, plus 1 closed-loop episode per cell.

**Cost estimate.** About 160 single-step generations plus about 32 episodes × ~6 decisions. Because pools are
shared, that is about 60–80 batches of 5, or **about 35–50 GPU minutes**.

```bash
PYTHONPATH=src $HFPY -m state_interface.workflow.cli run --config configs/workflow_v1/workflow_pilot_qwen14b.json --provider hf --yes
python -m state_interface.workflow.cli analyze --run results/workflow_v1/pilot/<run>
```

**What the pilot can and cannot show.** It checks whether a 14B model is *competent enough* for an estimand to be
interpretable:
* optimal rate clearly above a uniform-legal policy;
* parse failures ≤ 10%;
* plausible output lengths.

It is calibration-only. Its states may never become paper evaluation data, and its excess estimate (8 states) is
not evidence.

**Before any paper experiment:**
1. Freeze a competence gate for this domain (analogue of `final_competence_gate/v1`) *before* seeing pilot
   outcomes on a fresh gate bank.
2. Generate a fresh evaluation bank that excludes `workflow_calib_v1`.
3. Write the spec and launch manifest.

## 6. Known limitations and risks

* **Exposing the legal-action set** (to mirror POC v2) moves part of the precondition reasoning into the
  observation. A no-legal-list variant is a natural ablation, but it changes the estimand.
* **Task and permission names are abstract** (T1, P1). This avoids world-knowledge shortcuts but is less
  realistic. Named domains (e.g. "deploy", "approve") could be a second, certified renaming layer.
* **NL is not calibrated on this domain at all.** This removes the NL-calibration confound present in the
  gridworld, which is good, but nothing guarantees comparable competence across formats.
* **Small state spaces.** Exact BFS is cheap, but horizons are 3–7 steps.
