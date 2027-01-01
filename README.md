# Matched-State Observation-Interface Sensitivity (POC)

**Research question.** Holding latent environment state, task, available
actions, action semantics, and decision-relevant information fixed, how much
can an *information-equivalent* observation serialization change an LLM
agent's action distribution?

The POC freezes a fully observable gridworld decision state and renders it
through four mechanically certified-equivalent serializers. It queries the
same local model repeatedly at that frozen state and compares
**cross-serializer** action variation against ordinary **same-serializer
resampling** variation. The scientific and engineering contract is in
[`AGENTS.md`](AGENTS.md).

> Status (2026-10-15): POC v2 and rollout v1 are complete.
> * **Phi-4 replication: NOT replicated.** Excess +0.004 [−0.002, 0.011], against Qwen +0.061.
> * **Workflow `wf2` pilot: FAIL** (parse failures and truncation; competence fine).
> * **Mechanism pilot: NO-GO** (one cell over the parse-failure limit).
> * No main follow-up experiment has been run.
> * See `docs/research_phase3/PROGRESS_REPORT_2026-10-15.md`.
>
> Earlier status (2026-10-14): Phase 3 (Phi-4 replication, workflow domain, mechanism experiment) in progress.
>
> Earlier status (2026-10-13): POC v2 (Qwen2.5-14B-Instruct, 4,000 generations) is complete. The results
> are in `reports/poc_v2/RESULTS_REPORT.md`: they support the hypothesis for this one model and
> environment only. The closed-loop rollout experiment (rollout v1) is frozen and approved for launch
> (2026-10-13; full 40-state run, no interim look); see `docs/rollout_v1/`.

## Setup

Python 3.11+ is required. The core package uses only the standard library
and `pytest` is the only dev dependency, so the test suite never needs
torch, transformers, Ollama, a model download or a GPU.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e '.[dev]'
python -m pytest
```

**Project environment (tests + real inference).** Since 2026-12-27 the repo has
its own venv, pinned to the exact package versions POC v2 ran with
(`docs/poc_v2/environment_hf.txt`; POC v2 itself ran in the shared
`~/dev/vidi/multi-modality/.venv`, which has since been changed):

```bash
uv venv .venv --python 3.14
uv pip install --python .venv/bin/python --index-strategy unsafe-best-match \
    -r requirements-hf.lock.txt -e .
HFPY=.venv/bin/python
$HFPY -m state_interface.cli check-models --config configs/state_interface_hf_smoke.json --provider hf
```

Any other environment with torch, transformers, accelerate and bitsandbytes also
works with `PYTHONPATH=src`, but results are only comparable to POC v2 if the
versions match.

All commands run from the repository root.

## Workflow

```bash
# 1. Generate the deterministic, model-independent state banks (committed under data/state_banks/)
python -m state_interface.cli generate-states --config configs/state_interface_smoke.json
python -m state_interface.cli generate-states --config configs/state_interface_poc.json

# 2. Re-verify ground truth + serializer equivalence (800/800 round trips for the POC bank)
python -m state_interface.cli validate --config configs/state_interface_poc.json

# 3. Inspect exactly what a model will see for one state
python -m state_interface.cli render --config configs/state_interface_smoke.json --index 0

# 4. Fake-provider smoke run: pipeline check only, NOT evidence
python -m state_interface.cli run --config configs/state_interface_smoke.json --provider fake

# 5. Preflight the configured HF models (resolves config + tokenizer; loads no weights, downloads nothing)
PYTHONPATH=src $HFPY -m state_interface.cli check-models --config configs/state_interface_poc.json --provider hf

# 6. Tiny real HF smoke: 5 states x 4 serializers x 2 samples = 40 generations
PYTHONPATH=src $HFPY -m state_interface.cli run --config configs/state_interface_hf_smoke.json --provider hf

# 7. Full POC: 200 states x 4 serializers x 5 samples x 2 models = 8,000 generations
PYTHONPATH=src $HFPY -m state_interface.cli run --config configs/state_interface_poc.json --provider hf --yes

# 8. Analysis (any run directory printed by `run`; no torch needed)
python -m state_interface.cli analyze --run results/state_interface/<run_id>
```

Staged real runs (Llama-3.1-8B-Instruct pinned to `0e9e39f2…`, NF4 + bf16 compute):

```bash
PYTHONPATH=src $HFPY -m state_interface.cli run --config configs/state_interface_instruct_smoke.json --provider hf        # 40 generations
PYTHONPATH=src $HFPY -m state_interface.cli run --config configs/state_interface_llama_pilot.json --provider hf --yes    # 1,000 generations
# configs/state_interface_qwen_pilot.json: same design for Qwen2.5-7B-Instruct (download + pin revision first)
```

The pilots use `state_subset`, a deterministic stratified subset of the POC
bank. It allocates states proportionally (largest remainder) over
`difficulty_class` × `has_tied_optimal` × `branching_3plus`, and takes bank
order within each stratum. It uses no RNG and no model outputs. The pilot's
model id, seed and settings equal the POC's, so each pilot cell has the same
generation seed as the matching POC cell.

`--provider` is required: `fake` uses `fake_models`, while `hf` and `ollama`
use the config's `models` entries for that backend. A config can therefore
list Hugging Face and Ollama alternatives side by side.

> **Warning:** the full POC makes 8,000 local LLM generations and can take
> substantial GPU time. `run` refuses to start more than 400 real-model calls
> without `--yes`. Use `--limit-states N` to run in stages; re-running the same
> command resumes.

### Hugging Face model settings

Each `huggingface` entry in `models` takes:

* **`model`:** a hub repo id (resolved from the local HF cache) or a local
  model/checkpoint directory.
* **`hf`:** load settings, all part of the run identity:
  * `revision` (pin a commit) and `tokenizer` (defaults to `model`);
  * `dtype`: `bfloat16` / `float16` / `float32` / `auto`;
  * `quantization`: `null` / `bnb_4bit` / `bnb_8bit`, with
    `bnb_4bit_quant_type`, `bnb_4bit_compute_dtype` and
    `bnb_4bit_use_double_quant`;
  * `device_map` (default `cuda`, so a model that doesn't fit fails rather
    than silently offloading to CPU) and `attn_implementation`;
  * `chat_template`: `require` (default) / `auto` / `never`, plus
    `chat_template_kwargs`;
  * `local_files_only` (default **true**: nothing is ever downloaded
    implicitly) and `trust_remote_code`.

Neither Llama-3.1-8B (~16 GB) nor Qwen2.5-7B (~15 GB) fits in 16 GB VRAM in
bf16. The POC config therefore uses the same 4-bit NF4 setting (bf16 compute)
for both models. NF4 is a quantized model, not the bf16 reference, and should
be reported as such.

**Model availability on this machine.** Only the **base**
`meta-llama/Llama-3.1-8B` (snapshot `d04e592b…`) is cached locally. It has no
chat template and is not instruction-tuned. `configs/state_interface_hf_smoke.json`
uses it with `chat_template: "never"` as a pipeline smoke test only. The POC
needs instruct models (`meta-llama/Llama-3.1-8B-Instruct` and
`Qwen/Qwen2.5-7B-Instruct` in the config), which must be downloaded
deliberately, e.g. `hf download meta-llama/Llama-3.1-8B-Instruct` (gated: needs
accepted license). Alternatively, point `model` at a local instruct checkpoint
directory.

### Ollama (optional)

The Ollama provider is kept and still works, but it is optional and not
installed here. Use `--provider ollama` with the `*-ollama` entries in the
configs. `ollama-models --config …` lists installed tags, and
`--ollama-url http://HOST:11434` overrides the endpoint (transport only, not
part of the run identity).

## POC v2: frozen paper experiment (completed 2026-10-08; see reports/poc_v2/)

Calibration is closed. Qwen2.5-14B-Instruct passed `final_competence_gate/v1`
with both the sequential path and the exact batched path. The frozen interface:

| component | value |
|---|---|
| serializers | `natural_language@v2`, `json@v2`, `key_value@v2`, `predicates@v2` (`renderers/frozen_v2.py`) |
| exposed facts (identical in all four) | grid size; y-up convention (origin south-west, x east, y north); N/S/E/W deltas; agent, goal, all walls; exact legal-action set |
| prompt / parser | `brief_reasoning_final/v1` / `final_line/v1` (strict `FINAL: X`, no fallback) |
| model | `Qwen/Qwen2.5-14B-Instruct` @ `cf98f3b3…`, bnb 4-bit NF4, bf16 compute, double quant |
| sampling | temperature 0.7, top-p 0.95, no top-k, max 1024 new tokens |
| sampler | `per_row_seeded_batch/v2`, batch size 5 |
| bank | `data/state_banks/poc_v2.jsonl` (200 states, seed 20261007, read-only; see `poc_v2.provenance.json`) |

v1 serializers are untouched: a bare id means v1, and `id@v2` selects v2.
`natural_language@v2` is byte-identical to the calibrated
`natural_language_yup_legal@v1`. All four v2 serializers decode to the same
canonical facts plus legal-action facts (`tests/test_poc_v2_serializers.py`).

```bash
# infrastructure smoke on consumed calibration states (not paper data)
PYTHONPATH=src $HFPY -m state_interface.cli run --config configs/poc_v2/poc_v2_smoke.json --provider hf
# the real experiment: 200 x 4 x 5 = 4000 generations (~6-7 h on one RTX 5080); resumable
PYTHONPATH=src $HFPY -m state_interface.cli run --config configs/poc_v2/poc_v2_qwen14b.json --provider hf --yes
python -m state_interface.cli analyze --run results/state_interface/poc_v2/<run_id>
```

### Methodological notes (fixed before any POC v2 output)

**Seeds.** For each cell (model × state × serializer × sample) the seed is
`sha256("{seed}|{model_id}|{state_id}|{serializer_id}|{sample_index}")`,
truncated to 31 bits. Every cell gets a distinct seed, so seeds differ across
serializers and across samples (all 4,000 POC seeds are distinct). Seeds are
computed per cell before batching and are unchanged by batching or by
resuming a run.

*Why independent seeds.* With seeds shared across serializers (common random
numbers), same-index cross-serializer pairs would sample with coupled
token-level random streams. Whether and how much that coupling moves
cross-serializer disagreement depends on how similar the per-step token
distributions are under different prompts. It is not a universal bias, but it
is hard to interpret. Independent seeds avoid it. With independent draws,
same-serializer disagreement (distinct pairs) and cross-serializer
disagreement are unbiased, and the expected excess is exactly
`(1/12) · Σ_{a<b} ||p_a − p_b||²` over the four serializers' output
distributions (`tests/test_statistical_audit.py`).

**Batching and independence.** Each sample's tokens depend only on its own
seed. Rows have their own generators, the batch size is fixed at 5, and on
the GPU a row's next-token distribution was bit-identical with different
companion rows. The analysis therefore treats the five samples of a cell as
independent draws.

**What equivalence certification guarantees.** Mechanical certification
proves that each rendering decodes to exactly the same canonical facts plus
the same legal-action set. It does **not** guarantee that the model
comprehends the four formats equally; measuring that difference is the point
of the experiment.

**Evaluation-bank design.** `poc_v2` deliberately oversamples detour states
(35%) and tied-optimal states (25%), against 30% and 10% in the competence
gate bank, so that the detour and tied subsets have enough states. It also
balances the unique-optimal states across N/S/E/W. Aggregate estimates are
unweighted means over this designed bank of states, not over a natural
distribution of grid states. Subset results (unique-optimal, tied,
direct/detour) are reported separately.

**Primary vs supplementary.** The primary estimand is unchanged: the mean
over states of (cross − same) exact-action disagreement, counting parse
failures as their own outcome category. Its CIs are state-clustered
bootstraps, and its p-value is a state-stratified permutation test. Decision-quality disagreement, optimal-action
retention, JS, rates by serializer and the subsets are retained as
pre-specified. Supplementary diagnostics are specified before any POC v2
result and labelled as such in every report (analysis v4):
* parse failures, lenient-recoverable parse failures and token-limit
  truncations by serializer;
* input and output token counts by serializer;
* exact-action disagreement among well-formed outputs only (parse failures
  dropped), shown alongside the primary all-record analysis, so that
  formatting failures cannot drive the interpretation;
* the state-level distribution of the per-state excess (quantiles and the
  shares of positive, zero and negative states) next to the aggregate mean;
* decision-quality disagreement and the unique-optimal and tied-optimal
  subsets (as already pre-specified).

## Rollout v1: closed-loop full-episode experiment (frozen; launch approved 2026-10-13)

Spec: [`docs/rollout_v1/EXPERIMENT_SPEC.md`](docs/rollout_v1/EXPERIMENT_SPEC.md). Agents start from
40 fresh start states (`data/state_banks/rollout_v1.jsonl`, no overlap with any earlier bank) and act
in closed loop with the frozen POC v2 interface:
* each step is a fresh single-turn observation of the current state, with no history;
* illegal moves and parse failures consume a step without moving;
* goal = success; the step cap is 2·d0+4.

Decisions come from per-observation sample pools, refilled 5 at a time on the exact POC v2 decoding
path. Code is in `src/state_interface/rollouts/` (engine, runner, stats, analysis); tests are in
`tests/test_rollouts.py`.

```bash
# fake-provider pipeline check (not evidence)
python -m state_interface.cli rollout-run --config configs/rollout_v1/rollout_v1_smoke.json --provider fake
# bounded real-model infrastructure smoke on one consumed calibration state (~5 min GPU; not paper data)
PYTHONPATH=src $HFPY -m state_interface.cli rollout-run --config configs/rollout_v1/rollout_v1_smoke.json --provider hf
# THE EXPERIMENT: 40 x 4 x 2 = 320 episodes, ~6.5-8.5 h GPU; resumable (re-run the same command).
# Launched as one full session (no interim look; see docs/rollout_v1/launch_manifest.json).
PYTHONPATH=src $HFPY -u -m state_interface.cli rollout-run --config configs/rollout_v1/rollout_v1_qwen14b.json --provider hf --yes
# analysis, written outside the raw run
python -m state_interface.cli rollout-analyze --run results/state_interface/rollout_v1/<run_id> --out results/state_interface/rollout_v1_analysis/<run_id>
```

> **Warning:** the rollout run occupies the GPU for most of a working day. `rollout-run` refuses a
> real-model run without `--yes`.

## Phase 3 (2026-10-14): independent model, non-gridworld domain, mechanism

Session summary and status: `docs/research_phase3/SESSION_SUMMARY.md`.

* **Phi-4 replication of POC v2.**
  * Spec: `docs/phi4_replication/EXPERIMENT_SPEC.md`.
  * Configs: `configs/phi4/`. They differ from the frozen Qwen configs only in the model entry
    (`tests/test_phi4_replication.py`).
  * Competence gate: the unchanged `final_competence_gate/v1`, on the fresh calibration bank
    `final_competence_v3`.
  ```bash
  PYTHONPATH=src $HFPY -m state_interface.cli run --config configs/phi4/poc_v2_phi4.json --provider hf --yes   # 4,000 generations, ~6 h
  python reports/phi4_replication/cross_model.py --qwen <qwen run> --phi4 <phi4 run> --out reports/phi4_replication/cross_model.json
  ```
* **Non-gridworld domain** (`workflow_env/v1`): a permission-aware task-dependency tool simulation.
  * Code: `src/state_interface/workflow/`.
  * Design: `docs/workflow_v1/DESIGN.md`.
  * Calibration-only bank: `data/workflow_banks/`.
  ```bash
  python -m state_interface.workflow.cli validate --config configs/workflow_v1/workflow_fake_smoke.json
  python -m state_interface.workflow.cli run --config configs/workflow_v1/workflow_fake_smoke.json --provider fake   # pipeline check
  PYTHONPATH=src $HFPY -m state_interface.workflow.cli run --config configs/workflow_v1/workflow_pilot_qwen14b.json --provider hf --yes  # feasibility pilot
  ```
* **Workflow interface `wf2`** (audit fix: exact action labels in every format; headroom criteria). Design:
  `docs/workflow_v1/DESIGN_v2_AMENDMENT.md`. Calibration bank: `data/workflow_banks/workflow_calib_v2.jsonl`.
  ```bash
  python -m state_interface.workflow.cli feasibility --config configs/workflow_v2/workflow_calib_v2_fake_smoke.json   # F1-F5
  PYTHONPATH=src $HFPY -m state_interface.workflow.cli run --config configs/workflow_v2/workflow_pilot_v2_qwen14b.json --provider hf --yes  # pilot: ran 2026-10-15, FAIL (docs/workflow_v1/PILOT_RESULTS.md)
  python -m state_interface.workflow.cli pilot-check --run <run> --bank data/workflow_banks/workflow_calib_v2.jsonl                   # P1-P4
  ```
* **Mechanism v1** (axis labelling × sign convention × format; frozen before data).
  * Spec: `docs/mechanism_v1/EXPERIMENT_SPEC.md`.
  * Serializers: `*@mech1`.
  * Analysis: `src/state_interface/analysis/mechanism.py`.
  ```bash
  PYTHONPATH=src $HFPY -m state_interface.cli run --config configs/mechanism_v1/mechanism_pilot_qwen14b.json --provider hf --yes  # 320 gens, pilot: ran 2026-10-15, NO-GO (docs/mechanism_v1/PILOT_RESULTS.md)
  PYTHONPATH=src $HFPY -m state_interface.cli run --config configs/mechanism_v1/mechanism_v1_qwen14b.json --provider hf --yes     # 1,920 gens, main: NOT run (blocked by pilot go rule)
  ```
* **Exploratory offline analysis** (format ensembling): plan in `docs/research_phase3/OFFLINE_MITIGATION_PLAN.md`;
  script in `reports/phase3_offline/mitigation.py`.

## Placebo v1: gridworld negative control for POC v2 (run 2026-12-27; results in `reports/placebo_v1/RESULTS.md`)

POC v2's +0.061 has no placebo floor. `json_keyorder@v2` is `json@v2` with the JSON keys reordered, which is
semantically null and certified on all 200 POC v2 states. Spec: `docs/placebo_v1/SPEC.md`.

* **Step 1: environment reproduction check.** 100 generations, about 10 min. It reruns `json@v2` on 20 states and
  compares the output token by token with the frozen POC v2 rows. It is needed because the shared inference
  environment was changed on 2026-12-10.
* **Step 2.** On PASS, run 2a: `json_keyorder@v2` only (1,000 generations, about 1.6 h). On FAIL, run 2b: both
  members of the pair, fresh (2,000 generations, about 3.2 h).

Each step needs approval. The GPU runs, in order:

```bash
tmux new -d -s placebo "bash reports/placebo_v1/launch.sh repro ~/pilot_logs/placebo_repro_$(date +%Y%m%d_%H%M%S).log"
PYTHONPATH=src python reports/placebo_v1/repro_check.py --repro results/state_interface/placebo_v1/si_placebo_v1_repro_qwen14b-hf-764a0fcaf7 \
    --frozen results/state_interface/poc_v2/si_poc_v2_qwen14b-hf-db1b8c434b --out reports/placebo_v1/repro_check.json
tmux new -d -s placebo "bash reports/placebo_v1/launch.sh 2a ~/pilot_logs/placebo_2a_$(date +%Y%m%d_%H%M%S).log"   # or 2b, as step 1 decides
PYTHONPATH=src python reports/placebo_v1/analysis.py --poc results/state_interface/poc_v2/si_poc_v2_qwen14b-hf-db1b8c434b \
    --placebo results/state_interface/placebo_v1/<run id> --json-source frozen --out reports/placebo_v1/analysis_frozen.json   # fresh for 2b
```

## Single-swap study v1 (run 2026-12-31 to 2027-01-01; results in `reports/swap_v1/RESULTS.md`)

Order study v1 (`reports/order_v1/RESULTS.md`) found that reversing four inner key orders of `json@v2` at once
(`grid`, `origin`, `axes`, action deltas) costs about 14 points of optimal-action rate. This study tests each swap
alone on luso: `docs/swap_v1/SPEC.md` (pre-registration), `src/state_interface/renderers/swap_v1.py`,
`configs/swap_v1/`, `reports/swap_v1/{launch.sh,repro_check.py,analysis.py}`. Step 1 (100 generations) checks that
luso still reproduces the order v1 stage A rows; on PASS step 2a runs only the 4 swap arms (4,000 generations, about
12 h), on FAIL step 2b reruns all 6 arms (6,000, about 18 h).

## Running on luso (shared lab GPU server)

Since 2026-12-29 GPU studies can run on luso (RTX 3090 Ti, 24 GB) instead of the local 5080. Reach it with
`ucd-ssh` (UC Davis VPN). Big files never go in the NFS home, which is shared and nearly full:

* `/mnt/scratch/nvme/prodriguezqu/` (private, mode 700) is a **working copy only**. Scratch is not backed up.
  It holds `env.sh` (source it first: HF cache, uv cache, Python installs and gpu-queue state), `hf/`, `uv-cache/`,
  and `spatial_failure/` (this repo, synced with rsync, with its own `.venv` built from `requirements-hf.lock.txt`).
* Copy results back to the PC after every run. The PC and GitHub stay the source of truth.
* luso is shared with other users and with another of the user's projects. Before any job, check `nvidia-smi`, and
  start every job through `gpu-queue` (installed in `~/.local/bin` there):
  `tmux new -d -s <name> "source /mnt/scratch/nvme/prodriguezqu/env.sh; cd $SCRATCH/spatial_failure; gpu-queue run <name> --need-gb 13 -- bash reports/order_v1/launch.sh <step> <log>"`
* Rows from luso are never mixed with rows from the 5080: a different GPU gives different tokens.

## Calibration protocol (competence diagnosis; NOT paper-evaluation data)

`configs/calibration/calib_{current,reasoning,ascii,explicit_valid}.json` run
Qwen2.5-7B-Instruct on `data/state_banks/calibration_v1.jsonl`. This is a
40-state bank that is smaller and sparser than the POC bank, mostly
unique-optimal, has 2–3 legal moves per state, and is guaranteed not to
overlap the tiny, smoke or POC banks. Each condition uses one serializer and
5 samples, and each intervention is separately versioned:

| condition | serializer | template | parser | max tokens |
|---|---|---|---|---|
| CURRENT | `natural_language@v1` | `minimal_action_only/v1` | `strict_exact_label/v1` | 16 |
| REASONING | `natural_language@v1` | `brief_reasoning_final/v1` | `final_line/v1` | 1024 |
| ASCII | `ascii_grid@v1` (calibration-only, certified) | `brief_reasoning_final/v1` | `final_line/v1` | 1024 |
| EXPLICIT_VALID | `natural_language@v1` | `brief_reasoning_final_valid_actions/v1` (adds derived legal-move line) | `final_line/v1` | 1024 |

```bash
for c in current reasoning ascii explicit_valid; do
  PYTHONPATH=src $HFPY -m state_interface.cli run --config configs/calibration/calib_$c.json --provider hf
  python -m state_interface.cli analyze --run results/state_interface/calibration/si_calib_$c-hf-<hash>
done
python -m state_interface.cli calibration-report --current … --reasoning … --ascii … --explicit-valid … \
    --out results/state_interface/calibration/calibration_report.md
```

The calibration competence criterion and decision rule are documented in
`src/state_interface/analysis/calibration.py` and in each report. The
criterion does not require beating uniform-valid. Exact sample prompts (the
experiment prompt plus the chat-templated model input) are saved in
`docs/calibration_prompts/`.

## Capability decomposition (CALIBRATION ONLY; NOT paper-evaluation data)

`configs/capability/{direction,legal,planning}_{current_xy,row_column,y_up}.json`
use Qwen2.5-7B-Instruct with reasoning and a strict final line. Each uses one
of three fresh banks that don't overlap each other or any earlier bank:

* `direction_v1`: 40 aligned states with an open straight path to the
  goal, so the first move is unambiguous; 10 each for N, S, E and W.
* `legality_v1`: 40 states with at least one wall next to the agent.
* `planning_v2`: 40 easy mazes.

Coordinate interfaces (calibration-only serializers, each certified by
mapping back to the canonical frame):

| interface | serializer | convention |
|---|---|---|
| CURRENT_XY | `natural_language@v1` | (x, y), origin north-west, y increases south |
| ROW_COLUMN | `natural_language_rowcol@v1` | "row r, column c", row 0 at the top, column 0 at the left |
| Y_UP | `natural_language_yup@v1` | (x, y), origin south-west, y increases north (y′ = H − 1 − y) |

The legal-move diagnostic uses template `legal_moves_reasoning/v1`, parser
`legal_set_final_line/v1` and `"task": "legal_moves"`, and is scored with
exact-set accuracy, precision/recall and per-direction accuracy. The
pre-specified pass rules and the gating for each diagnostic are documented in
`src/state_interface/analysis/capability.py`.

```bash
python -m state_interface.cli capability-report \
  --direction CURRENT_XY=<run> ROW_COLUMN=<run> Y_UP=<run> \
  --legal CURRENT_XY=<run> <BEST>=<run> [--planning <run>] \
  --out results/state_interface/capability/capability_report.md
```

Exact sample prompts are saved in `docs/capability_prompts/`.

## Final competence gate (CALIBRATION ONLY; NOT paper-evaluation data)

The candidate frozen interface was tested before freezing:
- serializer `natural_language_yup_legal@v1` (calibration-only): y-up natural
  language plus a certified legal-action sentence;
- template `brief_reasoning_final/v1` and parser `final_line/v1`;
- Qwen2.5-7B-Instruct on the fresh 40-state bank `final_competence_v1`.

The gate was saved before the bank or any output existed, with its SHA-256
recorded. It is `configs/final_competence/gate_v1.json`.

```bash
PYTHONPATH=src $HFPY -m state_interface.cli run --config configs/final_competence/final_competence.json --provider hf
python -m state_interface.cli analyze --run results/state_interface/final_competence/<run>
python -m state_interface.cli final-gate --run results/state_interface/final_competence/<run>
```

`final-gate` exits with status 3 when the gate fails. The protocol is frozen
only if this gate passes.

## Batched inference (`hf.sampler: "per_row_seeded_batch/v2"`)

Opt-in for Hugging Face models: `"hf": {"sampler": "per_row_seeded_batch/v2", "batch_size": 5}`.
It is recorded in the run identity, so batched and sequential runs never mix.

* **Grouping:** the repeated samples of one (state, serializer) cell are
  decoded together.
* **Seeding:** each row is sampled with its own `torch.Generator`, seeded
  with that sample's own per-cell seed.
* **Sampling math:** the logits processors are exactly those transformers
  builds for `generate()`.
* **Batch size:** fixed. Finished rows stay in the batch, and partial groups
  are padded with discarded rows, because on GPU 4-bit kernels the
  next-token distribution depends on the batch size (but not on the other
  rows' contents).

Verification:
* `tests/test_batched_sampler_torch.py` checks the logic on a tiny local
  model (run with `PYTHONPATH=src $HFPY tests/test_batched_sampler_torch.py`).
* `python -m state_interface.benchmarks.batching` checks on the real GPU
  model: batch-size-1 exactness against `generate()`, determinism,
  group-size invariance, row independence and speed.
* `python -m state_interface.benchmarks.batch_numerics` measures how much
  batch-1 and batch-N distributions differ under teacher forcing.

Batched samples are valid seeded samples, but they are not bit-identical to
sequential `generate()` samples for the same seed. Use one sampler for an
entire experiment.

## What is measured

| quantity | definition |
|---|---|
| parse-failure rate | strict parser rejects the output (see below) |
| invalid-action rate | parsed action moves into a wall or off the grid |
| optimal-action rate | parsed action is in the exact optimal set |
| same-serializer disagreement | P(two samples of one serializer differ), unbiased over distinct pairs |
| cross-serializer disagreement | P(samples from two different serializers differ), mean over pairs |
| **excess representation sensitivity** | cross − same. Its expectation is 0 when all serializers induce the same distribution |
| quality disagreement | the same three quantities on {optimal, valid-suboptimal, invalid, parse-failure} |
| pairwise matrix | per serializer pair (diagonal = same-serializer) |
| optimal-action retention | P(draw under another serializer optimal \| this draw optimal), vs. the same-serializer analogue |
| optimality spread | per-state max − min optimal rate across serializers |
| Jensen–Shannon | mean pairwise JS of empirical action distributions (≥ `min_samples_for_js` per serializer), vs. permutation null |

**Competence check (analysis v3).** Every report starts with state-blind
baselines: each constant action, uniform over the four labels, a
*marginal-matched* policy that samples the model's own pooled action
frequencies regardless of state, and uniform over valid actions. Strictly,
uniform-valid is wall-aware random, not fully state-blind. The report also
gives P(choose a | a optimal / valid-suboptimal / invalid).

The pre-specified gate: a model shows *state-dependent competence* iff
* the paired, state-clustered CI of (model − baseline) optimal rate is
  above 0 for every baseline; and
* some action is chosen more often when optimal than when invalid.

If the gate fails, the report warns that the sensitivity metrics describe
variation around a policy that doesn't demonstrably use the state. Baselines
are reporting only; they never filter runs.

`python -m state_interface.cli compare --runs RUN_A RUN_B [--out file.md]`
builds a side-by-side table from saved analyses.

Exact-action disagreement and quality disagreement are reported separately.
Two serializers that split a tie between equally optimal actions show exact
disagreement but zero quality disagreement.

**Uncertainty.** The state is the unit. Every aggregate is a mean (or ratio)
over states, and CIs are percentile bootstraps that resample states. A
state-stratified permutation test, which shuffles serializer labels within
each state, gives a one-sided p-value for excess > 0 and for JS above its
null. Both tests use the same permutations and are highly correlated, so they
are not independent evidence. Breakdowns by tie status, detour and
greedy-misleading states are labelled *exploratory*.

## Design decisions

* **Canonical state** (`state.py`): width, height, agent, goal and a complete
  wall set. The fixed conventions are `(x, y)` with origin north-west, x
  increasing east, y increasing south, and N/S/E/W = (0,−1)/(0,1)/(1,0)/(−1,0),
  the same as the legacy code. States have a stable canonical JSON, a SHA-256
  hash and an id (`gs_<hash12>`).
* **Ground truth** (`optimal_actions.py`): BFS from the goal. An action is
  optimal iff it is valid and its successor has distance `d − 1`, and all ties
  are kept. Unreachable and terminal states raise.
* **Serializers** (`renderers/`): `natural_language@v1`, `json@v1`,
  `key_value@v1`, `predicates@v1`. Each encodes grid size, position format,
  origin, axis directions, the four action deltas, agent, goal and every wall
  (row-major). Nothing else is encoded: no counts, distances or hints.
* **Equivalence certification** (`verification.py`): each serializer has a
  strict decoder back to a canonical fact set. A rendering passes only if the
  decoded facts equal `state.canonical_facts()` exactly. Unknown lines,
  duplicate facts and contradictory direction words are rejected. Tests apply
  dozens of mutations (omitted wall, changed agent, flipped axis, added hint,
  …) and require every one to be caught. No LLM judge is involved.
* **Prompt** (`prompts.py`, `minimal_action_only/v1`): one fixed wrapper
  around the state block. It asks for exactly one action label with no
  reasoning, and lists the actions in the fixed order N, S, E, W. Tests check
  the wrapper is byte-identical across serializers.
* **State bank** (`state_bank.py`): seeded random walls, never model
  trajectories. Unreachable, duplicate and out-of-range states are rejected.
  POC settings: grids 5×5 to 8×8, wall density 0.15/0.25/0.35, distance ≥ 2,
  ≥ 2 valid actions, stratified 50% direct / 50% detour (shortest path longer
  than Manhattan). Each bank is written with a manifest (config, sha256,
  rejection counts, distributions) and is byte-reproducible.
* **Strict parser** (`parsing.py`, `strict_exact_label/v1`): the stripped
  output must be exactly `N`, `S`, `E` or `W`. Anything else is a recorded
  parse failure. **There is no fallback move.** A lenient parse (`"N."`,
  `"**N**"`, `"north"`) is recorded as a diagnostic field only.
* **Providers** (`models/`):
  * **`HuggingFaceProvider`** (preferred). It uses `AutoTokenizer` +
    `AutoModelForCausalLM` directly (no `pipeline()`), imported lazily.
    `check-models` checks config and tokenizer without loading weights.
    Weights load once per run, and each model is unloaded before the next
    loads.
    * *Prompt:* the experiment prompt is sent as one user message through the
      tokenizer's chat template, mirroring Ollama `/api/chat`.
    * *Sampling:* temperature, top-p and max new tokens are set explicitly,
      with `do_sample` when temperature > 0. Unset `top_k` means no top-k
      truncation. A per-generation seed goes to `transformers.set_seed`.
    * *Model-card defaults:* transformers 5 fills any unset field from the
      model card's `generation_config` (e.g. Qwen's `repetition_penalty`).
      Every sampling field is therefore set explicitly, and the model's
      generation config is replaced. The ignored defaults are recorded as
      `model_card_generation_defaults_not_applied`.
    * *Decoding:* only new tokens are decoded, and their ids are stored too.
      There is no constrained decoding.
    * *Metadata:* requested model and revision, resolved snapshot, config
      commit and hash, tokenizer identity and chat-template hash, dtype,
      quantization config, device map, GPU, CUDA, torch, transformers,
      accelerate and bitsandbytes versions, and effective generation
      kwargs. These are written to `sessions.jsonl`. Each record carries a
      `load_fingerprint`, the model-input hash, token counts and the stop
      reason.
  * **`OllamaProvider`** (optional) uses `/api/chat`. Transport retries are
    logged per attempt and never change settings.
  * **`FakeProvider`** (constant / uniform / oracle with per-serializer
    noise) exists for tests.
* **Evaluator** (`evaluators/matched_state.py`): loops over model × state ×
  serializer × sample without ever advancing the environment. The run id is
  content-addressed (a hash of bank checksum, serializer versions, template,
  parser, models, sampling settings, samples and seed), so re-running resumes,
  and a changed config can't append to an old run. Before any call it
  re-verifies equivalence for every state and runs provider preflight (Ollama
  reachable, model installed, digest recorded).

## Output layout

```
results/state_interface/<run_id>/
  config.json          # identity + hash, bank manifest, transport & analysis settings
  states.jsonl         # snapshot of the frozen states used (with ground truth)
  prompts.jsonl        # every exact prompt, keyed by prompt_hash
  generations.jsonl    # one record per generation (append-only)
  sessions.jsonl       # one line per invocation: git commit/dirty, python, platform, preflight
  analysis/            # summary.json, report.md, state_level.csv, cell_level.csv,
                       # pairwise.csv, action_distributions.jsonl
```

Fields in each `generations.jsonl` record:

* **Identifiers:** `run_id`, `state_id`, `bank_index`, `canonical_state_hash`,
  `serializer_id`, `serializer_version`, `prompt_template_id`, `prompt_hash`.
* **Model and request:** `model_id`, `provider`, `provider_model`,
  `request_settings`, `sample_index`, `generation_seed`.
* **Output:** `status` (`ok`/`error`), `raw_output`, `thinking`, `parser_id`,
  `parsed_action`, `parse_ok`, `parse_failure_reason`, `lenient_action`.
* **Scoring:** `valid_action` and `optimal_action` (`null` when nothing
  parsed), `valid_actions`, `optimal_actions`, `shortest_distance`.
* **Execution log:** `latency_ms`, `attempts`, `error`, `provider_metadata`,
  `created_at`.

A cell is complete once it has an `ok` record. `error` records (transport
failures) are kept, and the cell is retried on resume. An interrupted partial
final line is moved to `generations.jsonl.partial_tail`. `results/` is
git-ignored: archive real runs deliberately.

## Package layout

```
src/state_interface/
  state.py  gridworld.py  optimal_actions.py  state_bank.py  config.py
  renderers/{base,natural_language,json_state,key_value,predicates}.py
  prompts.py  verification.py  parsing.py  results.py
  models/{base,huggingface,ollama,fake}.py
  evaluators/matched_state.py
  analysis/{metrics,run_analysis}.py
  cli.py
configs/state_interface_{tiny,smoke,hf_smoke,poc}.json
data/state_banks/{tiny,smoke,poc}_v1.jsonl (+ .manifest.json)
tests/
```

---

## Legacy: "Mapping the Hallucination Horizon" (2026 class project)

Everything outside `src/state_interface/`, `configs/state_interface_*`,
`data/state_banks/` and `tests/` belongs to the original class project. It is
kept for reference. This includes `src/{core,agents,prompts,runners,viz}`,
`src/main.py`, `configs/default.json`, `data/*.csv|txt`, `docs/`, `paper.tex`
and `references.bib`. **Its saved results are not evidence for the new
study**, and the new package imports none of its modules.

Known legacy issues that the new package deliberately does not inherit:

* **Random fallback:** `agents/llm_agent.py` replaces unparsable output with a
  random valid move, which contaminates any policy measurement. Replaced by the
  strict parser.
* **Last-token parsing:** the old parser takes the *last* N/S/E/W token from
  free text. Replaced by exact-label parsing.
* **Step-by-step prompt:** `prompts/prompts.py` asks for step-by-step reasoning
  and mixes partial (local-window) observations with history. Replaced by the
  minimal fixed wrapper over a fully observable state.
* **Loop metric:** `core/metrics.py` counts only the visit that hits the
  threshold, not all revisits, unlike the paper's prose. Not used by the new
  package.
* **Unsolvable mazes:** `make_random_maze` does not guarantee solvability, and
  dynamic walls can make tasks unsolvable or leave shortest-path tables stale.
  The new bank rejects unreachable states, and the POC has no dynamic walls.
* **Hard-coded endpoint:** the default Ollama endpoint/model was hard-coded to
  a private address. Ollama is now optional (default `localhost`, set via
  config), and Hugging Face is the preferred backend.
* **Uneven design:** old experiment counts are uneven, and A\* and the LLM saw
  different information.

Legacy usage (requires `pip install -r requirements.txt`):

```bash
python3 src/main.py --mode experiment          # single legacy run
python3 src/main.py --mode viewer              # Tk viewer
```
