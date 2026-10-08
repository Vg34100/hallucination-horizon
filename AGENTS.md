# AGENTS.md

## Project

This repository is being repurposed from the 2026 class project “Mapping
the Hallucination Horizon” into a proof-of-concept research codebase for
**matched-state observation-interface sensitivity in interactive LLM
agents**.

The old class project is useful source material, not the scientific
specification for the new work.

## Research question

Holding the latent environment state, task, available actions, action
semantics, and decision-relevant information fixed, how much can an
information-equivalent observation serialization change an LLM agent’s
action distribution?

The POC must isolate the direct representation effect at the **same
latent decision state** before later actions cause trajectories to
separate.

The main comparison is:

- same serializer, repeated samples: ordinary model variation;
- different information-equivalent serializers, same state:
  representation-induced variation.

The first gate is whether cross-serializer policy difference is clearly
larger than same-serializer resampling difference and whether the
difference affects action quality, not merely harmless ties between
equally good actions.

## Scientific boundaries

Do not claim that “state representation matters” or “formatting matters”
is new. Prior work already establishes that.

The intended contribution is the experimental protocol:

1.  construct a canonical latent decision state;
2.  render that same state through several information-equivalent
    serializers;
3.  certify equivalence mechanically;
4.  query the same model repeatedly at the frozen state;
5.  compare action distributions against same-serializer resampling
    noise;
6.  later, if the POC passes, test one-step serializer switches and full
    closed-loop effects.

Do not implement paper claims into the code. The code should measure;
analysis determines the result.

## Compute and inference constraints

- Core experiments must run locally with zero paid API usage.
- Target machine: one NVIDIA RTX 5080 with 16 GB VRAM.
- Use local inference only.
- The preferred real backend is local Hugging Face Transformers/PyTorch
  (`HuggingFaceProvider`). The Ollama provider is optional and kept as
  an alternative; Ollama is not required.
- Model names, generation parameters, endpoints, and quantization
  choices must be configuration values, never hard-coded.
- The POC should work with two locally installed models from different
  families. A third model is optional.
- Do not make proprietary services a dependency.

## POC scope

Target experiment:

- about 200 frozen gridworld decision states;
- 4 primary serializers;
- 2 local model families;
- 5 repeated samples per state/serializer/model;
- about 8,000 LLM decisions.

Do not automatically launch the full 8,000-call experiment as part of
development. Build and test the pipeline, provide a small smoke
configuration, and provide the command for the full POC.

## POC observability

The primary POC must use a **fully observable canonical grid state**. Do
not reuse the old local observation as the scientific treatment.

Each serializer must encode the same complete decision-relevant
information, including at minimum:

- grid width and height;
- agent position;
- goal position;
- complete wall set or equivalent complete layout;
- coordinate convention;
- fixed action semantics for N/S/E/W.

If any additional fact is exposed in one primary serializer, it must be
represented equivalently in all primary serializers.

Keep action labels and their presentation order fixed in the main
experiment.

Partial observability, history, local windows, action-order changes, and
extra hints are separate later ablations. Do not mix them into the main
POC.

## Canonical state and equivalence

Create one typed `CanonicalGridState` (name may vary slightly) as the
source of truth.

A renderer is a deterministic function:

`CanonicalGridState -> RenderedObservation`

Primary renderers:

1.  canonical natural language;
2.  JSON;
3.  key-value/list;
4.  predicate/fact form.

ASCII grid may be added as a secondary serializer, not at the expense of
the four primary serializers.

Each rendered observation must include machine-readable metadata
identifying:

- state ID;
- serializer ID and version;
- canonical-state hash;
- prompt-template version.

Build an equivalence verifier. Prefer renderer-specific deterministic
decoders back to canonical facts. A primary rendering passes only if its
decoded facts equal the canonical facts exactly after canonical
sorting/normalization.

Do not use an LLM judge as the primary equivalence verifier.

## State bank

The state bank must be generated independently of the tested LLMs.

For the POC, generate or sample solvable grid states and store them in a
versioned JSONL/Parquet-style artifact. Do not rely only on states
visited by one model.

Every state record should include:

- stable state ID;
- canonical state;
- shortest-path distance to goal;
- valid action set;
- optimal/acceptable action set;
- branching factor;
- difficulty metadata;
- generation seed/source.

Only use solvable states in the main POC.

For a state with shortest-path distance `d`, an action is optimal if it
is valid and its successor has distance `d - 1`. Preserve all tied
optimal actions.

## Strict action handling

The old code silently replaces malformed LLM output with a random valid
action. That behavior must **not** exist in the new evaluator.

Record separately:

- raw model output;
- parsed action, if any;
- parse success/failure;
- validity of parsed action;
- whether parsed action is optimal.

Malformed output is data. Never replace it with a model-independent
move.

Keep the requested response schema minimal and identical across
serializers.

## Local model runner

Create a provider interface. Hugging Face Transformers is the preferred
real backend; Ollama is an optional alternative. Load each model once per
run, use the tokenizer's chat template (prompt as a single user message),
decode only new tokens, never use constrained decoding, and do not let
model-card default sampling parameters override the configured ones.

Record for every generation:

- model identifier;
- provider;
- generation settings;
- sample index;
- seed if supported;
- latency;
- raw output;
- parsed output;
- error/timeout status.

Retries for transport errors must be logged and must not silently change
generation settings.

The evaluator must be resumable. A stopped run should continue without
repeating completed `(state, serializer, model, sample)` cells unless
explicitly requested.

## Required POC metrics

Implement at least:

- parse-failure rate;
- invalid-action rate;
- optimal-action rate;
- exact action disagreement;
- same-serializer resampling disagreement;
- cross-serializer disagreement;
- excess representation sensitivity = cross-serializer disagreement
  minus same-serializer disagreement;
- pairwise serializer disagreement matrix;
- optimal-action retention across serializers;
- empirical action distributions per matched state;
- Jensen-Shannon score between action distributions when sample count
  permits.

Report exact-action disagreement separately from action-quality
disagreement so tied optimal actions are not mislabeled as failures.

Bootstrap confidence intervals should resample **states**, not
individual generations.

Do not implement model-ranking claims until there are enough models and
full-rollout scores to support them.

## Phase-gated work

### Phase 0: inspect and isolate legacy code

Preserve old paper/data/results unless a file is clearly generated and
disposable.

Known legacy issues that must not leak into the new experiment:

- random valid-action fallback after malformed LLM output;
- old loop metric counts only the threshold visit rather than all
  revisits;
- shortest-path data can become stale when dynamic walls change;
- dynamic wall changes can make tasks unsolvable;
- old A\* and LLM information access are not necessarily comparable;
- old random mazes are not guaranteed solvable;
- old default Ollama URL/model are hard-coded;
- old experiment counts are uneven;
- old prompts ask for step-by-step reasoning and are not appropriate as
  a neutral representation-only control.

Dynamic walls, loop metrics, and the old failure taxonomy are not
required for the POC.

### Phase 1: build the matched-state framework

Implement:

- canonical state type;
- gridworld adapter/state cloning;
- optimal-action computation;
- four primary serializers;
- equivalence verifier;
- model-independent state-bank generator;
- strict action parser;
- local model provider interface, Hugging Face provider, optional Ollama
  provider;
- matched-state evaluator;
- resumable result writer;
- POC metrics;
- tests;
- smoke configuration;
- full POC configuration.

### Phase 2: optional only if local models are available

Run a very small smoke experiment, such as 5 states x 4 serializers x 1
model x 2 samples.

Do not run the full POC automatically.

### Later phases

Do not implement these unless the user explicitly asks or the initial
prompt explicitly includes them:

- one-step serializer-switch experiments;
- persistent full-episode serializer experiments;
- Tower of Hanoi;
- TextWorld;
- third model family;
- canonicalization mitigation;
- publication figures;
- final paper text.

It is fine to create clean interfaces that make those later phases easy.

## Suggested code structure

Prefer adding a clean new package rather than forcing the new protocol
into the old class-project runner. A reasonable structure is:

``` text
src/state_interface/
  __init__.py
  state.py
  gridworld.py
  state_bank.py
  optimal_actions.py
  parsing.py
  verification.py
  renderers/
    __init__.py
    base.py
    natural_language.py
    json_state.py
    key_value.py
    predicates.py
  models/
    __init__.py
    base.py
    huggingface.py
    ollama.py
  evaluators/
    __init__.py
    matched_state.py
  analysis/
    __init__.py
    metrics.py
  cli.py

configs/
  state_interface_smoke.json
  state_interface_poc.json

tests/
  ...
```

This is guidance, not a requirement. Change it if the existing
repository strongly supports a cleaner structure.

## Result format

Use a long-form machine-readable record per generation. At minimum:

``` text
run_id
state_id
canonical_state_hash
serializer_id
serializer_version
model_id
sample_index
generation_seed
prompt_hash
raw_output
parsed_action
parse_ok
valid_action
optimal_action
latency_ms
error
```

Store prompts or a deterministic prompt reconstruction path so every
generation is auditable.

Do not overwrite prior experiment outputs. Use run IDs and immutable
config snapshots.

## Testing requirements

Unit tests must cover:

- canonical-state serialization/hash stability;
- each renderer;
- renderer equivalence round trip;
- optimal-action sets including ties;
- unreachable-state rejection;
- strict action parsing;
- no random fallback;
- deterministic state-bank generation from a seed;
- result resume/deduplication;
- metric calculations on hand-built toy examples.

Add an integration test using a fake deterministic model provider so
CI/tests never require torch, transformers, Ollama, a model download, or a
GPU.

If a local model is available, a real-model smoke test may be run
separately and must be optional.

## Statistical discipline

- The state is the primary matched experimental unit.
- Do not treat repeated samples from one state as independent states.
- Preserve per-state data; never keep only aggregate means.
- Report uncertainty.
- Keep exploratory analyses labeled as exploratory.
- Do not tune serializer wording after seeing final test-state outcomes
  without versioning the change and regenerating the test plan.

## Engineering rules

- Python 3.11+ unless the local repository requires otherwise.
- Type annotate public interfaces.
- Prefer dataclasses/Pydantic only where they improve validation.
- Add tests for research-critical logic before or with implementation.
- Keep dependencies modest.
- Configuration must fully determine a run.
- Record git commit, config, model ID, and environment metadata when
  practical.
- Never fabricate experimental results.
- Never write numbers into documentation unless they came from an actual
  saved run.
- Do not delete or rewrite the old paper merely to make the repository
  look clean.
- Keep the new POC reproducible from the command line.

## Completion standard for the first implementation pass

A successful first pass leaves the repository able to:

1.  generate a deterministic bank of solvable fully observable grid
    states;
2.  render each state in four certified-equivalent forms;
3.  prove renderer equivalence with tests;
4.  compute exact valid/optimal action sets;
5.  query a fake provider and a local Hugging Face model (Ollama
    optional);
6.  run matched repeated samples;
7.  resume interrupted runs;
8.  produce raw long-form results;
9.  compute the core POC metrics and confidence intervals;
10. run all automated tests successfully;
11. expose clear smoke and full-POC commands in the README.

Do not stop at a design document if implementation is feasible.
