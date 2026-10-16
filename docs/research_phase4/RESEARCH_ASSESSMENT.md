# Research direction and contribution assessment (2026-10-16)

This document is kept separate from the experiment implementations. It states what the evidence supports, which
framing is strongest, and what a competitive paper would still need.

**How claims about other papers are sourced.**
* Wong et al., Rabanser et al., "Format Sensitivity Index" and ToolRobustBench: read from their arXiv abstract or
  HTML pages on 2026-10-16.
* "Notation Matters": read in full on 2026-10-14.
* Anything not read is marked as such. Nothing here is a promise of novelty or acceptance.

## 1. What the evidence currently supports

| claim | status |
|---|---|
| With certified information equivalence, Qwen2.5-14B's next-action distribution at a fixed state changes across formats beyond its own resampling noise | **confirmatory** (POC v2: +0.061 [0.046, 0.077]); replicated on fresh states for the same model (rollout S9: +0.068) |
| The format affects Qwen's closed-loop success | **confirmatory** (rollout v1: p = 0.007) |
| Matched-state excess translates into success differences | **not supported** (S1 success-excess p = 0.16) |
| The effect generalises across model families | **not supported**. Phi-4: +0.004 [−0.002, 0.011]. The paired difference of −0.057 [−0.073, −0.040] is itself confirmatory evidence of **model dependence** |
| Stronger models are more robust | **unsupported**: two models; competence and family are confounded |
| Coordinate interpretation explains Qwen's sensitivity | **unsupported**. The pattern is exploratory: the mechanism pilot (v1) was a no-go, and the v2 re-pilot is pending |
| The effect exists outside spatial mazes | **untested**: the workflow pilot (wf2) failed on output reliability |

## 2. Candidate framings

* **A. A controlled measurement method.**
  * The estimand is cross-format minus same-format disagreement at a matched state, with certified equivalence
    and decision-quality separation. This is the genuinely distinct element.
  * Its weakness: the formula is a standard variance decomposition. The novelty is the *controlled unit*
    (certified matched decision state) and the *null* (the model's own resampling).
  * A method paper must show that the method **discriminates**, i.e. detects when present and bounds when absent
    (Qwen vs Phi-4 already shows this). It must also show the method is **valid**: a placebo transformation
    should give ≈ 0 excess, and that has not been done yet.
* **B. Interface sensitivity varies substantially across model families.**
  * Supported by two models, an order-of-magnitude difference.
  * Close prior signals exist:
    * Rabanser et al. (ICML 2026) report that prompt-paraphrase robustness "varies substantially across models",
      while format changes to τ-bench tool interfaces show ceiling effects for most frontier models.
    * The "Format Sensitivity Index" preprint (2607.09665) reports more than 30× variation in wrapper
      sensitivity across 4 models, "largely explained by compliance failures".
  * So B alone is **not** novel. Our version is sharper: certified equivalence, decision states, a resampling null
    and a separation from parse failures. That sharpness is the contribution.
* **C. Conditions under which sensitivity becomes consequential.**
  * This is the most interesting scientific question, and the weakest in evidence.
  * Our only data are the Qwen closed-loop result (significant format effect on success; non-significant
    success-excess) and nothing for other models.
  * It needs per-model closed-loop data and a **pre-specified** consequence measure, e.g. format-induced reversals
    of the model ranking, or the share of the success gap attributable to state-level divergence.
* **D. Controlled interventions that reduce sensitivity.**
  * The mechanism study (axis labels, convention) is an intervention study on one model.
  * The wf2 → wf3 prompt correction is an intervention on *output compliance*, not on decision sensitivity.
  * Format ensembling helped neither as a finding (E3).
  * D is valuable only if an intervention reduces the *excess* (not just parse failures) in a pre-registered
    test.
* **E. One framework combining A + B + (C or D).** This is **recommended**, but only with a single falsifiable
  core claim, not a collection of experiments.

## 3. Recommended core claim (falsifiable)

> *Interface sensitivity is a measurable property of a model, not of a task format alone.*
>
> * With information held provably constant, the matched-state excess distinguishes models whose policies shift
>   with the observation format from models whose policies do not.
> * This holds across ≥ 2 task domains.
> * Where the excess is non-zero, it is accompanied by format-dependent evaluation conclusions (rate and ranking
>   differences); where it is ≈ 0, those conclusions are format-invariant.

**What would falsify it.**
1. A placebo transformation (byte-different but trivially equivalent, e.g. reordered JSON keys) produces an
   excess comparable to a real format change. The estimator would then measure surface noise, not interface
   sensitivity.
2. Model rankings of excess are unstable across domains (the gridworld vs the workflow).
3. Models with near-zero excess nevertheless show format-dependent success or rankings, or the reverse. The
   excess would then not be evaluation-relevant.

**Evidence required (minimum).**

| element | requirement | status |
|---|---|---|
| E1 | ≥ 3 model families on the gridworld matched-state design | 2 done; Gemma 4 gate prepared |
| E2 | a second, non-spatial domain on ≥ 2 models with certified equivalence | wf3 re-pilot running; evaluation not designed |
| E3 | a placebo / near-null transformation control on ≥ 2 models | **not designed**; cheap (one extra serializer pair, about 1 GPU-h per model); recommended next |
| E4 | a consequence analysis: per-format model rankings and per-format rates, with CIs, from the matched-state data of all models (no new runs), plus closed-loop data for at least one low-excess model | rankings: available after Gemma. Closed loop: Qwen only |
| E5 | a within-family scale contrast to separate "competence" from "family". Qwen2.5-7B-Instruct is already cached | **not designed**; about 6 GPU-h |
| E6 | a mechanism or intervention result: an effect of a controlled input change on the excess or on WA | mech v2 prepared |

## 4. Prior-work distinctions (must be explicit in the paper)

* **Wong et al., "State Design Matters" (arXiv 2602.15858; TMLR 04/2026).**
  * They vary state granularity, structure and spatial grounding across sequential decision benchmarks.
  * NL is the most robust format; JSON helps models with structured priors.
  * They measure episode performance; information equivalence is not certified, and there is no matched-state
    resampling null.
  * Our POC v2 / rollout success-format result overlaps with their headline and **must not be claimed as new**.
* **"Notation Matters" (2605.29676).**
  * JSON/TOON/TRON for tool schemas on 4 tool benchmarks and 4 open models.
  * Equivalence is asserted, not verified; there are no sampling-variance estimates.
  * It establishes that format effects exist for tool agents, so our workflow domain is distinct only through the
    protocol.
* **Rabanser, Kapoor, Kirgis, Liu, Utpala, Narayanan, "Towards a Science of AI Agent Reliability" (2602.16666;
  ICML 2026).**
  * 12 reliability metrics, 15 frontier API models, GAIA and τ-bench airline.
  * The consistency metrics use K = 5 repeated runs.
  * Robustness includes **semantic-preserving format changes to tool interfaces** (field order, date formats,
    parameter names).
  * Scored as a perturbed/baseline accuracy ratio, and *not compared with repeated-run variance*. Format
    robustness showed ceiling effects for most models.
  * **This is the closest methodological neighbour** and must be cited prominently. Our distinctions:
    1. a matched *decision state*, not an episode;
    2. a resampling null at that state;
    3. certified equivalence including the legal-action set;
    4. separation of exact-action, decision-quality and parse failures;
    5. open mid-size models, where sensitivity is not at ceiling.
* **"Format Sensitivity Index" (Mehta, 2607.09665; preprint).**
  * Wrapper-induced accuracy range across 4 models and 7 QA tasks.
  * More than 30× model variation, mostly from compliance failures.
  * Relevant because it shows **parse/compliance failures can masquerade as sensitivity**. Our exact-vs-quality
    and well-formed-only analyses (and wf2 → wf3) address this directly.
* **ToolRobustBench (2608.23635).** Stage-wise perturbations of tool calling (7 models). Tool-output perturbation
  is the dominant failure source. The abstract does not state that perturbations are information-preserving or
  that there is a resampling baseline.
* **Prompt-sensitivity statistics** (Sclar et al. FormatSpread; Mizrahi et al.; ProSA; "Understanding the Prompt
  Sensitivity", ACL 2026): spreads across formats or paraphrases. Our estimator should be presented as a standard
  decomposition applied to a new, controlled unit, not as a new formula.

## 5. Is the work sufficient for a strong venue?

**Not yet, and not after the currently planned experiments alone.**

With the gridworld across 3 models, a workflow domain on 1 model, and a Qwen-only mechanism study, a reviewer at a
strong ML/NLP venue would likely say:
1. **toy domains**: small mazes and a synthetic workflow;
2. **few, mid-size, open models**, with no frontier or API model and no scale ladder;
3. **the closest neighbours already show format effects** and model-dependent robustness;
4. **no evidence that the excess matters for evaluation conclusions** beyond Qwen.

**A plausible target today** is a careful measurement or evaluation-methodology paper: TMLR, a findings track, or
a datasets-and-benchmarks / evaluation workshop. That holds **if** E1–E4 are completed and negative results (Phi-4)
are central rather than hidden.

**Minimum additions that would materially strengthen a main-track submission.**
1. **A placebo/null-transformation control (E3).** This is the single cheapest addition that validates the
   method.
2. **A realistic third domain**: matched decision points extracted from an established tool benchmark (§6).
3. **More models**: about 5 families, plus one within-family scale pair (Qwen2.5-7B/14B, cached), and if
   affordable one larger open model (about 30B in NF4 does not fit 16 GB; this would need different hardware or
   an API, which is out of scope unless the user decides otherwise).
4. **The consequence analysis (E4)**, pre-registered before the Gemma and workflow data are analysed.

## 6. Established interactive benchmarks as a future third domain

Summary judgement only. No implementation in this session.

| benchmark | runnable locally | controlled observations? | state-matched resampling? | verifiability | main obstacle |
|---|---|---|---|---|---|
| τ-bench / τ²-bench (Sierra; airline, retail, telecom; τ³ adds banking) | yes (Python; mock DB); open models via an OpenAI-compatible server | tool outputs are JSON from a deterministic DB, so they can be re-rendered (JSON / YAML / KV / NL) with a certifying decoder. Rabanser et al. already did semantic-preserving tool-format changes on τ-bench | **yes, at logged decision points**: freeze the conversation prefix (user turns and tool outputs) from a reference trajectory and sample the agent's next action K times per format | the next tool call is checkable against the task's gold action sequence / DB end state; episode reward is deterministic given the DB | an **LLM user simulator** makes full episodes stochastic and model-dependent. A matched-state single-step design avoids it, but closed-loop evaluation then needs a fixed user model |
| AppWorld (Trivedi et al., ACL 2024; 9 apps, 457 APIs, 750 tasks) | yes (local Python world) | API responses are structured and re-renderable | at logged code-cell boundaries, yes | **deterministic state-based unit tests**: the strongest verifiability | actions are free-form **code**, so "same action" needs a semantic equivalence check; GPT-4o solved about 49% of Test-Normal at publication, so 12–14B open models are likely near floor |
| ToolSandbox (Apple, 2024; stateful; milestones) | yes (GitHub) | tool outputs re-renderable | at logged turns | milestone DAG scoring | LLM user simulator; smaller ecosystem; milestone scoring is trajectory-level |

**Strongest realistic extension.** A **τ²-bench "matched decision point" study** (retail or airline):
* about 150–250 frozen decision points taken from reference trajectories;
* each tool output and state rendered in 4 certified formats;
* the next tool call (name and arguments) sampled 5× per format;
* scored by exact match and by a decision-quality category against the gold sequence.

It reuses our estimator unchanged and connects to a benchmark the community knows. Engineering: about 1–2 weeks
(renderers and decoders for its tool-output schemas, the prefix extractor, the action matcher). GPU: about 4–8 h
per model at our rates.

## 7. Contribution as it now stands (one paragraph for the paper's introduction; revise only with data)

> We introduce a matched-state protocol for measuring observation-interface sensitivity in LLM agents: the
> observation formats are certified information-equivalent, and cross-format action disagreement is compared with
> the model's own same-format resampling at the identical decision state. In a fully observable gridworld,
> Qwen2.5-14B shows a clear excess (+0.06) that carries into format-dependent closed-loop success, while Phi-4
> shows essentially none (+0.004, CI excludes Qwen's value). Interface sensitivity is therefore a model-dependent
> property that single-format evaluations cannot detect. [Third model, second domain, placebo control and
> consequence analysis: pending.]

## Sources (read 2026-10-14/16)

* Wong et al., arXiv 2602.15858 (abstract; TMLR listing).
* "Notation Matters", arXiv 2605.29676 (full text, 2026-10-14).
* Rabanser et al., arXiv 2602.16666 v3 (abstract and HTML, first 100k characters).
* Mehta, arXiv 2607.09665 (abstract).
* Zheng, Wu, Chang, arXiv 2608.23635 (abstract).
* Trivedi et al., AppWorld, ACL 2024 (summaries).
* ToolSandbox, arXiv 2408.04682 (abstract and Apple summary).
* τ²-bench repository documentation (third-party integration pages).
