# Contribution and novelty assessment (updated 2026-10-14)

This updates `docs/rollout_v1/PAPER_STRATEGY.md`, which stays authoritative for the older bibliography.

**Verification standard.** Statements about other papers come from their arXiv abstract or HTML pages, read on
2026-10-14 (Wong et al.: full HTML, first 100k characters). If a paper did not turn up in a search, that is
recorded as "not found by our searches", never as "does not exist".

## Corrections and status (2026-10-14, after the independent audit)

**Corrected (audit N1).** Row (h) previously said that three grid spatial-reasoning papers "report axis and
heading confusions". Their texts do not support that:
* 2510.20198 reports orientation difficulty (vertical/diagonal word search; locating centre lines).
* 2603.26323 reports fragile spatial representations.
* 2603.17333 reports frame-of-reference difficulty.

The row now describes each paper as it is. **The axis-confusion pattern is our own exploratory observation**
(POC v2) and is not supported by prior literature.

**Current status.**
* (f) **Not replicated (2026-10-15).** Phi-4 excess +0.004 [−0.002, 0.011], p = 0.10, against Qwen +0.061; the paired difference −0.057 [−0.073, −0.040] shows the sensitivity is model-dependent (`docs/phi4_replication/RESULTS_REPORT.md`).
* (g) The workflow domain now uses interface `wf2` (exact action labels) and a calibration bank that passes the
  pre-specified headroom criteria (`docs/workflow_v1/DESIGN_v2_AMENDMENT.md`). The 2026-10-15 Qwen pilot **failed** P1/P4 (parse failures 0.11–0.19; truncation 6.5%) while competence passed (`docs/workflow_v1/PILOT_RESULTS.md`).
* (h) The mechanism pilot returned **NO-GO** under its frozen rule (one cell's parse failures 0.125); the main experiment was not run (`docs/mechanism_v1/PILOT_RESULTS.md`).

**Scope of the claimed contribution (unchanged; restated).** The distinctive contribution is the *measurement*:
* (b) mechanically certified information equivalence of the observation formats, including the legal-action set;
* (c) matched-state excess disagreement: cross-format minus same-format action disagreement, at a fixed decision
  state, beyond the agent's own stochastic resampling;
* (d) separate exact-action and decision-quality versions.

Everything else is either an application of this protocol (closed-loop, cross-model, cross-domain) or
established prior work: format effects on success (Wong et al.) and on tool use (*Notation Matters*).

## 1. The closest work: Wong, Plaat, Bäck, van Stein, Kononova

*State Design Matters: How Representations Shape Dynamic Reasoning in Large Language Models.* arXiv:2602.15858.
TMLR 2026 per the earlier verification (OpenReview sKoazMNH84). The arXiv page itself lists no venue.

**What they do** (from the full HTML text):

| aspect | details |
|---|---|
| environments | SmartPlay Tower of Hanoi and Messenger; BabyAI (BALROG): GoTo, Open, Pickup, PickUpSeqGoTo, PutNext |
| granularity | long-form history vs a ≤25-token LLM summary |
| structure | Hanoi: NaturalLanguage, TaggedList, Matrix, DictList. Messenger: NaturalLanguage, NaturalLanguagePos (*adds* the agent's coordinates), Coordinates, Symbolic |
| spatial grounding | text, text+image, text+LLM-drawn ASCII map (VoT), oracle VoT |
| models | Phi4-14B, Llama3.1-8B, DeepSeek-R1-14B, Llama3.3-70B; four VLMs |
| sampling | T = 0.2, top-p 0.95 |
| sample sizes | 10 seeds per setting (5 for 70B); BabyAI 25 episodes |
| statistics | bootstrap test of mean differences |
| main claims | summaries help; **natural language is the most robust structure**; structured encodings help models with code priors; text spatial encodings beat images; "deriving directionality from raw coordinates remains difficult for LLMs" |

**What they do not do** (as far as the text shows):
* No mechanical certification that representations carry equal information. Several variants add or remove
  information by design: summaries, NaturalLanguagePos, Coordinates.
* No same-state, same-representation resampling baseline.
* No single-step, matched-state analysis. All results are episode scores.
* No separation of tie-breaking from decision-quality changes.

## 2. Our candidate contribution, component by component

| component | status in our work | nearest prior work found | novelty judgement |
|---|---|---|---|
| (a) format changes closed-loop success | **done** (rollout v1: p = 0.007; NL 0.775 vs JSON and predicates 0.600) | Wong et al. (qualitatively the same headline, NL most robust) | **Not novel as a claim.** Supporting evidence only |
| (b) mechanically certified information equivalence (decoders, mutation tests, legal-action set included) | **done**, gridworld + workflow | none found for agent observations; certification-like checks exist in table-serialization and metamorphic-testing work (de Zarzà et al. 2026) without decoders | a **methodological** contribution. Modest alone, but it is what makes (c) interpretable |
| (c) matched-state stochastic baseline and excess-disagreement estimand (cross − same; population value (1/12)Σ‖p_a − p_b‖²) | **done** (POC v2 +0.061; S9 replication +0.068) | τ-bench pass^k (within-condition reliability); FormatSpread (Sclar et al.: spread across formats, no resampling null); UniACE (2605.27898: harness/config sensitivity, rankings reverse; the abstract shows no matched-state resampling null) | **The core distinct element.** No paper found that compares cross-format action distributions against a same-format resampling null at a matched latent state |
| (d) exact-action vs decision-quality separation (ties are not errors) | **done** | not found in agent-format work | small but real; a reviewer-facing strength |
| (e) closed-loop link (single-step excess → success) | **done, with a nuance:** the success format effect is significant, but the success-*excess* (S1) is not (p = 0.16) | Wong et al. (episodes only) | the bridge is new; the evidence is mixed and must be reported as such |
| (f) cross-model validation | **done: NOT replicated** (Phi-4 excess +0.004 [−0.002, 0.011]; model-dependent) | Wong et al. use Phi4-14B too, which gives a *bridge* rather than a threat | needed for any general claim |
| (g) cross-domain validation (non-spatial) | **pilot failed** on output interface (P1/P4); re-pilot needed | "Notation Matters" (2605.29676: JSON/TOON/TRON for tool schemas, results and calls on 4 tool benchmarks, 5 open models); the abstract shows no fixed-information certification and no resampling null | adds generality. "Notation Matters" is the **strongest threat for the tool-domain extension**: it already shows format effects in tool-use agents |
| (h) mechanism: axis binding vs sign convention | **pilot NO-GO** (G1); main not run | Wong et al. note directionality-from-coordinates difficulty; text-grid spatial-reasoning probes report spatial difficulties of other kinds: frame-of-reference errors relative to an embodied agent (Sidhu & Hockenmaier, 2603.17333); accuracy loss with grid size and on vertical/diagonal orientations (Bai et al., 2510.20198); fragile, weakly used internal spatial representations (An et al., 2603.26323). None of the three is known to report x/y axis confusion as such (corrected 2026-10-14, audit N1) | a controlled factorial with certified equivalence is new as a design. A positive result would be a modest but concrete finding |

## 3. Strongest remaining novelty threats

1. **Wong et al.** have the same headline for closed-loop success and NL robustness, and use the same model
   family (Phi-4). Mitigation: never claim "format changes success". Claim the estimand and certification, and
   that the *matched-state* effect is beyond resampling.
2. **"Notation Matters" (2605.29676)** for the tool domain. **Full text read 2026-10-14.** It compares JSON,
   TOON and TRON for tool schemas, results and calls on BFCL, MCPToolBenchPP, MCP-Universe and StableToolBench,
   with Mistral-Small-24B, Qwen3-32B, R1-Distill-32B and Llama-4-Scout.
   * Information equivalence is asserted ("lossless", citing the format's author), not round-trip verified by them.
   * Repeated trials exist only for MCPToolBenchPP (5 trials, for pass@k).
   * There are **no sampling-variance estimates or error bars**, so cross-format differences are not compared with
     within-format noise.
   * Evaluation is end-to-end, apart from a single-turn tool/parameter decomposition.
   * Reported accuracy drops are large (e.g. Mistral BFCL 89% under JSON → 53% under TOON).

   Conclusion: format effects in tool agents are established. Certified matched-state measurement against a
   resampling null is **not** in this paper, so our workflow extension remains distinct, but only through the
   protocol, not the existence of an effect.
3. **UniACE (2605.27898)** for "evaluation scores depend on the configuration". It is large-scale, and a reviewer
   could see our work as a narrow case. Mitigation: our unit is a *matched decision state* with information held
   provably constant, which is a sharper causal claim than harness-level differences.
4. **Prompt-sensitivity statistics** (Sclar et al. FormatSpread; Mizrahi et al. multi-prompt evaluation). A
   reviewer may argue that "cross − same disagreement" is a standard variance decomposition. True; the novelty is
   applying it to interactive decision states with certified equivalence, not the formula. Present the formula as
   a well-understood tool, not as an invention.
5. **Risk of a weak bridge.** The success-excess result (S1) was not significant. If Phi-4 also shows only
   single-step effects, the paper's evaluation-validity message rests on success-rate differences, which is
   Wong-like.

## 4. Is the combination sufficiently distinct?

**For a workshop or short paper: yes**, provided (c) replicates on Phi-4. **Update 2026-10-15:** it did not. The workshop framing must be "certified matched-state protocol + model-dependent sensitivity (large in Qwen, near zero in Phi-4)", not a general effect.
**For a main-track paper:** plausibly, only if at least two of the following hold:
* (f) replicates;
* (g) shows the effect in a non-spatial domain with certified equivalence;
* (h) gives a clean positive or clean null on a pre-registered mechanism.

**Extensions that would add little.**
* More formats in the gridworld: diminishing returns, and the overlap with Wong et al. grows.
* Larger closed-loop runs on Qwen alone.
* Format "rankings": they are confounded by NL calibration in the gridworld, and Wong et al. already report NL
  robustness.

## 5. Positioning statement (draft, conditional on pending results)

> Prior work shows that observation formats change LLM-agent performance. We ask a narrower measurement
> question: at a *fixed* decision state whose information content is *mechanically certified* identical across
> formats, how much of the variation in an agent's actions is attributable to the format, beyond the agent's own
> sampling variability? And does that matched-state sensitivity alter decision quality and task outcomes?

Only claims backed by collected results may be added.

## Sources consulted in this session

* Wong et al.: <https://arxiv.org/abs/2602.15858>, <https://arxiv.org/html/2602.15858>
* Notation Matters: <https://arxiv.org/abs/2605.29676>
* UniACE: <https://arxiv.org/abs/2605.27898>
* Sidhu & Hockenmaier, *Grid Spatial Understanding* (GSU dataset): <https://arxiv.org/abs/2603.17333>
* Bai, Cohen, Koss & Lichtenbaum, *Stuck in the Matrix: Probing Spatial Reasoning in LLMs*: <https://arxiv.org/abs/2510.20198>
* An et al., *From Human Cognition to Neural Activations: Probing the Computational Primitives of Spatial Reasoning in LLMs*: <https://arxiv.org/abs/2603.26323>
* ToolSandbox: <https://arxiv.org/abs/2408.04682>
* τ-bench (via the Sierra blog)
* AppWorld (ACL 2024)
