# Contribution and positioning after POC v2 (2026-10-13)

The bibliographic details below were checked against primary sources (arXiv abstract pages,
the ACL Anthology, ICLR/TMLR listings) on 2026-10-13. Summaries of a paper's *content* come
from its arXiv HTML or abstract and should be re-read in full before writing the
related-work section.

## Verified related work

| work | what it establishes | how ours differs |
|---|---|---|
| Wong, Plaat, Bäck, van Stein, Kononova. *State Design Matters: How Representations Shape Dynamic Reasoning in Large Language Models.* TMLR 2026; arXiv:2602.15858 (OpenReview sKoazMNH84). | **Closest work.** Full closed-loop episodes (SmartPlay Hanoi and Messenger; five BabyAI tasks from BALROG). Varies granularity (history vs summary), structure (NL / tagged list / matrix / dict-list; NL vs coordinates vs symbolic grid) and spatial grounding (text / image / visualization-of-thought). Models include Phi4-14B, Llama3.1-8B, DeepSeek-R1-14B and Llama3.3-70B. Mean ± SD over seeds or episodes, bootstrap tests. Reports that representation matters beyond information availability and that NL is the most robust structure. | Its representations are **not certified information-equivalent**: summaries are lossy and some variants add coordinates. It has **no within-representation resampling null at a matched state**, so it does not separate representation-induced from ordinary stochastic variation, and it does not separate tie-breaking from decision-quality changes. **Overlap:** the headline claims "structure changes closed-loop success" and "NL is most robust" are already theirs, qualitatively. Our rollout result alone would therefore *not* be novel. Its value is that the formats are certified equivalent and the effect is tied to a quantified single-step estimand. |
| Sclar, Choi, Tsvetkov, Suhr. *Quantifying Language Models' Sensitivity to Spurious Features in Prompt Design…* ICLR 2024; arXiv:2310.11324. | Meaning-preserving prompt-format changes swing few-shot accuracy by up to 76 points (LLaMA-2-13B). FormatSpread reports a performance interval. | Single-answer classification. Formatting of the instruction and examples, not of an environment state. No matched latent state or resampling null. |
| He, Rungta, Koleczek, Sekhon, Wang, Hasan. *Does Prompt Formatting Have Any Impact on LLM Performance?* arXiv:2411.10541 (2024). | Plain text / Markdown / JSON / YAML templates change GPT-3.5/4 performance on reasoning, code and translation (up to 40% on one task). | Static tasks, proprietary models. No equivalence certification, no interactive policy. |
| Sui, Zhou, Zhou, Han, Zhang. *Table Meets LLM.* WSDM 2024; arXiv:2305.13062. | Table serialization format affects structural understanding. | Table QA, not sequential control. |
| Mizrahi, Kaplan, Malkin, Dror, Shahaf, Stanovsky. *State of What Art? A Call for Multi-Prompt LLM Evaluation.* TACL 12:933–949 (2024). | Single-template evaluation is brittle: rankings change across instruction paraphrases. Proposes multi-prompt metrics. | Instruction paraphrases on static benchmarks. Our evaluation point (benchmark scores depend on the observation interface) is the agentic analogue. |
| Tam, Wu, Tsai, Lin, Lee, Chen. *Let Me Speak Freely?* arXiv:2408.02442; EMNLP 2024 Industry. | *Output*-format restrictions (e.g. JSON mode) degrade reasoning. | Output format, not input observation. Our output format is held fixed. |
| de Zarzà, de Curtò, Cabot, Manzoni, Calafate. *Semantic Invariance in Agentic AI.* arXiv:2603.13173 (2026). | Metamorphic testing of reasoning "agents" under 8 semantics-preserving transformations (paraphrase, fact reordering, …), on 19 multi-step reasoning problems. | Not environment interaction. No matched-state resampling null (judging by the abstract page). |
| Yao, Shinn, Razavi, Narasimhan. *τ-bench.* arXiv:2406.12045 (2024). | pass^k: reliability over repeated trials of the same task. | Within-condition stochastic consistency. Our same-serializer resampling term is this kind of variability. We add the *cross-interface* comparison against it. |
| Paglieri et al. *BALROG.* ICLR 2025; arXiv:2411.13543. Wu, Tang, Mitchell, Li. *SmartPlay.* ICLR 2024; arXiv:2310.01557. | Interactive LLM-agent benchmarks, each with one observation interface per environment. BALROG reports that vision observations often hurt. | They motivate the evaluation concern: a benchmark's fixed serialization is one point in interface space. |
| Anderson et al. *On Evaluation of Embodied Navigation Agents.* arXiv:1807.06757 (2018). | The SPL metric (success weighted by path length). | Used as secondary metric S3. |

**Not found:** a paper that holds a gridworld state fixed, certifies serializer equivalence
mechanically, and compares against a within-serializer resampling null (searched 2026-10-13).
This is evidence of absence only to the extent of those searches. A dedicated literature
review is still needed before submission. In particular, read the full text of Wong et al.
and of recent agent-robustness benchmarks.

## Defensible contribution (honest framing)

**Not the contribution:** "representation/format matters". That is established, including
for closed-loop agents (Wong et al. 2026).

**The contribution is a measurement protocol and estimand for interactive agents, with
evidence:**

1. **Certified equivalence.** The same canonical state is rendered by mechanically certified,
   information-equivalent serializers, including the legal-action set.
2. **Matched-state estimand.** Excess disagreement = cross − same, against same-serializer
   resampling. Its population value is a known distance between action distributions,
   inferred with state-clustered bootstrap and permutation tests. Exact-action and
   decision-quality versions are reported separately, so ties are not counted as errors.
3. **Evidence (POC v2, Qwen2.5-14B).** Excess +0.061 [0.046, 0.077] at the single step, with
   decision quality affected (optimal rate 0.60–0.83 across formats).
4. **Planned:**
   * (a) Whether this matched-state sensitivity propagates to closed-loop task success with
     certified-equivalent observations (rollout v1). This is the bridge from a
     decision-level estimand to evaluation outcomes.
   * (b) Whether it replicates in an independent model family (Phi-4).

**Why the protocol adds something over Wong et al.** It can say how much of a closed-loop
difference is attributable to the interface *at matched decisions*, beyond sampling noise, with
information held provably constant. Their design cannot separate "different information or
different stochastic draw" from "different interface".

## What the next two experiments establish

| experiment | if positive | if negative |
|---|---|---|
| **Rollout v1** (Qwen, 40 × 4 × 2) | Format changes **task success**, not only single decisions, under certified equivalence. This is an evaluation-validity claim: "the same agent's success rate depends on the serializer." It also replicates the single-step effect on 40 fresh states (S9). | Single-step sensitivity is absorbed by the closed loop (recovery, generous cap). This still bounds the practical relevance of the effect and is publishable as a careful negative result next to S9. |
| **Phi-4 replication** (gate, then 4,000 generations on `poc_v2`) | The effect is not a Qwen idiosyncrasy. The cross-model comparison also shows whether per-format rankings agree (they need not). | Either the gate fails (report it; no estimand), or the gate passes and the excess is ≈ 0: the effect is model-dependent, which limits the claim. |

## Remaining weaknesses (after both experiments)

* One environment family (small, fully observable gridworlds) and one prompt template.
* NL-calibration confound for any format ranking.
* NF4 quantization only. Temperature 0.7 only.
* The axis-confusion mechanism is exploratory. It needs a pre-registered test (e.g. a y-down
  vs y-up interface contrast, or wrong-axis rates on fresh states).
* No mitigation (e.g. canonicalization or format ensembling) has been tested.

## Publication readiness

* **Today (POC v2 only).** Workshop-level.
* **With rollout v1 and Phi-4 passing the gate and replicating.** A credible short or main-track
  submission to an evaluation/benchmark venue, framed as a measurement protocol.
* **Additional work for a strong main-track paper.** A second environment, or a third model
  family, would substantially strengthen it.
