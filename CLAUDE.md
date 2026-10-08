# CLAUDE.md

Read `AGENTS.md` before making changes. `AGENTS.md` is the scientific
and engineering contract for this repository.

## Your role

Act as the primary implementation agent for the matched-state
observation-interface POC.

The repository began as a small class project. Reuse useful
environment/planner code, but do not preserve old behavior merely for
compatibility when it conflicts with the new protocol.

## Working style

- Inspect the repository before editing.
- Implement, test, and run smoke checks; do not stop after writing a
  plan.
- Make reasonable implementation decisions without repeatedly asking the
  user.
- Prefer a coherent end-to-end POC over scattered partial modules.
- Keep research-critical behavior explicit and testable.
- Preserve old data, paper files, and prior results unless the user
  explicitly asks to remove them.
- Do not commit fabricated outputs.
- Do not run the full multi-thousand-generation POC unless the user
  explicitly asks.
- If local models are unavailable, finish the framework with
  fake-provider integration tests and print the exact commands needed
  for a real run.

## Highest-priority scientific rules

1.  Primary serializer conditions must contain the same
    decision-relevant information.
2.  The POC grid state is fully observable.
3.  The same latent state must be reused across serializer conditions.
4.  No random action fallback is allowed after malformed model output.
5.  Same-serializer repeated sampling is the null/noise comparison.
6.  Tied optimal actions must remain ties.
7.  The state bank must not be generated only from one tested LLM.
8.  Results must remain per-state and per-sample.
9.  Paid/proprietary inference is not required or assumed.
10. The project measures behavior; it does not assume the hypothesis is
    true.

## Local inference

Hugging Face Transformers/PyTorch (`HuggingFaceProvider`) is the preferred
real backend; the user's existing PyTorch environment is used for it.
Ollama is optional and not installed by default; keep its provider
working but never require it. Keep model names/paths, precision and
quantization configurable, and never download weights implicitly.

Target hardware is one RTX 5080 with 16 GB VRAM. The POC should be
practical with two local models from different families.

## Before finishing

Run the complete automated test suite and at least one fake-provider
end-to-end smoke run.

If a local model is available (`check-models`), optionally run a tiny
real-model smoke test only if it is cheap. Do not pull very large models
without the user’s request.

Update the README with:

- the new research question;
- what is legacy;
- setup;
- state-bank generation;
- smoke run;
- full POC run;
- analysis command;
- output schema;
- explicit warning that the full POC can take substantial GPU time.

## Final response format

Report:

1.  what you changed;
2.  the resulting file/module structure;
3.  tests run and their results;
4.  smoke-run result;
5.  exact commands for the user’s first real local run;
6.  anything not completed;
7.  any scientific assumption you had to make.

Do not claim the research hypothesis is supported until real
experimental data exists.
