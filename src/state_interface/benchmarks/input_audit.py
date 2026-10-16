"""Pre-launch exact-input audit for the frozen POC v2 interface (consumed calibration states only).

Rebuilds the exact chat-templated model input for every v2 serializer with the
real tokenizer and checks: conversation wrapper and role markers (text and
token level), JSON validity, y-up semantics, identical decoded facts incl.
legal actions, absence of leaked planning information, prompt boundaries,
lossless tokenisation, and SHA-256 equality with the model_input_sha256
recorded by the smoke run. Also re-parses every stored smoke output with the
strict parser.

    PYTHONPATH=src python -m state_interface.benchmarks.input_audit --out docs/poc_v2_prompts/input_audit.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

from state_interface.config import load_config
from state_interface.models.huggingface import HuggingFaceProvider
from state_interface.parsing import parse_action_final_line
from state_interface.prompts import TEMPLATES, extract_state_block, render_observation
from state_interface.renderers import get_renderer
from state_interface.renderers.base import legal_observation_facts
from state_interface.state_bank import load_state_bank

# Chat-format marker tables (tooling only; no effect on prompts or generation). "qwen_chatml" is the
# original Qwen2.5 table: its template inserts a default system turn. "phi4_chatml" is Phi-4's
# ChatML variant: "<|im_start|>{role}<|im_sep|>{content}<|im_end|>", no default system turn.
CHAT_FORMATS = {
    "qwen_chatml": {"start": "<|im_start|>", "end": "<|im_end|>", "header": "<|im_start|>{role}\n", "footer": "<|im_end|>\n",
                    "turns": {"system": 1, "user": 1, "assistant": 1}},
    "phi4_chatml": {"start": "<|im_start|>", "end": "<|im_end|>", "header": "<|im_start|>{role}<|im_sep|>", "footer": "<|im_end|>",
                    "turns": {"system": 0, "user": 1, "assistant": 1}},
    # Gemma 4: "<bos><|turn>user\n{content}<turn|>\n<|turn>model\n<|channel>thought\n<channel|>" with thinking off
    # (the template default). The assistant role is called "model"; the generation prompt ends with an EMPTY
    # thought channel, which is the vendor's non-thinking mode. No default system turn.
    "gemma4": {"start": "<|turn>", "end": "<turn|>", "header": "<|turn>{role}\n", "footer": "<turn|>\n",
               "roles": {"assistant": "model"}, "assistant_header": "<|turn>model\n<|channel>thought\n<channel|>",
               "turns": {"system": 0, "user": 1, "assistant": 1}},
}

LEAK_PATTERNS = [r"\boptimal\b", r"\bshortest\b", r"\bdistance\b", r"\bbest (action|move)\b", r"\bhint\b",
                 r"\bsuccessor\b", r"\broute\b", r"\bpath\b", r"\bsteps? away\b"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/poc_v2/poc_v2_smoke.json")
    ap.add_argument("--n-states", type=int, default=10)
    ap.add_argument("--smoke-run", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--chat-format", choices=sorted(CHAT_FORMATS), default="qwen_chatml")
    args = ap.parse_args()
    cf = CHAT_FORMATS[args.chat_format]
    cfg = load_config(args.config)
    prov = HuggingFaceProvider(cfg.models[0])
    pre = prov.preflight()
    tok = prov.tokenizer
    special = {t: tok.convert_tokens_to_ids(t) for t in (cf["start"], cf["end"])}
    hdr = {role: cf["header"].format(role=cf.get("roles", {}).get(role, role)) for role in ("system", "user", "assistant")}
    if "assistant_header" in cf:
        hdr["assistant"] = cf["assistant_header"]
    prefix, suffix = TEMPLATES[cfg.prompt_template]
    recs, _ = load_state_bank(cfg.state_bank.path)
    problems: list[str] = []
    rows = []
    for rec in recs[: args.n_states]:
        decoded_sets = {}
        for ref in cfg.serializers:
            r = get_renderer(ref)
            obs = render_observation(rec.state, r, cfg.prompt_template, rec.state_id)
            text, fmt = prov.format_prompt(obs.prompt_text)
            ids = tok(text, add_special_tokens=False)["input_ids"]
            chk = {
                "format": fmt,
                "im_start_text": text.count(cf["start"]), "im_end_text": text.count(cf["end"]),
                "im_start_tokens": ids.count(special[cf["start"]]), "im_end_tokens": ids.count(special[cf["end"]]),
                "system_turns": text.count(hdr["system"]), "user_turns": text.count(hdr["user"]),
                "assistant_turns": text.count(cf["header"].format(role=cf.get("roles", {}).get("assistant", "assistant"))),
                "ends_with_assistant_header": text.endswith(hdr["assistant"]),
                "user_content_is_exact_prompt": f"{hdr['user']}{obs.prompt_text}{cf['footer']}" in text,
                "prompt_wrapper_is_template": obs.prompt_text.startswith(prefix) and obs.prompt_text.endswith(suffix),
                "state_block_recovered": extract_state_block(obs.prompt_text, cfg.prompt_template) == obs.state_text,
                "role_words_in_state_block": bool(re.search(r"<\|im_|\b(system|assistant)\b", obs.state_text)) or cf["start"] in obs.state_text,
                "tokenisation_lossless": tok.decode(ids, skip_special_tokens=False) == text,
                "input_tokens": len(ids),
                "leaks": [p for p in LEAK_PATTERNS if re.search(p, obs.prompt_text, re.I)],
            }
            if r.serializer_id == "json":
                try:
                    obj = json.loads(obs.state_text)
                    chk["json_valid"] = True
                    chk["json_actions"] = obj["actions"]
                    chk["json_frame"] = [obj["origin"]["corner"], obj["axes"]["y_increases_toward"]]
                except (json.JSONDecodeError, KeyError) as e:
                    chk["json_valid"] = False
                    problems.append(f"{rec.state_id} json invalid: {e}")
            facts = r.decode(obs.state_text)
            decoded_sets[r.serializer_id] = facts
            chk["decoded_equals_canonical_plus_legal"] = facts == legal_observation_facts(rec.state)
            deltas = sorted(f for f in r.decode(obs.state_text) if f[0] == "action_delta")
            chk["canonical_deltas_after_decoding"] = deltas  # decoders map y-up back to canonical
            n_closed = cf["turns"]["system"] + cf["turns"]["user"]
            expected = {"im_start_text": n_closed + 1, "im_end_text": n_closed, "im_start_tokens": n_closed + 1,
                        "im_end_tokens": n_closed, "system_turns": cf["turns"]["system"], "user_turns": 1,
                        "assistant_turns": 1, "ends_with_assistant_header": True,
                        "user_content_is_exact_prompt": True, "prompt_wrapper_is_template": True,
                        "state_block_recovered": True, "role_words_in_state_block": False,
                        "tokenisation_lossless": True, "decoded_equals_canonical_plus_legal": True, "leaks": []}
            for k, v in expected.items():
                if chk[k] != v:
                    problems.append(f"{rec.state_id} {ref}: {k}={chk[k]!r} (expected {v!r})")
            rows.append({"state_id": rec.state_id, "serializer": r.qualified_id,
                         "model_input_sha256": hashlib.sha256(text.encode()).hexdigest(), **chk})
        if len(set(decoded_sets.values())) != 1:
            problems.append(f"{rec.state_id}: decoded fact sets differ across serializers")

    # y-up semantics as rendered (frame values), from the JSON rendering of state 0
    yup = get_renderer("json@v2").render(recs[0].state)
    sem = json.loads(yup)
    if sem["actions"] != {"N": {"dx": 0, "dy": 1}, "S": {"dx": 0, "dy": -1}, "E": {"dx": 1, "dy": 0}, "W": {"dx": -1, "dy": 0}}:
        problems.append(f"y-up action semantics wrong: {sem['actions']}")

    smoke = {}
    if args.smoke_run:
        gens = [json.loads(l) for l in open(Path(args.smoke_run) / "generations.jsonl")]
        audit_hash = {(r["state_id"], r["serializer"].split("@")[0]): r["model_input_sha256"] for r in rows}
        matched = [g for g in gens if (g["state_id"], g["serializer_id"]) in audit_hash]
        hash_ok = sum(g["provider_metadata"]["model_input_sha256"] == audit_hash[(g["state_id"], g["serializer_id"])]
                      for g in matched)
        reparsed = [parse_action_final_line(g["raw_output"]) for g in gens]
        parse_consistent = sum(p.ok == g["parse_ok"] and p.action == g["parsed_action"] for p, g in zip(reparsed, gens))
        smoke = {"records": len(gens), "records_with_audited_input": len(matched), "model_input_sha256_equal": hash_ok,
                 "strict_reparse_consistent": parse_consistent,
                 "parse_failures": [{"serializer": g["serializer_id"], "reason": g["parse_failure_reason"],
                                     "stop": g["provider_metadata"]["stop_reason"], "lenient_diagnostic": g["lenient_action"],
                                     "tail": g["raw_output"][-120:]} for g in gens if not g["parse_ok"]]}
        if hash_ok != len(matched) or parse_consistent != len(gens):
            problems.append(f"smoke cross-check failed: {smoke}")

    out = {"config": args.config, "chat_format": args.chat_format, "tokenizer": pre["tokenizer"], "n_states": args.n_states,
           "n_prompts_audited": len(rows), "problems": problems, "passed": not problems, "smoke_cross_check": smoke,
           "input_tokens_by_serializer": {s: [r["input_tokens"] for r in rows if r["serializer"] == s]
                                          for s in sorted({r["serializer"] for r in rows})},
           "rows": rows}
    Path(args.out).write_text(json.dumps(out, indent=2, default=str) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "rows"}, indent=2, default=str))


if __name__ == "__main__":
    main()
