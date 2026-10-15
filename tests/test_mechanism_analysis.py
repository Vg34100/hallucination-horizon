"""mechanism_analysis/v1 on synthetic generations: a planted labelling effect is detected; a null is not."""

import json
import random

from state_interface.analysis.mechanism import analyze

SERS = [f"{f}_{c}_{l}" for f in ("natural_language", "predicates") for c in ("yup", "ydown") for l in ("bare", "labelled")]


def _write(tmp_path, wa_pred_bare: float, seed: int = 0):
    rng = random.Random(seed)
    lines = []
    for i in range(40):
        opt = "NSEW"[i % 4]
        other_axis = "EW" if opt in "NS" else "NS"
        for ser in SERS:
            p_wrong = wa_pred_bare if ser.startswith("predicates") and ser.endswith("bare") else 0.05
            for k in range(5):
                a = rng.choice(other_axis) if rng.random() < p_wrong else opt
                lines.append({"status": "ok", "state_id": f"s{i}", "serializer_id": ser, "optimal_actions": [opt],
                              "parsed_action": a, "valid_action": True})
    (tmp_path / "generations.jsonl").write_text("".join(json.dumps(l) + "\n" for l in lines))


def test_planted_effect_detected(tmp_path):
    _write(tmp_path, 0.5)
    r = analyze(tmp_path)
    h1 = r["H1_PRIMARY_predicates_label_effect_on_wrong_axis_vertical"]
    assert r["n_vertical"] == 20 and h1["estimate"] > 0.3 and h1["p_one_sided"] < 0.001 and h1["ci95"][0] > 0
    assert r["H3_SECONDARY_label_effect_predicates_minus_nl"]["p_one_sided"] < 0.001


def test_null_not_detected(tmp_path):
    _write(tmp_path, 0.05, seed=1)
    r = analyze(tmp_path)
    assert r["H1_PRIMARY_predicates_label_effect_on_wrong_axis_vertical"]["p_one_sided"] > 0.05
