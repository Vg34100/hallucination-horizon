"""Compute a run's content-addressed identity without loading any model (used for launch manifests).

    python reports/phi4_replication/expected_run_id.py configs/phi4/poc_v2_phi4.json
"""

import sys

from state_interface.config import load_config
from state_interface.evaluators.matched_state import experiment_identity, identity_hash, resolve_models, select_states
from state_interface.state_bank import load_state_bank

cfg = load_config(sys.argv[1])
bank, manifest = load_state_bank(cfg.state_bank.path)
assert manifest["config"] == cfg.state_bank.to_dict()
models = resolve_models(cfg, "hf")
ihash = identity_hash(experiment_identity(cfg, models, manifest, select_states(cfg, bank)))
print(ihash, f"{cfg.name}-hf-{ihash[:10]}")
