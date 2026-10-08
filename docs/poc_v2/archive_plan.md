# POC v2 raw-results archive plan

The raw paper results are **not** committed to git (`results/` is ignored, and
`generations.jsonl` for 4,000 reasoning generations is a bulk artifact). This
plan makes them durable, verifiable and tied to the frozen code commit.

## What a run produces

`results/state_interface/poc_v2/<run_id>/`:

| file | role | mutable? |
|---|---|---|
| `config.json` | run identity (+ identity hash), bank manifest, settings | never |
| `states.jsonl` | snapshot of the 200 frozen states | never |
| `prompts.jsonl` | every exact experiment prompt, keyed by `prompt_hash` | never |
| `generations.jsonl` | one record per generation (append-only) | append-only during the run; never edited after |
| `sessions.jsonl` | per-invocation provenance (git commit, env, model load metadata) | append-only |
| `analysis/` | derived; reproducible from the files above | regenerable |

The expected `<run_id>` is recorded in `docs/poc_v2/launch_manifest.json`
(it is content-addressed by the experiment identity).

## Steps after the run completes (before any analysis is shared)

```bash
RUN=results/state_interface/poc_v2/<run_id>
# 1. Freeze: make the raw files read-only.
chmod a-w $RUN/config.json $RUN/states.jsonl $RUN/prompts.jsonl $RUN/generations.jsonl $RUN/sessions.jsonl
# 2. Hash every raw file (sorted, so the manifest is deterministic).
(cd $RUN && find . -path ./analysis -prune -o -type f -print0 | sort -z | xargs -0 sha256sum) > docs/poc_v2/raw_results.SHA256SUMS
# 3. Deterministic archive of the raw files (analysis/ excluded; it is regenerable).
tar --sort=name --mtime='UTC 2026-01-01' --owner=0 --group=0 --numeric-owner --exclude=analysis \
    -czf poc_v2_<run_id>_raw.tar.gz -C results/state_interface/poc_v2 <run_id>
sha256sum poc_v2_<run_id>_raw.tar.gz >> docs/poc_v2/raw_results.SHA256SUMS
# 4. Store the tarball in >= 2 places outside this repository (e.g. external drive
#    and institutional/cloud storage). Record their locations in docs/poc_v2/archive_locations.md.
# 5. Commit ONLY the small manifests (SHA256SUMS, archive_locations.md, and optionally
#    analysis/summary.json + report.md) referencing the frozen code commit.
```

## Verification (anyone, later)

```bash
tar -xzf poc_v2_<run_id>_raw.tar.gz -C /tmp/verify
(cd /tmp/verify/<run_id> && sha256sum -c <(grep -v '_raw.tar.gz' /path/to/repo/docs/poc_v2/raw_results.SHA256SUMS))
git checkout <frozen code commit from launch_manifest.json>
python -m state_interface.cli analyze --run /tmp/verify/<run_id>   # reproduces analysis/ bit-for-bit
```

## Rules

* Never edit or filter `generations.jsonl`. Error records are kept; analysis
  uses the first `ok` record per cell.
* If the run is interrupted, resume with the identical command. The
  content-addressed run id and per-cell seeds make resumption safe; each
  invocation is logged in `sessions.jsonl`.
* Calibration and pilot results under `results/state_interface/` are kept
  as-is. They are design diagnostics, not paper evidence.
