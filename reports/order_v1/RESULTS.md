# Key-order study v1 results

Spec: `docs/order_v1/SPEC.md` (committed before any data). Machine: luso (RTX 3090 Ti, driver 575.57.08), project
venv (torch 2.11.0+cu128, transformers 5.17.0). No rows from any other machine are used.

## Stage A (2026-12-29 17:08 to 2026-12-30 08:52), P1 to P3

Run `si_order_v1_A_qwen14b-hf-a16bc9b9f7`: 6,000/6,000 ok, single load fingerprint `f7daa1e3489477e5`, uninterrupted.
Numbers: `analysis_stageA.json`.

| arm (vs json) | exact excess | 95% CI | Holm p | optimal-rate diff | 95% CI | Holm p |
|---|---|---|---|---|---|---|
| json_keyorder (both factors) | **+0.066** | [0.044, 0.089] | 0.005 | **−0.144** | [−0.188, −0.102] | 0.0005 |
| json_toporder (blocks only) | +0.024 | [0.008, 0.041] | 0.006 | −0.042 | [−0.078, −0.006] | 0.050 |
| json_innerorder (inner swaps only) | **+0.093** | [0.066, 0.123] | 0.005 | **−0.143** | [−0.188, −0.096] | 0.0005 |
| json_perm1 (random blocks) | +0.021 | [0.005, 0.039] | 0.006 | −0.048 | [−0.084, −0.013] | 0.032 |
| json_perm2 (random blocks) | +0.015 | [0.001, 0.029] | 0.022 | −0.036 | [−0.070, −0.005] | 0.050 |

* **P1 (placebo replication): positive.** On new hardware the placebo excess is +0.066 (placebo v1 on the 5080:
  +0.071), and the optimal rate again drops by about 14 points (0.676 to 0.532).
* **P2 (decomposition):** `json_innerorder` **carries** the placebo effect. `json_toporder` does not: its excess is
  significant but only 0.37 of the placebo's, below the pre-registered half. SPEC reading: *small inner swaps matter
  more than block placement.* The inner swaps alone are at least as disruptive as the full placebo.
* **P3 (key-order floor):** +0.044 [0.031, 0.057], range over the 5 variants 0.015 to 0.093. Every reordering moves
  behaviour above sampling noise. Reordering top-level blocks costs about 2 points of excess and 4 of accuracy;
  the inner swaps cost about 9 and 14.

**Exploratory, not tested.** The inner arm reverses `grid` (width/height), `origin` (position/corner), `axes`
(x/y) and every action delta (`dx, dy` → `dy, dx`). All of them touch the coordinate convention. The study cannot
say which swap matters; a likely candidate is y-before-x ordering conflicting with `[x, y]` positions. A follow-up
would vary one inner object at a time.

## Stage B, P4 (formats vs floor)

Running on luso since 2026-12-30 08:55 (`si_order_v1_B_qwen14b-hf-ae1f9f0136`, 3,000 generations).
