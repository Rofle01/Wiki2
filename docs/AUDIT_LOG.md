# Pre-Release Cross-Examination & Calibration Log

Before public release, all 6 engines were checked line-by-line across their mathematical formulations, Python reference code, and JavaScript/ONNX web implementations. This log preserves the discrepancies identified and fixed during that audit, along with intentional modeling simplifications.

---

## Fixed & Calibrated Issues

1. **`krali-yakala` — Trapped-King Reveal Omission (`engines/krali_yakala/solver.py` & `web/events/krali-yakala/engine.js`):**
   - *Finding:* During Hand-5 risky cell evaluation when the King is unknown, hitting a trap burns the `5` card **but still reveals the cell's value**. If the revealed cell is the King (`p_val_trap[u][KING_VAL]`), Hand `K` immediately captures it for `+100 + bingo(u)`. Both Python and JS previously fell through to an un-updated King guess.
   - *Fix:* Split the `p_trap` branch into `p_k_trap` (guaranteed King capture) and `p_trap - p_k_trap` identically in both Python and JS.

2. **`krali-yakala` — Singleton Belief Filter Edge Case (`engines/krali_yakala/rules.py`):**
   - *Finding:* `ExactBeliefEngine.filter_indices_step` returned early when `candidate_indices.size <= 1`, skipping validation of an inconsistent observation on a singleton belief.
   - *Fix:* Guard changed to `candidate_indices.size == 0`.

3. **`canavar-uclusu` — Silver DP Bellman Inconsistency & Benchmark Clamp (`engines/canavar_uclusu/solver.py`, `benchmark.py`):**
   - *Finding:* `_solve_silver` overwrote `cur[sid][1]` with `v_gold[t][sid][0]` for every `t <= 16` instead of only setting the `t == 16` boundary, and `make_dp_policy` clamped `silver` `turns_used` at `GOLD_MAX_TURNS + 1` (17) instead of `SILVER_MAX_TURNS + 1` (25).
   - *Fix:* Restricted boundary injection strictly to `t == GOLD_MAX_TURNS` and fixed the `silver` turn clamp.

4. **`canavar-uclusu` — Web UI `min_turns` Gold Display & Keyboard Guard (`web/events/canavar-uclusu/engine.js`, `index.html`):**
   - *Finding:* `min_turns` mode always returned `0.0%` Gold probability to the UI, and pressing keys `1–9` in Solver mode bypassed `remainingUnknown > 0` checks (capable of triggering `Invalid counts`).
   - *Fix:* Exposed real `vGoldP` in `_turnStartVal` (without altering `min_turns` ordering) and added `remainingUnknown > 0` guard in `onPaletteSelect`.

5. **`balik` — Transitive Tie-Break Drift & CPU Safety (`web/events/balik/index.html`, `engines/balik/dp_solver/solve_dp.py`, `train_distill.py`):**
   - *Finding:* JS used a single-pass tie-break that mutated `bestScore` downward on ties (allowing transitive drift), `solve_dp.py` called `torch.cuda.synchronize()` unconditionally on CPU, and `train_distill.py` lacked fixed random seeds.
   - *Fix:* Aligned JS to the exact two-pass global-max tie-break used in Python, guarded all CUDA calls, parameterized `v_d0_t24_gpu`, and added deterministic seeding (`seed=42`).

6. **`okey` — Non-Deterministic Benchmark Seed & Broken Artifact Paths (`engines/okey/benchmark_hybrid.py`):**
   - *Finding:* `4200 + hash(objective) % 1000` varied across Python processes due to `PYTHONHASHSEED`, and default model paths pointed to pre-refactor `engines/okey/`.
   - *Fix:* Replaced `hash(objective)` with fixed `OBJECTIVE_SEED_OFFSETS` and wired CLI/default paths to `web/events/okey/yabby_okey.onnx` and `artifacts/okey/`.

7. **`kahin` — Main-Thread Freeze on `target_11`/`target_12` & Unreachable `1/2/3` Shortcuts (`web/events/kahin/index.html`):**
   - *Finding:* `shouldUseWorker` assumed any `r >= 8` query hit `opening_table.json`, even though `opening_table.json` only stores `target_ks = 4..10`; selecting `target_11`/`target_12` ran depth-9 Expectimax synchronously on the UI thread. Also, the `0–8` card keydown handler swallowed `1/2/3` before the `W/D/L` outcome handler.
   - *Fix:* Verified table key presence before bypassing the Web Worker, prioritized `1/2/3` outcome keys when awaiting a round result, fixed the `/18` max-coin progress bar scale, and anchored `benchmark.py` output to repo root.

8. **`yutnori` — Shared-Destination Click Overwrite & Per-Game CRN Isolation (`web/events/yutnori/index.html`, `engines/yutnori/benchmark.py`, `onnx_eval.py`):**
   - *Finding:* When two pieces shared a destination square, the second piece overwrote `dNode.onclick` even if the first piece was `bestAct`. In Python CRN benchmarks, extending a shared `rng` stream past 120 draws shifted subsequent games.
   - *Fix:* Prioritized `bestAct` when binding shared destination squares, switched to independent per-game `default_rng(seed + g_idx)` streams, and aligned single-action ONNX value reporting with JS.

---

## Intentional Modeling Simplifications

- **`yutnori` Markovian Back-do & PC Heuristic Table:** `NEXT_POS` maps Back-do from junction `22 -> 21` and `15 -> 14` (stateless Markov reduction), and `_DIST_TO_FINISH` in `pc_ai.py` / `engine.js` is intentionally kept 1:1 frozen with the distilled `yabby_yutnori.onnx` training distribution.
- **`balik` Deluxe (`d=1`) Layer:** `solve_dp.py` solves the exact `d=1` Deluxe timing layer (`V_renewal_deluxe`), while the lightweight 681.8 KB `yabby.onnx` distills the `d=0` core policy (Deluxe placement transitions to `d=0` cleanly).
