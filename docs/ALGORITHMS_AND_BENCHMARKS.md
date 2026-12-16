# Algorithms, Cross-Examination Audit & Reproducible Benchmarks

This document details the mathematical formulations behind all 6 **Wiki2** decision engines, the algorithmic cross-examination audit conducted prior to public release, and reproducible benchmark numbers.

---

## 1. Mathematical Formulations by Engine

| Engine | Bot | State Space | Core Method | Runtime Artifact |
| :--- | :--- | :--- | :--- | :--- |
| **Balık Yapbozu** (`balik`) | `YABBY` | $2^{24} = 16{,}777{,}216$ bitmasks | Closed-form DAG Bellman DP + True Dinkelbach renewal-reward ($\rho^* = E[R]/E[T]$) $\rightarrow$ 2D Conv ResNet distillation + 180° TTA | `yabby.onnx` (681.8 KB) |
| **İmparatorluk Okeyi** (`okey`) | `YANCI` | 24 cards, $S_3$ color-canonical | $S_3$-invariant ConvNet outputting $(E_{\text{rem}}, P(\ge 10k)_{k=1}^{56})$ + Exact Endgame DP ($u \le 6/7$) + 1-ply CRN Expectimax | `yabby_okey.onnx` (1,740.7 KB) + `okey.worker.js` |
| **Kralı Yakala** (`krali-yakala`) | `YARGI` | $\binom{25}{3} = 2{,}300$ five-card triples | Exact joint `(is5, has_flash)` Bayesian belief + exact Shannon entropy gain + exact 1D Knapsack DP (Hand 5) + Non-Peeking CRN Rollouts | `engine.js` + `krali-yakala.worker.js` (29 weights 1:1 with `best_weights.json`) |
| **Kâhin Yarışması** (`kahin`) | `KÂHİN` | 323 canonical $(B, W)$ beliefs, 395,642 memo states | Factorized exact Bayesian belief + Exact Expectimax with score-difference clamping & target-coin pruning + 80-entry opening table | `engine.js` + `opening_table.json` + `kahin.worker.js` |
| **Yutnori** (`yutnori`) | `YAZGI` | $190{,}474$ canonical board states $\times 21 \times 31$ | Layered GPU Bellman MDP with extra-throw contraction fixed points $\rightarrow$ distilled MLP value net + 1-step exact lookahead | `yabby_yutnori.onnx` (1,695.7 KB) + `engine.js` (`prob_config.json` 1:1) |
| **Canavar Üçlüsü** (`canavar-uclusu`) | `YANKI` | 715 canonical `(u, s1, s2, s3)` turn-start states, 6,159 intra-turn nodes | Exact canonical Bellman DP solving `min_turns`, `gold` ($\le 16$), and `silver` ($\le 24$) in $< 0.7\text{ s}$ | `engine.js` (0 external weights) |

---

## 2. Algorithmic Cross-Examination & Calibration Log

Before public release, all 6 engines were cross-examined line-by-line across their mathematical formulations, Python reference code, and JavaScript/ONNX web implementations. The following discrepancies were identified and calibrated:

### Fixed & Calibrated Issues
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

### Documented Modeling Simplifications (Intentional)
- **`yutnori` Markovian Back-do & PC Heuristic Table:** `NEXT_POS` maps Back-do from junction `22 -> 21` and `15 -> 14` (stateless Markov reduction), and `_DIST_TO_FINISH` in `pc_ai.py` / `engine.js` is intentionally kept 1:1 frozen with the distilled `yabby_yutnori.onnx` training distribution.
- **`balik` Deluxe (`d=1`) Layer:** `solve_dp.py` solves the exact `d=1` Deluxe timing layer (`V_renewal_deluxe`), while the lightweight 681 KB `yabby.onnx` distills the `d=0` core policy (Deluxe placement transitions to `d=0` cleanly).

---

## 3. Reproducible Benchmark Results

### A. Quick One-Command Verification (`scripts/run_benchmarks.py --mode quick`)

Run locally on any machine to reproduce `benchmarks/reproducible_summary.json` (reports mean $\pm \text{SE}$ and SHA-256 model checksums):

```bash
python scripts/run_benchmarks.py --mode quick
```

| Engine | Bot | Seed | Games | Primary Metric (Measured $\pm \text{SE}$) | Exact Analytical / Reference |
| :--- | :--- | :--- | ---: | :--- | :--- |
| **Balık Yapbozu** | `YABBY` | `42` | 300 | **14.96 ± 0.33** moves · **18.0 ± 2.2%** Gold L · **141.7 ± 4.6** op/1k | $15.57$ moves · $19.16\%$ Gold L · $135.08$ op/1k¹ |
| **İmparatorluk Okeyi** | `YANCI` | `42` | 100 | `p_silver`: **77.0 ± 4.2%** Silver+ · `p_gold`: **11.0 ± 3.1%** Gold | Hybrid Fast (`u<=6` Exact DP) |
| **Kralı Yakala** | `YARGI` | `2026` | 1,000 | `p_gold`: **42.4 ± 1.6%** Gold · **515.9 ± 3.5** avg · **85.5 ± 1.1%** Silver+ | Post-Trapped-K fix (Fast mode) |
| **Kâhin Yarışması** | `KÂHİN` | `0..499` | 1,000 | NPC-starts: **5.592** coins (**60.8 ± 2.2%** win) · Combined: **5.078** | Exact root: **5.5884** (NPC) / **4.5970** (Player) |
| **Yutnori** | `YAZGI` | `20261214` | 400 | `onnx_gold`: **34.0 ± 2.4%** Gold · `onnx_silver`: **78.5 ± 2.1%** Silver+ | Exact MDP root: **36.35%** Gold / **79.30%** Silver+ |
| **Canavar Üçlüsü** | `YANKI` | `0..999` | 1,000 | **85.3 ± 1.1%** Gold · **100.0%** Silver+ · **15.921** turns | Exact DP: **85.19%** Gold · **100.0%** Silver+ · **15.910** |

¹ *Balık Yapbozu N=300 note:* `scripts/run_benchmarks.py` averages **all** 300 completed boards (including the 6% exceeding 24 moves — no survivor bias). Because board completion moves have a heavy right tail ($\sigma \approx 5.65$), the 300-game sample (`14.963 ± 0.326`, 95% CI `[14.32, 15.60]`) sits at $z = -1.85$ relative to the exact analytical mean (`15.568`) and the 2,000-game ONNX+TTA mean (`15.69`) purely from finite-sample variance.

### B. Published ONNX Model Checksums (SHA-256) & Regeneration Compute Budget

| Model File | Size | SHA-256 | Training / Tablebase Compute Budget |
| :--- | ---: | :--- | :--- |
| `web/events/balik/yabby.onnx` | 681.8 KB | `2a1a06ed081f127036dfd3a6478d00de022b58da953f1929ce26492163c744e4` | $2^{24}$ exact DP tablebase (~2.7 GB): ~8–12 GB VRAM, ~2–5 min on consumer CUDA GPU; distillation ~15–25 min |
| `web/events/okey/yabby_okey.onnx` | 1,740.7 KB | `886c147435a41365b67e9fe720737ea8a6e73a1b1104911b443b9053d35a9476` | Vectorized self-play RL + value calibration: ~4–8 GB VRAM, ~30–60 min on consumer CUDA GPU |
| `web/events/yutnori/yabby_yutnori.onnx` | 1,695.7 KB | `2071386b4699760fe3c80ecb9dc03499af5c4154cf0bf0cb68dba5b84474a8ea` | 190,474-state layered Bellman MDP (~17s/objective on CUDA GPU, ~1–2 min CPU) + distillation (~5–10 min CUDA GPU) |

### C. Full Large-Sample Benchmarks (Reproducible via Engine Scripts)

Large-sample evaluation reports can be regenerated locally via `python scripts/run_benchmarks.py --mode full` or the per-engine scripts (`engines/okey/benchmark_hybrid.py`, `engines/krali_yakala/benchmark.py`, `engines/kahin/benchmark.py`, `engines/yutnori/benchmark.py`, `engines/yutnori/onnx_eval.py`, `engines/canavar_uclusu/benchmark.py`):

| Engine | Sample Size | Seed | Key Result | Paired Reference / Baseline |
| :--- | ---: | :--- | :--- | :--- |
| **Balık Yapbozu** (`YABBY`) | 2,000 | `42` | ONNX+TTA: **15.69** moves, **18.45%** Gold L, **133.27** op/1k | Exact DP uint16: **15.67** moves, **133.73** op/1k |
| **İmparatorluk Okeyi** (`YANCI`) | 2,000 | `42` | Hybrid Deep: **12.60%** Gold (`p_gold`), **78.55%** Silver+ (`p_silver`), **326.45** avg (`e_rem`) | Pure 0-Ply: **12.35%** Gold, **77.05%** Silver+, **324.08** avg |
| **Kralı Yakala** (`YARGI`) | 20,000 (Fast) / 2,000 (Deep) | `2026` / `42` | Deep `p_gold`: **47.05%** Gold, **525.64** avg · Deep `max_score`: **527.44** avg | Market Ref: **44.8%** Gold, **525.0** avg |
| **Kâhin Yarışması** (`KÂHİN`) | 100,000 CRN | `0..49999` | NPC-starts: **5.5872** coins (**61.61%** win); `K=5`: **69.61%** win | Random: **4.6011** coins (**38.68%** win) |
| **Yutnori** (`YAZGI`) | 20,000 CRN | `20261214` | ONNX: **35.78%** Gold, **79.35%** Silver+ *(paired CRN gap: **0.165 pp** Gold / **0.085 pp** Silver+)*² | Paired Exact MDP (20k CRN): **35.94%** Gold, **79.44%** Silver+ · Heuristic Basic (50k): **10.09%** Gold, **52.87%** Silver+ |
| **Canavar Üçlüsü** (`YANKI`) | 50,000 CRN | `0..49999` | Exact DP: **85.21%** Gold, **100.00%** Silver+, **15.9095** turns | Naive Memory: **0.03%** Gold, **17.9725** turns |

² *Yutnori analytical root vs. paired 20k CRN:* The analytical Exact Bellman MDP root values are **36.35%** Gold and **79.30%** Silver+ (50k CRN Exact MDP: **36.11%** Gold, **79.28%** Silver+). On the paired 20,000-game CRN run (`seed=20261214`, identical roll trajectories), Exact MDP achieves **35.94%** Gold (`± 0.34%` SE) vs. ONNX **35.78%** (`0.35775`) — an exact paired distillation gap of **0.165 pp** (Gold) and **0.085 pp** (`79.435% - 79.350%`, Silver+). Comparing `35.78%` directly against the analytical expectation `36.35%` (`0.57 pp`) mixes finite-sample noise with distillation error.
