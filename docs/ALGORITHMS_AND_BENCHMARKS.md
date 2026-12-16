# Algorithms & Reproducible Benchmarks

Mathematical formulations, solver architectures, ONNX checksums, and reproducible benchmark results for all 6 **Wiki2** engines.

For the pre-release line-by-line audit and calibration history, see [AUDIT_LOG.md](AUDIT_LOG.md).

---

## 1. Engine Summaries (Problem / Approach / Result)

### Fish Jigsaw (`balik` — `YABBY`)
- **Problem:** Fill a 4x6 grid with randomly drawn polyominoes while maximizing chest openings per move (long-run farm) or single-board Gold L probability (`<= 10` moves).
- **Approach:** Closed-form DAG Bellman DP over $2^{24} = 16{,}777{,}216$ bitmasks with True Dinkelbach renewal-reward optimization ($\rho^* = E[R]/E[T] = 0.1350808$), compressed into a 2D Conv ResNet ONNX model (`yabby.onnx`, 681.8 KB) with 180° rotational Test-Time Augmentation (TTA).
- **Result:** Exact analytical optimum is $15.5677$ moves, $19.16\%$ Gold L, and $135.08$ openings/1k chests. `yabby.onnx` achieves $15.69$ moves, $18.45\%$ Gold L, and $133.27$ openings/1k chests over 2,000 games (`seed=42`).

### Okey Card (`okey` — `YANCI`)
- **Problem:** Score runs and sets from a 24-card deck (3 colors × 8 values) under unknown future draws, targeting `Gold` ($\ge 400$), `Silver+` ($\ge 300$), or maximum expected score.
- **Approach:** $S_3$ color-permutation-invariant ConvNet (`yabby_okey.onnx`, 1,740.7 KB) predicting remaining expected score and 56-threshold survival CDF $(E_{\text{rem}}, P(\ge 10k)_{k=1}^{56})$, paired with Exact Endgame DP for $u \le 6$ (fast) or $u \le 7$ (deep) and 1-ply CRN Expectimax in `okey.worker.js`.
- **Result:** Hybrid Deep reaches $12.60\%$ Gold (`p_gold`), $78.55\%$ Silver+ (`p_silver`), and $326.45$ avg score (`e_rem`) over 2,000 games (`seed=42`), up from $12.35\%$ / $77.05\%$ / $324.08$ for pure 0-ply.

### Catch the King (`krali-yakala` — `YARGI`)
- **Problem:** Reveal a hidden 5×5 board (containing `1..5` and the King `K`) using sequential 5-card hands while avoiding traps (`5` adjacent to `5`) and maximizing bingo/King points.
- **Approach:** Exact joint `(is5, has_flash)` Bayesian belief over $\binom{25}{3} = 2{,}300$ five-card triples, exact Shannon entropy information gain, exact 1D Knapsack DP for Hand-5 optimal stopping (including trapped-King reveal), and Non-Peeking CRN Rollouts in `krali-yakala.worker.js` (`engine.js`, 29 weights 1:1 with `best_weights.json`).
- **Result:** Deep `p_gold` scores $47.05\%$ Gold ($\ge 550$) and $525.64$ avg; Deep `max_score` reaches $527.44$ avg (`N=2,000`, `seed=42`). Fast mode runs in $<1\text{ ms/move}$ at $42.4\%$ Gold / $85.5\%$ Silver+ (`N=1,000`, `seed=2026`).

### Seer Contest (`kahin` — `KÂHİN`)
- **Problem:** Outscore the NPC in a 9-round hidden-card comparison game with partial card-color observations (Black/White) and target coin thresholds (`K=4..12`).
- **Approach:** Factorized exact Bayesian belief over 323 canonical $(B, W)$ subsets (395,642 memo states), Exact Expectimax with score-difference clamping and target-coin pruning, and a precomputed 80-entry `opening_table.json` (`engine.js` + `kahin.worker.js`).
- **Result:** Over 100,000 CRN games, NPC-starts averages $5.5872$ coins ($61.61\%$ win rate vs. $38.68\%$ random), and `target_coins K=5` reaches $69.61\%$ win rate. When the player starts, all 9 cards are mathematically equivalent by the Exchangeability Theorem (avg $4.5970$ coins).

### Yutnori (`yutnori` — `YAZGI`)
- **Problem:** Beat the PC opponent on the Yutnori board while hitting score targets (`Gold` $\ge 220$, `Silver` $\ge 150$) across dice-menu boosts, captures (Job-gi), stacking (Up-gi), and Back-do moves.
- **Approach:** Layered GPU Bellman MDP solved over $190{,}474$ canonical board states ($\times 21 \times 31$) with extra-throw contraction fixed points, compressed into an MLP ONNX model (`yabby_yutnori.onnx`, 1,695.7 KB) paired with 1-step exact lookahead (`engine.js`, `prob_config.json` 1:1).
- **Result:** Over 20,000 paired CRN games (`seed=20261214`), ONNX achieves $35.78\%$ Gold and $79.35\%$ Silver+ vs. Exact MDP $35.94\%$ / $79.44\%$ (a paired gap of $0.165\text{ pp}$ Gold and $0.085\text{ pp}$ Silver+).

### Monster Trio (`canavar-uclusu` — `YANKI`)
- **Problem:** Clear 9 face-down monster trios (27 cards) in as few turns as possible, targeting `Gold` ($\le 16$ turns) or `Silver` ($\le 24$ turns).
- **Approach:** Exact canonical Bellman DP over 715 `(u, s1, s2, s3)` turn-start states and 6,159 intra-turn nodes (`engine.js`, zero learned weights).
- **Result:** Analytical exact optimum is $15.9103$ turns, $85.19\%$ Gold, and $100.00\%$ Silver+. Verified over 50,000 CRN games at $85.21\%$ Gold, $100.00\%$ Silver+, and $15.9095$ turns (vs. $0.03\%$ Gold / $17.9725$ turns for naive memory).

---

## 2. Mathematical Formulations Summary

| Engine | Bot | State Space | Core Method | Runtime Artifact |
| :--- | :--- | :--- | :--- | :--- |
| **Fish Jigsaw** (`balik`) | `YABBY` | $2^{24} = 16{,}777{,}216$ bitmasks | Closed-form DAG Bellman DP + True Dinkelbach renewal-reward ($\rho^* = E[R]/E[T]$) $\rightarrow$ 2D Conv ResNet + 180° TTA | `yabby.onnx` (681.8 KB) |
| **Okey Card** (`okey`) | `YANCI` | 24 cards, $S_3$ color-canonical | $S_3$-invariant ConvNet outputting $(E_{\text{rem}}, P(\ge 10k)_{k=1}^{56})$ + Exact Endgame DP ($u \le 6/7$) + 1-ply CRN Expectimax | `yabby_okey.onnx` (1,740.7 KB) + `okey.worker.js` |
| **Catch the King** (`krali-yakala`) | `YARGI` | $\binom{25}{3} = 2{,}300$ five-card triples | Exact joint `(is5, has_flash)` Bayesian belief + exact Shannon entropy gain + exact 1D Knapsack DP (Hand 5) + Non-Peeking CRN Rollouts | `engine.js` + `krali-yakala.worker.js` (29 weights 1:1 with `best_weights.json`) |
| **Seer Contest** (`kahin`) | `KÂHİN` | 323 canonical $(B, W)$ beliefs, 395,642 memo states | Factorized exact Bayesian belief + Exact Expectimax with score-difference clamping & target-coin pruning + 80-entry opening table | `engine.js` + `opening_table.json` + `kahin.worker.js` |
| **Yutnori** (`yutnori`) | `YAZGI` | $190{,}474$ canonical board states $\times 21 \times 31$ | Layered GPU Bellman MDP with extra-throw contraction fixed points $\rightarrow$ MLP value net + 1-step exact lookahead | `yabby_yutnori.onnx` (1,695.7 KB) + `engine.js` (`prob_config.json` 1:1) |
| **Monster Trio** (`canavar-uclusu`) | `YANKI` | 715 canonical `(u, s1, s2, s3)` turn-start states, 6,159 intra-turn nodes | Exact canonical Bellman DP solving `min_turns`, `gold` ($\le 16$), and `silver` ($\le 24$) in $< 0.7\text{ s}$ | `engine.js` (0 external weights) |

---

## 3. Reproducible Benchmark Results

### A. Quick One-Command Verification (`scripts/run_benchmarks.py --mode quick`)

Run locally on any machine to reproduce `benchmarks/reproducible_summary.json` (reports mean $\pm \text{SE}$ and SHA-256 model checksums):

```bash
python scripts/run_benchmarks.py --mode quick
```

| Engine | Bot | Seed | Games | Primary Metric (Measured $\pm \text{SE}$) | Exact Analytical / Reference |
| :--- | :--- | :--- | ---: | :--- | :--- |
| **Fish Jigsaw** | `YABBY` | `42` | 300 | **14.96 ± 0.33** moves · **18.0 ± 2.2%** Gold L · **141.7 ± 4.6** op/1k | $15.57$ moves · $19.16\%$ Gold L · $135.08$ op/1k¹ |
| **Okey Card** | `YANCI` | `42` | 100 | `p_silver`: **77.0 ± 4.2%** Silver+ · `p_gold`: **11.0 ± 3.1%** Gold | Hybrid Fast (`u<=6` Exact DP) |
| **Catch the King** | `YARGI` | `2026` | 1,000 | `p_gold`: **42.4 ± 1.6%** Gold · **515.9 ± 3.5** avg · **85.5 ± 1.1%** Silver+ | Post-Trapped-K fix (Fast mode) |
| **Seer Contest** | `KÂHİN` | `0..499` | 1,000 | NPC-starts: **5.592** coins (**60.8 ± 2.2%** win) · Combined: **5.078** | Exact root: **5.5884** (NPC) / **4.5970** (Player) |
| **Yutnori** | `YAZGI` | `20261214` | 400 | `onnx_gold`: **34.0 ± 2.4%** Gold · `onnx_silver`: **78.5 ± 2.1%** Silver+ | Exact MDP root: **36.35%** Gold / **79.30%** Silver+ |
| **Monster Trio** | `YANKI` | `0..999` | 1,000 | **85.3 ± 1.1%** Gold · **100.0%** Silver+ · **15.921** turns | Exact DP: **85.19%** Gold · **100.0%** Silver+ · **15.910** |

¹ *Fish Jigsaw N=300 note:* `scripts/run_benchmarks.py` averages **all** 300 completed boards (including the 6% exceeding 24 moves — no survivor bias). Because board completion moves have a heavy right tail ($\sigma \approx 5.65$), the 300-game sample (`14.963 ± 0.326`, 95% CI `[14.32, 15.60]`) sits at $z = -1.85$ relative to the exact analytical mean (`15.568`) and the 2,000-game ONNX+TTA mean (`15.69`) purely from finite-sample variance.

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
| **Fish Jigsaw** (`YABBY`) | 2,000 | `42` | ONNX+TTA: **15.69** moves, **18.45%** Gold L, **133.27** op/1k | Exact DP uint16: **15.67** moves, **133.73** op/1k |
| **Okey Card** (`YANCI`) | 2,000 | `42` | Hybrid Deep: **12.60%** Gold (`p_gold`), **78.55%** Silver+ (`p_silver`), **326.45** avg (`e_rem`) | Pure 0-Ply: **12.35%** Gold, **77.05%** Silver+, **324.08** avg |
| **Catch the King** (`YARGI`) | 20,000 (Fast) / 2,000 (Deep) | `2026` / `42` | Deep `p_gold`: **47.05%** Gold, **525.64** avg · Deep `max_score`: **527.44** avg | Market Ref: **44.8%** Gold, **525.0** avg |
| **Seer Contest** (`KÂHİN`) | 100,000 CRN | `0..49999` | NPC-starts: **5.5872** coins (**61.61%** win); `K=5`: **69.61%** win | Random: **4.6011** coins (**38.68%** win) |
| **Yutnori** (`YAZGI`) | 20,000 CRN | `20261214` | ONNX: **35.78%** Gold, **79.35%** Silver+ *(paired CRN gap: **0.165 pp** Gold / **0.085 pp** Silver+)*² | Paired Exact MDP (20k CRN): **35.94%** Gold, **79.44%** Silver+ · Heuristic Basic (50k): **10.09%** Gold, **52.87%** Silver+ |
| **Monster Trio** (`YANKI`) | 50,000 CRN | `0..49999` | Exact DP: **85.21%** Gold, **100.00%** Silver+, **15.9095** turns | Naive Memory: **0.03%** Gold, **17.9725** turns |

² *Yutnori analytical root vs. paired 20k CRN:* The analytical Exact Bellman MDP root values are **36.35%** Gold and **79.30%** Silver+ (50k CRN Exact MDP: **36.11%** Gold, **79.28%** Silver+). On the paired 20,000-game CRN run (`seed=20261214`, identical roll trajectories), Exact MDP achieves **35.94%** Gold (`± 0.34%` SE) vs. ONNX **35.78%** (`0.35775`) — an exact paired distillation gap of **0.165 pp** (Gold) and **0.085 pp** (`79.435% - 79.350%`, Silver+). Comparing `35.78%` directly against the analytical expectation `36.35%` (`0.57 pp`) mixes finite-sample noise with distillation error.
