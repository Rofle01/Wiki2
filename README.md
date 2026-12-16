# Wiki2 — Metin2 Event Decision Engines

**English** | [Türkçe](README.tr.md)

[![CI](https://github.com/Rofle01/Wiki2/actions/workflows/ci.yml/badge.svg)](https://github.com/Rofle01/Wiki2/actions/workflows/ci.yml)
[![License: MIT (Code & Models)](https://img.shields.io/badge/License-MIT%20(Code%20%26%20Models)-blue.svg)](LICENSE)
[![Live Demo](https://img.shields.io/badge/Live%20Demo-Open%20App-ef4444.svg)](https://yabby-2uh.pages.dev)

> **100% client-side, zero-backend decision engines for 6 Metin2 minigames.**
> Exact Dynamic Programming, Exact Bayesian belief tracking, Expectimax, and distilled ONNX neural value networks running locally in the browser via WebAssembly and Web Workers.

**[▶ Open Live Demo](https://yabby-2uh.pages.dev)** · [Algorithms & Benchmarks](docs/ALGORITHMS_AND_BENCHMARKS.md) · [Changelog](CHANGELOG.md) · [License Scope & Notices](THIRD_PARTY_NOTICES.md)

<p align="center">
  <img src="docs/screenshots/home.png" alt="Wiki2 landing showcase" width="49%" />
  <img src="docs/screenshots/solver-balik.png" alt="Balik Yapbozu ONNX live solver" width="49%" />
</p>

---

## Core Design Principles

- **Zero Backend & Zero Telemetry:** Every calculation runs locally in the user's browser; no game states or user inputs ever leave the client.
- **Read-Only, Out-of-Client Helper:** Does not hook into the game process, read memory, or send automated clicks/macros. Players enter or mirror the board state manually and receive optimal move recommendations.
- **Clear Separation of Exact vs. Approximate Solvers:**
  - **Exact Solvers** (*Canavar Üçlüsü*, *Kâhin Yarışması*, and *Kralı Yakala* belief/endgame layers) compute exact Bellman DP / exact Bayesian posteriors with zero learned weights.
  - **Distilled Neural Approximations** (*Balık Yapbozu*, *İmparatorluk Okeyi*, *Yutnori*) compress large GPU DP/RL value tables into `< 1.8 MB` ONNX models, paired with exact endgame DP or 1-step exact lookahead and evaluated empirically via Common Random Numbers (CRN).
- **Verified Python ↔ Browser Runtime Parity:** CI executes both the Python reference engines and the production browser JS scripts (`web/events/*/engine.js`) via Node.js (`tests/test_js_python_parity.py`) alongside ONNX/manifest integrity checks.

---

## 6 Active Engines & Reproducible Benchmarks

| Event | Engine | Method (Exact vs. Distilled) | Web Footprint | Large-Sample CRN Benchmark | Quick Reproducible Check (`± SE`, `scripts/run_benchmarks.py --mode quick`) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Fish Jigsaw** (`balik`) | `YABBY` | $2^{24}$ GPU Exact DP + True Dinkelbach ($\rho^* = 0.1350808$) $\rightarrow$ distilled ConvResNet ONNX + 180° TTA | 681.8 KB ONNX | **15.69** moves · **18.45%** Gold L · **133.27** op/1k *(N=2k, seed=42)* | N=300: **14.96 ± 0.33** moves · **18.0 ± 2.2%** Gold L · **141.7 ± 4.6** op/1k¹ |
| **Okey Card** (`okey`) | `YANCI` | $S_3$ color-canonical ConvNet ONNX + Exact Endgame DP ($u \le 6/7$) + 1-ply CRN Expectimax | 1.74 MB ONNX | Deep: **12.60%** Gold ($\ge 400$) · **78.55%** Silver+ ($\ge 300$) · **326.45** avg *(N=2k, seed=42)* | N=100 (Fast): **77.0 ± 4.2%** Silver+ (`p_silver`) · **11.0 ± 3.1%** Gold (`p_gold`) |
| **Catch the King** (`krali-yakala`) | `YARGI` | Exact $\binom{25}{3}=2{,}300$ triple Bayes + Shannon entropy + Hand-5 1D Knapsack DP + CRN rollout | Pure JS + Worker | Deep `p_gold`: **47.05%** Gold ($\ge 550$), **525.64** avg · `max`: **527.44** avg *(N=2k, seed=42)* | N=1k (Fast): **42.4 ± 1.6%** Gold · **515.9 ± 3.5** avg · **85.5 ± 1.1%** Silver+ |
| **Seer Contest** (`kahin`) | `KÂHİN` | 323 canonical belief states + Exact Expectimax + 80-entry opening table | Pure JS + 1 KB JSON | NPC starts: **5.587** coins (**61.61%** win) · `K=5`: **69.61%** win *(N=100k CRN)* | N=1k: **5.592** coins (**60.8 ± 2.2%** win, NPC starts) · **5.078** combined |
| **Yutnori** (`yutnori`) | `YAZGI` | 190,474-state layered Bellman MDP $\rightarrow$ distilled ONNX + 1-step exact lookahead | 1.70 MB ONNX | ONNX: **35.78%** Gold · **79.35%** Silver+ *(paired 20k CRN Exact MDP: 35.94% / 79.44%, gap **0.165 / 0.085 pp**)*² | N=400: **78.5 ± 2.1%** Silver+ (`onnx_silver`) · **34.0 ± 2.4%** Gold (`onnx_gold`) |
| **Monster Trio** (`canavar-uclusu`) | `YANKI` | 715 canonical states / 6,159 intra-turn nodes Exact Bellman DP | Pure JS (0 weights) | Exact DP: **85.21%** Gold ($\le 16$ turns) · **100.00%** Silver+ · **15.910** turns *(N=50k CRN)* | N=1k: **85.3 ± 1.1%** Gold · **100.0%** Silver+ · **15.921** avg turns *(exact: 15.910)* |

¹ *Balık Yapbozu (`14.96 ± 0.33` vs. `15.69`):* `run_benchmarks.py` averages **all** 300 completed games (no survivor bias). Because board moves have a heavy right tail ($\sigma \approx 5.65$), the 300-game 95% CI (`[14.32, 15.60]`) overlaps the exact analytical mean (`15.57`) and 2k-game mean (`15.69`) purely from finite-sample variance ($z = -1.85$).
² *Yutnori (`0.165 pp` paired CRN vs. `36.35%` analytical root):* The analytical Exact MDP root is **36.35%** Gold / **79.30%** Silver+. On the paired 20k CRN trajectories (`seed=20261214`), Exact MDP scores **35.94%** Gold / **79.44%** Silver+ vs. ONNX **35.78%** / **79.35%** — a true paired distillation gap of **0.165 pp** (Gold) and **0.085 pp** (Silver+).

> Full mathematical formulations, calibration logs, SHA-256 model checksums, and per-engine methodology are documented in [docs/ALGORITHMS_AND_BENCHMARKS.md](docs/ALGORITHMS_AND_BENCHMARKS.md) and [benchmarks/reproducible_summary.json](benchmarks/reproducible_summary.json).

---

## Using the Solvers (Zero Install)

Open the **[Live Demo](https://yabby-2uh.pages.dev)** in any modern desktop or mobile browser. Every solver offers a **Solver Mode** (live companion alongside the game) and a **Play / Simulation Mode** (practice with move-quality feedback):

- **Choose your objective per event:**
  - **Fish Jigsaw (`YABBY`):** `Farm (R - ρ·t)` for maximum chests/hour over long sessions; `EV` for maximum single-board payout.
  - **Okey Card (`YANCI`):** `Fast (0-Ply + Exact DP)` for quick turns; `Deep (1-Ply Expectimax + u≤7 Exact DP)` for critical hands (`Gold ≥400`, `Silver ≥300`, `Max Score`, `500+`).
  - **Catch the King (`YARGI`):** `Fast` (<1 ms) for rapid farming; `Deep (CRN Rollout)` on high-stakes Gold Chest turns.
  - **Seer Contest (`KÂHİN`):** `Max Coins` for long-run coin yield or `Target Coins (K=4..12)` for threshold chasing. *(When the player starts, all 9 cards are mathematically equivalent by the Exchangeability Theorem.)*
  - **Yutnori (`YAZGI`):** `Gold` (220+) or `Silver` (150+); recommends both the **dice menu boost** and the **piece move**.
  - **Monster Trio (`YANKI`):** `Gold` ($\le 16$ turns) or `Min Turns`; enter revealed cards via keyboard keys `1–9`.
- **Keyboard shortcuts:** Displayed in the bottom-left dock of every solver (`Z`/Backspace undo, `Esc` new game, `T` Alchemy theme, `M` audio).

---

## Local Development & Verification

### 1. Install Dependencies

**Linux / macOS:**
```bash
python3 -m venv .venv
source .venv/bin/activate
# Optional: install CPU-only PyTorch first to avoid pulling multi-GB CUDA wheels
pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.2.0"
pip install -r requirements.txt
```

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

> **Optional dependency groups (`pyproject.toml`):** If you only need lightweight ONNX inference without PyTorch, use `pip install -e ".[eval]"`. Available extras: `[eval]`, `[train]`, `[dev]`.

### 2. Run Tests, Linting & Benchmarks

```bash
# 1. Static manifest, asset, _headers, and Python-JS constant sync validator
python scripts/validate_site.py

# 2. Full unit test suite + live Node.js <-> Python runtime parity tests
pytest -q

# 3. Linting
ruff check engines scripts tests

# 4. Reproducible 6-engine benchmark runner (updates benchmarks/reproducible_summary.json)
python scripts/run_benchmarks.py --mode quick
# Larger sample sizes:
python scripts/run_benchmarks.py --mode full

# 5. Local static preview server (http://localhost:8080/)
python scripts/serve_local.py
```

---

## Repository Layout

```text
.
├── .github/workflows/ci.yml            # Automated CI: Ruff, validate_site, Pytest + Node parity, HTTP 200 smoke
├── LICENSE                             # MIT License (original code, docs, original graphics, ONNX models)
├── THIRD_PARTY_NOTICES.md              # Explicit license scope & third-party game icon exclusions
├── pyproject.toml                      # Project metadata, optional extras ([eval]/[train]/[dev]), Ruff config
├── requirements.txt                    # Core test & inference dependencies (numpy, onnxruntime, pytest, torch)
├── CHANGELOG.md                        # Version history
├── CONTRIBUTING.md                     # Setup, verification checklist, and contributor guidelines
├── benchmarks/
│   └── reproducible_summary.json       # Fixed-seed reproducible results (± SE) & ONNX SHA-256 checksums
├── docs/
│   ├── ALGORITHMS_AND_BENCHMARKS.md    # Mathematical formulations, audit log, compute budgets & benchmarks
│   └── screenshots/                    # UI screenshots
├── engines/                            # Independent Python reference engines (balik, okey, krali_yakala, kahin, yutnori, canavar_uclusu)
├── scripts/                            # run_benchmarks.py, validate_site.py, serve_local.py
├── tests/                              # Unit tests, site integrity checks, and Node.js <-> Python parity tests
└── web/                                # Self-contained static publish root (Cloudflare Pages)
    ├── index.html                      # Landing showcase (driven by shared/events.js)
    ├── _headers                        # /events/:slug/*.onnx immutable cache headers (UTF-8 no BOM, no COEP/COOP)
    ├── shared/                         # events.js, hub.*, solver-theme.*, favicon.svg, assets/
    └── events/<slug>/                  # 6 equal-depth solvers (+ .onnx / .worker.js / engine.js)
```

> **Large Tablebase & Checkpoint Note:** Large local training outputs (`engines/balik/dp_solver/tablebase/*.npy`, ~2.7 GB, and `.pth`/`.npz` checkpoints) are gitignored due to GitHub file size limits. They can be regenerated deterministically (`engines/balik/dp_solver/solve_dp.py` requires ~8–12 GB VRAM and completes in ~2–5 minutes on a consumer CUDA GPU). All production browser models (`web/events/*/*.onnx`, each `< 1.8 MB`) are tracked directly in the repository with SHA-256 checksums in `benchmarks/reproducible_summary.json`.

---

## Deployment & Contributing

- **Static deployment (`web/`):** The `web/` directory is completely self-contained and can be deployed directly to Cloudflare Pages (either via Git integration with build output directory `web`, or manually via `npx wrangler pages deploy web --project-name=wiki2 --branch=main`).
- **Contributing:** See [CONTRIBUTING.md](CONTRIBUTING.md) for setup and PR requirements. Architectural invariants and the 6-step new-event contract are documented in [AGENTS.md](AGENTS.md).

---

## License & Third-Party Assets

- Original **source code, documentation, tests, original graphics** (`favicon.svg`, `bg-sanctuary.webp`), and **trained ONNX models** (`web/events/*/*.onnx`) are licensed under the [MIT License](LICENSE).
- The **62 Metin2 game/wiki icons** under `web/shared/assets/wiki/` are **excluded from the MIT License**; all trademarks and visual rights belong to **Webzen Inc. / Gameforge 4D GmbH**. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for full details.
