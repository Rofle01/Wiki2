# Wiki2 — Metin2 Event Solvers

**English** | [Türkçe](README.tr.md)

[![CI](https://github.com/Rofle01/Wiki2/actions/workflows/ci.yml/badge.svg)](https://github.com/Rofle01/Wiki2/actions/workflows/ci.yml)
[![License: MIT (Code & Models)](https://img.shields.io/badge/License-MIT%20(Code%20%26%20Models)-blue.svg)](LICENSE)
[![Live Demo](https://img.shields.io/badge/Live%20Demo-Open%20App-ef4444.svg)](https://yabby-2uh.pages.dev)

Browser-based move advisors for 6 Metin2 minigames. Everything runs locally in your browser via WebAssembly and Web Workers with no backend server. The app never hooks into the game client, reads memory, or sends automated clicks.

[Open Live Demo](https://yabby-2uh.pages.dev) · [Algorithms & Benchmarks](docs/ALGORITHMS_AND_BENCHMARKS.md) · [Audit Log](docs/AUDIT_LOG.md) · [Changelog](CHANGELOG.md)

<p align="center">
  <img src="docs/screenshots/home.png" alt="Wiki2 landing page" width="49%" />
  <img src="docs/screenshots/solver-balik.png" alt="Fish Jigsaw live solver" width="49%" />
</p>

## Solvers & Benchmarks

Exact solvers compute optimal moves with zero learned weights. For larger games, GPU-computed value tables are compressed into ONNX models under 1.8 MB and paired with exact endgame search.

| Event | Solver | Method | Key Metric | Size |
| :--- | :--- | :--- | :--- | :--- |
| Fish Jigsaw (`balik`) | `YABBY` | Exact DP + ConvResNet ONNX | 15.69 avg moves, 18.45% Gold L | 681.8 KB |
| Okey Card (`okey`) | `YANCI` | ConvNet ONNX + Endgame DP + Expectimax | 78.55% Silver+, 12.60% Gold | 1.74 MB |
| Catch the King (`krali-yakala`) | `YARGI` | Exact Bayes + Knapsack DP + Rollout | 47.05% Gold, 525.6 avg score | Pure JS |
| Seer Contest (`kahin`) | `KÂHİN` | Exact Bayes + Expectimax + Opening Table | 61.61% win (NPC starts) | Pure JS |
| Yutnori (`yutnori`) | `YAZGI` | Layered Bellman MDP + MLP ONNX | 79.35% Silver+, 35.78% Gold | 1.70 MB |
| Monster Trio (`canavar-uclusu`) | `YANKI` | Exact Canonical Bellman DP | 85.21% Gold, 100% Silver+ | Pure JS |

<p align="center">
  <img src="docs/charts/benchmark_comparison.svg" alt="Quick benchmark summary across all 6 engines" width="100%" />
</p>

Full mathematical notes, confidence intervals, ONNX SHA-256 checksums, and per-engine tables live in [docs/ALGORITHMS_AND_BENCHMARKS.md](docs/ALGORITHMS_AND_BENCHMARKS.md).

## Usage

Open the [Live Demo](https://yabby-2uh.pages.dev) in any desktop or mobile browser. Each page includes a Solver Mode for live games and a Play Mode for practice.

- `balik`: Choose `Farm` for chests per hour or `EV` for a single board.
- `okey`: Use `Fast` for quick turns or `Deep` for critical hands.
- `krali-yakala`: Use `Fast` for speed or `Deep` on high-stakes Gold turns.
- `kahin`: Pick `Max Coins` or `Target Coins` (`K=4..12`).
- `yutnori`: Pick `Gold` (220+) or `Silver` (150+) to get dice and move advice.
- `canavar-uclusu`: Pick `Gold` (`<=16` turns) or `Min Turns` and enter cards with keys `1-9`.

## Local Setup & Tests

```bash
python3 -m venv .venv
source .venv/bin/activate   # Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Run checks and start the local preview server:

```bash
python scripts/validate_site.py
pytest -q
ruff check engines scripts tests
python scripts/run_benchmarks.py --mode quick
python scripts/serve_local.py
```

Main folders: `engines/` (Python reference solvers), `web/` (static site), `scripts/` (benchmarks and validation), `tests/` (unit and JS-Python parity tests), `benchmarks/` (saved summary JSON), `docs/` (technical notes and charts).

## Contributing & License

See [CONTRIBUTING.md](CONTRIBUTING.md) for PR checks and [AGENTS.md](AGENTS.md) for the event solver contract.

Code, documentation, original graphics, and ONNX models are under the [MIT License](LICENSE). The 62 Metin2 game icons in `web/shared/assets/wiki/` are excluded; rights belong to Webzen Inc. / Gameforge 4D GmbH (see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)).
