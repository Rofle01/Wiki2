# Changelog

All notable changes to **Wiki2** are documented in this file.

## [1.0.0] - 2026-12-16

### Added
- **6 client-side Metin2 event decision engines** (zero backend, zero telemetry, 100% browser execution via WebAssembly + Web Workers):
  - **Balık Yapbozu (`YABBY`)**: $2^{24}$ GPU Exact DP + True Dinkelbach renewal optimization distilled into `yabby.onnx` (681.8 KB) with 180° TTA.
  - **İmparatorluk Okeyi (`YANCI`)**: $S_3$ color-canonical ConvNet (`yabby_okey.onnx`, 1.74 MB) + exact endgame DP ($u \le 6/7$) + 1-ply CRN Expectimax.
  - **Kralı Yakala (`YARGI`)**: Exact $\binom{25}{3} = 2{,}300$ triple Bayesian inference + Shannon entropy + Hand-5 1D knapsack DP + CRN rollout (pure JS + Worker).
  - **Kâhin Yarışması (`KÂHİN`)**: 323 canonical belief states + exact Expectimax + 80-entry opening table (pure JS + 1 KB JSON).
  - **Yutnori (`YAZGI`)**: 190,474-state layered Bellman MDP distilled into `yabby_yutnori.onnx` (1.70 MB) + 1-step exact lookahead.
  - **Canavar Üçlüsü (`YANKI`)**: 715 canonical states / 6,159 intra-turn nodes exact Bellman DP (pure JS, zero learned weights).
- **Automated verification & CI**:
  - GitHub Actions CI (`.github/workflows/ci.yml`) running `scripts/validate_site.py`, `ruff check`, full `pytest` suite (including real Node.js ↔ Python runtime parity tests), and live HTTP 200 smoke checks.
  - Reproducible fixed-seed benchmark suite (`scripts/run_benchmarks.py`) with standard errors ($\pm \text{SE}$) and SHA-256 model checksums (`benchmarks/reproducible_summary.json`).
- **Packaging, licensing & bilingual documentation**:
  - `pyproject.toml` with optional dependency groups (`[eval]`, `[train]`, `[dev]`), `.gitattributes`, `CONTRIBUTING.md`.
  - Scoped MIT `LICENSE` + explicit `THIRD_PARTY_NOTICES.md`.
  - Bilingual documentation (`README.md` in English, `README.tr.md` in Turkish) with UI screenshots and detailed mathematical notes (`docs/ALGORITHMS_AND_BENCHMARKS.md`).
