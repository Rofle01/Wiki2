"""Unseen-pool benchmark for Tuned Fast Policy (20,000 games) & Non-Peeking CRN Rollout (2,000 games)."""

from __future__ import annotations

import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Tuple

from .rules import Mulberry32, generate_board
from .solver import load_weights, play_full_game

PROJECT_ROOT = Path(__file__).resolve().parents[2]
REPORT_PATH = PROJECT_ROOT / "artifacts" / "krali-yakala" / "benchmark_report.json"


def _bench_chunk(
    args: Tuple[List[Tuple[int, ...]], str, str, Dict[str, float], int, int]
) -> Tuple[int, int, int, int, int, int, float]:
    boards, mode, objective, weights, top_k, n_rollouts = args
    sum_sc = 0
    gold = 0
    silver_plus = 0
    bronze = 0
    over650 = 0
    total_moves = 0
    t0 = time.perf_counter()
    for b in boards:
        sc, moves = play_full_game(
            b,
            mode=mode,
            objective=objective,
            weights=weights,
            top_k=top_k,
            n_rollouts=n_rollouts,
        )
        sum_sc += sc
        total_moves += moves
        if sc >= 550:
            gold += 1
        if sc >= 400:
            silver_plus += 1
        elif sc >= 10:
            bronze += 1
        if sc >= 650:
            over650 += 1
    cpu_sec = time.perf_counter() - t0
    return sum_sc, gold, silver_plus, bronze, over650, total_moves, cpu_sec


def run_pool(
    executor: ProcessPoolExecutor,
    n_workers: int,
    n_games: int,
    seed: int,
    mode: str,
    objective: str,
    weights: Dict[str, float],
    top_k: int = 6,
    n_rollouts: int = 64,
) -> Dict[str, float]:
    rng = Mulberry32(seed)
    boards = [generate_board(rng) for _ in range(n_games)]
    chunk_size = (n_games + n_workers - 1) // n_workers
    chunks = [boards[i : i + chunk_size] for i in range(0, n_games, chunk_size)]
    tasks = [(ch, mode, objective, weights, top_k, n_rollouts) for ch in chunks]

    t_wall0 = time.perf_counter()
    results = list(executor.map(_bench_chunk, tasks))
    wall_sec = time.perf_counter() - t_wall0

    sum_sc = sum(r[0] for r in results)
    gold = sum(r[1] for r in results)
    silver_plus = sum(r[2] for r in results)
    bronze = sum(r[3] for r in results)
    over650 = sum(r[4] for r in results)
    total_moves = sum(r[5] for r in results)
    total_cpu_sec = sum(r[6] for r in results)

    return {
        "games": n_games,
        "seed": seed,
        "mode": mode,
        "objective": objective,
        "avg_score": round(sum_sc / n_games, 2),
        "gold_pct": round(100.0 * gold / n_games, 2),
        "silver_plus_pct": round(100.0 * silver_plus / n_games, 2),
        "bronze_pct": round(100.0 * bronze / n_games, 2),
        "over_650_pct": round(100.0 * over650 / n_games, 2),
        "ms_per_move": round(1000.0 * total_cpu_sec / max(1, total_moves), 3),
        "wall_sec": round(wall_sec, 2),
    }


def main() -> None:
    weights = load_weights()
    n_workers = max(1, min(16, os.cpu_count() or 4))
    print(f"Running Kralı Yakala unseen benchmarks on {n_workers} CPU workers...\n", flush=True)

    report: Dict[str, object] = {
        "market_reference": {
            "label": "Piyasa Referansı",
            "avg_score": 525.0,
            "gold_pct": 44.8,
        },
        "results": {},
    }

    with ProcessPoolExecutor(max_workers=n_workers) as executor:
        r_fast_gold = run_pool(executor, n_workers, 20000, 2026, "fast", "p_gold", weights)
        print(f"[Fast 20k p_gold]    {r_fast_gold}", flush=True)

        r_fast_max = run_pool(executor, n_workers, 20000, 2026, "fast", "max_score", weights)
        print(f"[Fast 20k max_score] {r_fast_max}", flush=True)

        r_deep_gold = run_pool(executor, n_workers, 2000, 42, "deep", "p_gold", weights, top_k=6, n_rollouts=64)
        print(f"[Deep 2k p_gold]     {r_deep_gold}", flush=True)

        r_deep_max = run_pool(executor, n_workers, 2000, 42, "deep", "max_score", weights, top_k=6, n_rollouts=64)
        print(f"[Deep 2k max_score]  {r_deep_max}", flush=True)

    report["results"] = {
        "fast_p_gold_20k": r_fast_gold,
        "fast_max_score_20k": r_fast_max,
        "deep_p_gold_2k": r_deep_gold,
        "deep_max_score_2k": r_deep_max,
    }

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print("\n=== KARŞILAŞTIRMALI BENCHMARK TABLOSU ===", flush=True)
    header = f"{'Politika':<28} | {'Oyun':>6} | {'Ort. Puan':>9} | {'Altın ≥550':>10} | {'Gümüş+ ≥400':>11} | {'Bronz':>7} | {'650+':>7} | {'ms/hamle':>8}"
    print(header)
    print("-" * len(header))
    print(f"{'Piyasa Referansı':<28} | {'—':>6} | {'~525.00':>9} | {'44.80%':>10} | {'—':>11} | {'—':>7} | {'—':>7} | {'—':>8}")
    for label, r in [
        ("Tuned Fast (p_gold)", r_fast_gold),
        ("Tuned Fast (max_score)", r_fast_max),
        ("CRN Rollout M=64 (p_gold)", r_deep_gold),
        ("CRN Rollout M=64 (max_score)", r_deep_max),
    ]:
        print(
            f"{label:<28} | {r['games']:>6} | {r['avg_score']:>9.2f} | "
            f"{r['gold_pct']:>9.2f}% | {r['silver_plus_pct']:>10.2f}% | "
            f"{r['bronze_pct']:>6.2f}% | {r['over_650_pct']:>6.2f}% | {r['ms_per_move']:>8.3f}"
        )
    print(f"\nSaved report to {REPORT_PATH}", flush=True)


if __name__ == "__main__":
    main()
