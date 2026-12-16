"""Multi-core CRN weight optimization for the Fast Belief Policy (4,000 fixed training games)."""

from __future__ import annotations

import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Dict, List, Tuple

from .rules import Mulberry32, generate_board
from .solver import DEFAULT_WEIGHTS, play_full_game

TRAIN_SEED = 7777
NUM_TRAIN_GAMES = 4000
BEST_WEIGHTS_PATH = os.path.join(os.path.dirname(__file__), "best_weights.json")

# Pre-generate chunk evaluation helper for ProcessPoolExecutor
def _eval_chunk(args: Tuple[List[Tuple[int, ...]], Dict[str, float], str]) -> Tuple[int, int, int, int]:
    boards, weights, objective = args
    sum_sc = 0
    gold = 0
    silver = 0
    over650 = 0
    for b in boards:
        sc, _ = play_full_game(b, mode="fast", objective=objective, weights=weights)
        sum_sc += sc
        if sc >= 550:
            gold += 1
        if sc >= 400:
            silver += 1
        if sc >= 650:
            over650 += 1
    return sum_sc, gold, silver, over650


def evaluate_weights_parallel(
    executor: ProcessPoolExecutor,
    board_chunks: List[List[Tuple[int, ...]]],
    weights: Dict[str, float],
    objective: str = "p_gold",
) -> Tuple[float, float, float, float]:
    """Evaluate weights on fixed CRN training boards across all CPU cores."""
    tasks = [(chunk, weights, objective) for chunk in board_chunks]
    results = list(executor.map(_eval_chunk, tasks))
    n = sum(len(c) for c in board_chunks)
    sum_sc = sum(r[0] for r in results)
    gold = sum(r[1] for r in results)
    silver = sum(r[2] for r in results)
    over650 = sum(r[3] for r in results)
    return sum_sc / n, gold / n, silver / n, over650 / n


def fitness(avg_sc: float, p_gold: float, p_silver: float) -> float:
    """Composite fitness emphasizing Gold rate (>=550) while also rewarding avg score & Silver+."""
    return p_gold * 1000.0 + avg_sc * 0.85 + p_silver * 120.0


def optimize_weights() -> Dict[str, float]:
    n_workers = max(1, min(16, os.cpu_count() or 4))
    rng = Mulberry32(TRAIN_SEED)
    all_boards = [generate_board(rng) for _ in range(NUM_TRAIN_GAMES)]
    chunk_size = (NUM_TRAIN_GAMES + n_workers - 1) // n_workers
    board_chunks = [all_boards[i : i + chunk_size] for i in range(0, NUM_TRAIN_GAMES, chunk_size)]

    best_w = dict(DEFAULT_WEIGHTS)
    t0 = time.perf_counter()

    # Tunable parameters with (min, max, initial_step)
    param_specs: List[Tuple[str, float, float, float]] = [
        ("h1_use_opening", 0.0, 1.0, 1.0),
        ("h1_ent", 0.0, 80.0, 14.0),
        ("h1_pts", 0.0, 3.0, 0.4),
        ("h1_find_k", 0.0, 100.0, 20.0),
        ("h1_five_pen", -30.0, 40.0, 12.0),
        ("h1_trap_bonus", -20.0, 50.0, 12.0),
        ("h2_ent", 0.0, 60.0, 10.0),
        ("h2_pts", 0.0, 3.0, 0.4),
        ("h2_keep", 0.0, 100.0, 18.0),
        ("h2_trap_harvest", 0.0, 140.0, 24.0),
        ("h2_five_pen", 0.0, 120.0, 20.0),
        ("h3_ent", 0.0, 50.0, 8.0),
        ("h3_pts", 0.0, 3.0, 0.4),
        ("h3_keep", 0.0, 120.0, 20.0),
        ("h3_trap_harvest", 0.0, 160.0, 26.0),
        ("h3_five_pen", 0.0, 140.0, 22.0),
        ("h4_ent", 0.0, 40.0, 6.0),
        ("h4_pts", 0.0, 3.0, 0.4),
        ("h4_keep", 0.0, 140.0, 24.0),
        ("h4_trap_harvest", 0.0, 180.0, 28.0),
        ("h4_five_pen", 0.0, 160.0, 24.0),
        ("h4_known_danger", 0.0, 140.0, 22.0),
        ("h4_hunt_k_bonus", 0.0, 140.0, 24.0),
    ]

    with ProcessPoolExecutor(max_workers=n_workers) as executor:
        avg_sc, pg, ps, p65 = evaluate_weights_parallel(executor, board_chunks, best_w, "p_gold")
        best_fit = fitness(avg_sc, pg, ps)
        print(
            f"[INIT] avg={avg_sc:.2f} | gold={100*pg:.2f}% | silver+={100*ps:.2f}% | "
            f"650+={100*p65:.2f}% | fit={best_fit:.2f} ({time.perf_counter()-t0:.1f}s)"
        )

        # 2 passes of coordinate ascent (coarse -> fine)
        for pass_idx, scale in enumerate((1.0, 0.45), start=1):
            improved_any = False
            for name, lo, hi, base_step in param_specs:
                step = base_step * scale
                if name == "h1_use_opening":
                    if pass_idx > 1:
                        continue
                    cands = [0.0, 1.0]
                else:
                    cur = best_w[name]
                    cands = [max(lo, cur - step), min(hi, cur + step)]
                    cands = [v for v in cands if abs(v - cur) > 1e-6]

                best_local = None
                for val in cands:
                    cand_w = dict(best_w)
                    cand_w[name] = round(val, 4)
                    a, g, s, p6 = evaluate_weights_parallel(executor, board_chunks, cand_w, "p_gold")
                    f = fitness(a, g, s)
                    if f > best_fit + 0.05:
                        best_fit = f
                        best_local = (cand_w, a, g, s, p6)
                if best_local is not None:
                    best_w, avg_sc, pg, ps, p65 = best_local
                    improved_any = True
                    print(
                        f"[P{pass_idx} {name}={best_w[name]:.2f}] avg={avg_sc:.2f} | "
                        f"gold={100*pg:.2f}% | silver+={100*ps:.2f}% | 650+={100*p65:.2f}% | fit={best_fit:.2f}"
                    )
            if not improved_any:
                break

        # Evolutionary random perturbation polish (12 trials)
        ev_rng = Mulberry32(9999)
        for trial in range(12):
            cand_w = dict(best_w)
            for name, lo, hi, base_step in param_specs:
                if name == "h1_use_opening":
                    continue
                if ev_rng.next_float() < 0.35:
                    delta = (ev_rng.next_float() * 2.0 - 1.0) * base_step * 0.4
                    cand_w[name] = round(max(lo, min(hi, cand_w[name] + delta)), 4)
            a, g, s, p6 = evaluate_weights_parallel(executor, board_chunks, cand_w, "p_gold")
            f = fitness(a, g, s)
            if f > best_fit + 0.05:
                best_fit = f
                best_w, avg_sc, pg, ps, p65 = cand_w, a, g, s, p6
                print(
                    f"[EVO {trial+1}] avg={avg_sc:.2f} | gold={100*pg:.2f}% | "
                    f"silver+={100*ps:.2f}% | 650+={100*p65:.2f}% | fit={best_fit:.2f}"
                )

    elapsed = time.perf_counter() - t0
    payload = {
        "train_seed": TRAIN_SEED,
        "train_games": NUM_TRAIN_GAMES,
        "train_metrics": {
            "avg_score": round(avg_sc, 2),
            "gold_pct": round(100.0 * pg, 2),
            "silver_plus_pct": round(100.0 * ps, 2),
            "over_650_pct": round(100.0 * p65, 2),
        },
        "elapsed_sec": round(elapsed, 2),
        "weights": best_w,
    }
    with open(BEST_WEIGHTS_PATH, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    print(f"\nSaved best weights to {BEST_WEIGHTS_PATH} in {elapsed:.1f}s")
    return best_w


if __name__ == "__main__":
    optimize_weights()
