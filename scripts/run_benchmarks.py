#!/usr/bin/env python3
"""
Wiki2 — Unified Reproducible Benchmark Runner (All 6 Metin2 Event Engines).

Runs deterministic, fixed-seed verification benchmarks directly against the
production models (ONNX / Exact DP / Exact Bayes) across all 6 engines and
writes a machine-readable JSON summary to `benchmarks/reproducible_summary.json`.

Usage:
    python scripts/run_benchmarks.py                 # Quick reproducible suite (~20-40s)
    python scripts/run_benchmarks.py --mode full     # Larger sample sizes (~3-5 min)
    python scripts/run_benchmarks.py --only balik okey
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import onnxruntime as ort

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _mean_se(values: List[float]) -> tuple[float, float]:
    arr = np.asarray(values, dtype=np.float64)
    n = len(arr)
    mean = float(arr.mean())
    se = float(arr.std(ddof=1) / math.sqrt(n)) if n > 1 else 0.0
    return mean, se


def _prop_pct_se(count: int, n: int) -> tuple[float, float]:
    p = count / max(1, n)
    se = math.sqrt(p * (1.0 - p) / max(1, n))
    return 100.0 * p, 100.0 * se


def _prop_rate_se(rate: float, n: int) -> tuple[float, float]:
    p = min(1.0, max(0.0, float(rate)))
    se = math.sqrt(p * (1.0 - p) / max(1, n))
    return 100.0 * p, 100.0 * se


def _ratio_1000_se(openings: List[float], moves: List[float]) -> tuple[float, float]:
    r = np.asarray(openings, dtype=np.float64)
    t = np.asarray(moves, dtype=np.float64)
    n = len(r)
    rho = float(r.sum() / max(1.0, t.sum()))
    if n <= 1:
        return 1000.0 * rho, 0.0
    resid = r - rho * t
    se_rho = float(resid.std(ddof=1) / (math.sqrt(n) * max(1e-12, t.mean())))
    return 1000.0 * rho, 1000.0 * se_rho


def _make_ort_session(onnx_path: Path) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    return ort.InferenceSession(str(onnx_path), opts, providers=["CPUExecutionProvider"])


def bench_balik(num_games: int, seed: int = 42) -> Dict[str, Any]:
    """Benchmark YABBY (Balik Yapbozu) ONNX with 180-deg TTA on fixed sequences."""
    from engines.balik.distill.train_distill import rot180_bitmask_np
    from engines.balik.dp_solver.solve_dp import FULL_BOARD, build_placement_masks
    from engines.balik.shapes import BOARD_SIZE, NUM_SHAPES

    onnx_path = PROJECT_ROOT / "web" / "events" / "balik" / "yabby.onnx"
    summary_path = PROJECT_ROOT / "engines" / "balik" / "dp_solver" / "tablebase" / "dp_summary.json"
    dp_summary = json.loads(summary_path.read_text(encoding="utf-8"))
    rho_star = float(dp_summary["renewal_policy"]["rho_star"])

    shape_masks, _, _ = build_placement_masks("cpu", include_deluxe=False)
    bit_shifts = np.arange(BOARD_SIZE, dtype=np.uint32)[None, :]
    sess = _make_ort_session(onnx_path)
    rng = np.random.default_rng(seed)

    moves_list: List[float] = []
    openings_list: List[float] = []
    gold_l = 0
    win_25 = 0
    t0 = time.perf_counter()

    for _ in range(num_games):
        board = 0
        seq = rng.integers(0, NUM_SHAPES, size=100)
        game_moves = 0
        game_openings = 0
        for step in range(100):
            s_id = int(seq[step])
            cands = [board]
            won = False
            for m in shape_masks[s_id]:
                if (board & m) == 0:
                    nb = board | m
                    if nb == FULL_BOARD:
                        board = FULL_BOARD
                        won = True
                        break
                    cands.append(nb)
            game_moves += 1
            if not won:
                arr = np.array(cands, dtype=np.uint32)
                n_c = len(cands)
                arr_in = np.concatenate([arr, rot180_bitmask_np(arr)], axis=0)
                x = np.empty((len(arr_in), 25), dtype=np.float32)
                x[:, :24] = ((arr_in[:, None] >> bit_shifts) & 1).astype(np.float32)
                x[:, 24] = min(step + 1, 25) / 25.0
                vals = sess.run(None, {"state": x})[0]
                vals = 0.5 * (vals[:n_c] + vals[n_c:])
                scores = (1.0 - rho_star * vals[:, 3]) if step >= 23 else vals[:, 1]
                max_s = float(scores.max())
                near = np.flatnonzero(scores >= max_s - 1e-4)
                board = cands[int(near[np.argmin(vals[near, 3])])]
            if board == FULL_BOARD:
                moves_used = step + 1
                if moves_used <= 10:
                    gold_l += 1
                    game_openings = 3
                    win_25 += 1
                elif moves_used <= 24:
                    game_openings = 2
                    win_25 += 1
                else:
                    game_openings = 1
                break
        moves_list.append(float(game_moves))
        openings_list.append(float(game_openings))

    elapsed = time.perf_counter() - t0
    total_moves = int(sum(moves_list))
    avg_moves, avg_moves_se = _mean_se(moves_list)
    gold_pct, gold_se = _prop_pct_se(gold_l, num_games)
    win25_pct, win25_se = _prop_pct_se(win_25, num_games)
    op1k, op1k_se = _ratio_1000_se(openings_list, moves_list)
    return {
        "engine": "balik",
        "bot": "YABBY",
        "model_file": "web/events/balik/yabby.onnx",
        "model_kb": round(onnx_path.stat().st_size / 1024.0, 1),
        "model_sha256": _sha256_file(onnx_path),
        "seed": seed,
        "games": num_games,
        "analytical_exact": {
            "min_expected_moves": dp_summary["min_expected_moves_empty"],
            "rho_star": rho_star,
            "openings_per_1000_chests": dp_summary["renewal_policy"]["exact_openings_per_1000_chests"],
            "gold_L_max_prob_pct": dp_summary["gold_L_max_prob_pct"],
        },
        "measured": {
            "avg_moves": round(avg_moves, 3),
            "avg_moves_se": round(avg_moves_se, 3),
            "gold_L_pct": round(gold_pct, 2),
            "gold_L_se": round(gold_se, 2),
            "win_25_pct": round(win25_pct, 2),
            "win_25_se": round(win25_se, 2),
            "openings_per_1000_chests": round(op1k, 2),
            "openings_per_1000_chests_se": round(op1k_se, 2),
            "ms_per_move": round(1000.0 * elapsed / max(1, total_moves), 3),
        },
    }


def bench_okey(num_games: int, seed: int = 42) -> Dict[str, Any]:
    """Benchmark YANCI (Imparatorluk Okeyi) ONNX + Exact u<=6 Endgame DP."""
    from engines.okey.benchmark_hybrid import _lookup_p56, _pick_exact_endgame_action, generate_fixed_decks
    from engines.okey.endgame_dp import ExactEndgameSolver, MAX_EXACT_UNSEEN, select_best_index_hierarchical
    from engines.okey.model import encode_afterstate_v2_np
    from engines.okey.rules import OkeyGame

    onnx_path = PROJECT_ROOT / "web" / "events" / "okey" / "yabby_okey.onnx"
    sess = _make_ort_session(onnx_path)
    in_name = sess.get_inputs()[0].name
    decks = generate_fixed_decks(num_games=num_games, seed=seed)

    def _run_obj(objective: str) -> Dict[str, float]:
        scores: List[float] = []
        gold = 0
        silver_plus = 0
        total_moves = 0
        t0 = time.perf_counter()
        for d in decks:
            g = OkeyGame(deck_order=d)
            solver = ExactEndgameSolver(max_unseen=MAX_EXACT_UNSEEN)
            while not g.done:
                acts = g.get_legal_actions()
                if g.deck_remaining <= MAX_EXACT_UNSEEN:
                    act = _pick_exact_endgame_action(solver, g.hand_mask, g.unseen_mask, g.score, objective)
                else:
                    feats = np.stack(
                        [encode_afterstate_v2_np(g.hand_mask ^ a.mask, g.unseen_mask) for a in acts],
                        axis=0,
                    )
                    out = sess.run(None, {in_name: feats})[0]
                    cands = []
                    for i, a in enumerate(acts):
                        ns = g.score + a.points
                        p56 = out[i, 1:]
                        cands.append({
                            "p_gold": _lookup_p56(p56, 400 - ns),
                            "p_silver": _lookup_p56(p56, 300 - ns),
                            "p_500": _lookup_p56(p56, 500 - ns),
                            "p_custom": _lookup_p56(p56, 400 - ns),
                            "e_rem": a.points + float(out[i, 0]),
                        })
                    act = acts[select_best_index_hierarchical(cands, objective)]
                g.step(act)
                total_moves += 1
            scores.append(float(g.score))
            if g.score >= 400:
                gold += 1
            if g.score >= 300:
                silver_plus += 1
        elapsed = time.perf_counter() - t0
        avg_sc, avg_sc_se = _mean_se(scores)
        gold_pct, gold_se = _prop_pct_se(gold, num_games)
        sil_pct, sil_se = _prop_pct_se(silver_plus, num_games)
        return {
            "avg_score": round(avg_sc, 2),
            "avg_score_se": round(avg_sc_se, 2),
            "gold_pct": round(gold_pct, 2),
            "gold_se": round(gold_se, 2),
            "silver_plus_pct": round(sil_pct, 2),
            "silver_plus_se": round(sil_se, 2),
            "ms_per_move": round(1000.0 * elapsed / max(1, total_moves), 3),
        }

    return {
        "engine": "okey",
        "bot": "YANCI",
        "model_file": "web/events/okey/yabby_okey.onnx",
        "model_kb": round(onnx_path.stat().st_size / 1024.0, 1),
        "model_sha256": _sha256_file(onnx_path),
        "seed": seed,
        "games": num_games,
        "measured_hybrid_fast": {
            "p_gold": _run_obj("p_gold"),
            "p_silver": _run_obj("p_silver"),
        },
    }


def bench_krali_yakala(num_games: int, seed: int = 2026) -> Dict[str, Any]:
    """Benchmark YARGI (Krali Yakala) Exact 2300-triple Bayes + Endgame DP (fast mode)."""
    from engines.krali_yakala.rules import Mulberry32, generate_board
    from engines.krali_yakala.solver import load_weights, play_full_game

    weights = load_weights()
    rng = Mulberry32(seed)
    boards = [generate_board(rng) for _ in range(num_games)]

    def _run_obj(objective: str) -> Dict[str, float]:
        scores: List[float] = []
        gold = 0
        silver_plus = 0
        over650 = 0
        tot_moves = 0
        t0 = time.perf_counter()
        for b in boards:
            sc, mv = play_full_game(b, mode="fast", objective=objective, weights=weights)
            scores.append(float(sc))
            tot_moves += mv
            if sc >= 550:
                gold += 1
            if sc >= 400:
                silver_plus += 1
            if sc >= 650:
                over650 += 1
        elapsed = time.perf_counter() - t0
        avg_sc, avg_sc_se = _mean_se(scores)
        gold_pct, gold_se = _prop_pct_se(gold, num_games)
        sil_pct, sil_se = _prop_pct_se(silver_plus, num_games)
        o650_pct, o650_se = _prop_pct_se(over650, num_games)
        return {
            "avg_score": round(avg_sc, 2),
            "avg_score_se": round(avg_sc_se, 2),
            "gold_pct": round(gold_pct, 2),
            "gold_se": round(gold_se, 2),
            "silver_plus_pct": round(sil_pct, 2),
            "silver_plus_se": round(sil_se, 2),
            "over_650_pct": round(o650_pct, 2),
            "over_650_se": round(o650_se, 2),
            "ms_per_move": round(1000.0 * elapsed / max(1, tot_moves), 3),
        }

    return {
        "engine": "krali-yakala",
        "bot": "YARGI",
        "seed": seed,
        "games": num_games,
        "measured_fast": {
            "p_gold": _run_obj("p_gold"),
            "max_score": _run_obj("max_score"),
        },
    }


def bench_kahin(num_games_per_starter: int) -> Dict[str, Any]:
    """Benchmark KAHIN (Kahin Yarismasi) Exact Bayes + Expectimax with opening table."""
    from engines.kahin.benchmark import _run_crn_strategy, make_exact_expectimax_policy
    from engines.kahin.solver import KahinSolver

    table_path = PROJECT_ROOT / "web" / "events" / "kahin" / "opening_table.json"
    opening_table = json.loads(table_path.read_text(encoding="utf-8"))
    solver = KahinSolver()
    res = _run_crn_strategy("exact_expectimax", make_exact_expectimax_policy(solver), num_games_per_starter)

    _, npc_win_se = _prop_rate_se(res["npc_starts"]["win_pct"] / 100.0, num_games_per_starter)
    _, ply_win_se = _prop_rate_se(res["player_starts"]["win_pct"] / 100.0, num_games_per_starter)
    return {
        "engine": "kahin",
        "bot": "KÂHİN",
        "seed_range": f"0..{num_games_per_starter - 1}",
        "games_total": 2 * num_games_per_starter,
        "opening_table_entries": len(opening_table["npc_max_coins"]),
        "measured": {
            "npc_starts": {
                "avg_coins": res["npc_starts"]["avg_coins"],
                "win_pct": res["npc_starts"]["win_pct"],
                "win_se": round(npc_win_se, 2),
                "draw_pct": res["npc_starts"]["draw_pct"],
            },
            "player_starts": {
                "avg_coins": res["player_starts"]["avg_coins"],
                "win_pct": res["player_starts"]["win_pct"],
                "win_se": round(ply_win_se, 2),
                "draw_pct": res["player_starts"]["draw_pct"],
            },
            "combined_avg_coins": res["combined"]["avg_coins"],
        },
    }


def bench_yutnori(num_games: int, seed: int = 20261214) -> Dict[str, Any]:
    """Benchmark YAZGI (Yutnori) distilled ONNX policy & CPU batch-12 latency."""
    from engines.yutnori.onnx_eval import YutnoriOnnxEngine, benchmark_latency, simulate_onnx_strategy
    from engines.yutnori.solver import YutnoriSolver

    onnx_path = PROJECT_ROOT / "web" / "events" / "yutnori" / "yabby_yutnori.onnx"
    engine = YutnoriOnnxEngine(artifacts_dir=PROJECT_ROOT / "artifacts" / "yutnori")
    lat = benchmark_latency(engine, n_iters=200)

    out: Dict[str, Any] = {
        "engine": "yutnori",
        "bot": "YAZGI",
        "model_file": "web/events/yutnori/yabby_yutnori.onnx",
        "model_kb": round(onnx_path.stat().st_size / 1024.0, 1),
        "model_sha256": _sha256_file(onnx_path),
        "seed": seed,
        "games": num_games,
        "latency_batch12_ms": {
            "mean": round(lat["mean_ms"], 3),
            "p50": round(lat["p50_ms"], 3),
            "p95": round(lat["p95_ms"], 3),
        },
    }

    if engine.opening_meta:
        solver = YutnoriSolver()
        gold_res = simulate_onnx_strategy(solver, engine, "gold", num_games=num_games, seed=seed)
        silver_res = simulate_onnx_strategy(solver, engine, "silver", num_games=num_games, seed=seed)
        g_gold, g_gold_se = _prop_rate_se(gold_res["gold_rate"], num_games)
        g_sil, g_sil_se = _prop_rate_se(gold_res["silver_plus_rate"], num_games)
        s_gold, s_gold_se = _prop_rate_se(silver_res["gold_rate"], num_games)
        s_sil, s_sil_se = _prop_rate_se(silver_res["silver_plus_rate"], num_games)
        out["measured"] = {
            "onnx_gold": {
                "gold_pct": round(g_gold, 2),
                "gold_se": round(g_gold_se, 2),
                "silver_plus_pct": round(g_sil, 2),
                "silver_plus_se": round(g_sil_se, 2),
                "win_pct": round(100.0 * gold_res["win_rate"], 2),
                "avg_score": round(gold_res["avg_score"], 2),
            },
            "onnx_silver": {
                "gold_pct": round(s_gold, 2),
                "gold_se": round(s_gold_se, 2),
                "silver_plus_pct": round(s_sil, 2),
                "silver_plus_se": round(s_sil_se, 2),
                "win_pct": round(100.0 * silver_res["win_rate"], 2),
                "avg_score": round(silver_res["avg_score"], 2),
            },
        }
    return out


def bench_canavar_uclusu(num_games: int, seed_offset: int = 0) -> Dict[str, Any]:
    """Benchmark YANKI (Canavar Uclusu) Exact Canonical Bellman DP."""
    from engines.canavar_uclusu.benchmark import evaluate_strategy, make_dp_policy
    from engines.canavar_uclusu.solver import get_solver

    solver = get_solver()
    root = solver.root_values()
    dp_gold = evaluate_strategy("exact_dp_gold", make_dp_policy(solver, "gold"), num_games=num_games, seed_offset=seed_offset)
    dp_silver = evaluate_strategy("exact_dp_silver", make_dp_policy(solver, "silver"), num_games=num_games, seed_offset=seed_offset)
    g_gold, g_gold_se = _prop_rate_se(dp_gold["gold_rate"], num_games)
    g_sil, g_sil_se = _prop_rate_se(dp_gold["silver_plus_rate"], num_games)
    s_gold, s_gold_se = _prop_rate_se(dp_silver["gold_rate"], num_games)
    s_sil, s_sil_se = _prop_rate_se(dp_silver["silver_plus_rate"], num_games)
    return {
        "engine": "canavar-uclusu",
        "bot": "YANKI",
        "seed_range": f"{seed_offset}..{seed_offset + num_games - 1}",
        "games": num_games,
        "analytical_exact": {
            "expected_turns_min_turns": round(float(root["expected_turns_min_turns"]), 6),
            "gold_prob_pct": round(100.0 * float(root["gold_prob"]), 4),
            "silver_plus_prob_pct": round(100.0 * float(root["silver_plus_prob"]), 4),
        },
        "measured": {
            "exact_dp_gold": {
                "gold_pct": round(g_gold, 2),
                "gold_se": round(g_gold_se, 2),
                "silver_plus_pct": round(g_sil, 2),
                "silver_plus_se": round(g_sil_se, 2),
                "avg_turns": round(float(dp_gold["avg_turns"]), 4),
            },
            "exact_dp_silver": {
                "gold_pct": round(s_gold, 2),
                "gold_se": round(s_gold_se, 2),
                "silver_plus_pct": round(s_sil, 2),
                "silver_plus_se": round(s_sil_se, 2),
                "avg_turns": round(float(dp_silver["avg_turns"]), 4),
            },
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Wiki2 Unified Reproducible Benchmark Runner")
    parser.add_argument("--mode", choices=("quick", "full"), default="quick")
    parser.add_argument("--only", nargs="*", default=None, help="Subset of engines to run")
    parser.add_argument(
        "--out",
        type=str,
        default=str(PROJECT_ROOT / "benchmarks" / "reproducible_summary.json"),
    )
    args = parser.parse_args()

    sizes = (
        {"balik": 300, "okey": 100, "krali-yakala": 1000, "kahin": 500, "yutnori": 400, "canavar-uclusu": 1000}
        if args.mode == "quick"
        else {"balik": 2000, "okey": 500, "krali-yakala": 5000, "kahin": 5000, "yutnori": 2000, "canavar-uclusu": 10000}
    )

    selected = set(args.only) if args.only else set(sizes.keys())
    runners = {
        "balik": lambda: bench_balik(sizes["balik"]),
        "okey": lambda: bench_okey(sizes["okey"]),
        "krali-yakala": lambda: bench_krali_yakala(sizes["krali-yakala"]),
        "kahin": lambda: bench_kahin(sizes["kahin"]),
        "yutnori": lambda: bench_yutnori(sizes["yutnori"]),
        "canavar-uclusu": lambda: bench_canavar_uclusu(sizes["canavar-uclusu"]),
    }

    t_all = time.perf_counter()
    results: Dict[str, Any] = {}
    print(f"=== Wiki2 Reproducible Benchmark Suite (mode={args.mode}) ===", flush=True)
    for slug in ("balik", "okey", "krali-yakala", "kahin", "yutnori", "canavar-uclusu"):
        if slug not in selected:
            continue
        t0 = time.perf_counter()
        print(f"-> Running {slug}...", flush=True)
        res = runners[slug]()
        res["wall_sec"] = round(time.perf_counter() - t0, 2)
        results[slug] = res
        print(f"   Done in {res['wall_sec']}s", flush=True)

    payload = {
        "schema_version": "1.1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "mode": args.mode,
        "environment": {
            "python": platform.python_version(),
            "os": f"{platform.system()} {platform.machine()}",
            "cpu": platform.processor() or platform.machine(),
            "cpu_count": os.cpu_count(),
            "onnxruntime": ort.__version__,
        },
        "total_wall_sec": round(time.perf_counter() - t_all, 2),
        "engines": results,
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\n[OK] Saved reproducible benchmark summary -> {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
