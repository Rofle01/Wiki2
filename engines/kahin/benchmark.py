"""Benchmark suite comparing 5 strategies + target_coins on 100,000 CRN games."""

from __future__ import annotations

import json
import random
import time
from pathlib import Path
from typing import Any, Callable, Dict, List

from .belief import (
    BLACK,
    WHITE,
    Belief,
    initial_black_belief,
    initial_white_belief,
    remaining_count,
    update_color_belief,
)
from .rules import (
    STARTER_NPC,
    STARTER_PLAYER,
    KahinEnv,
    card_color,
    mask_to_cards,
)
from .solver import KahinSolver, export_opening_table, profile_depths

N_GAMES_PER_STARTER = 50_000


def _aggregate_metrics(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(results)
    tot_coins = sum(r["coins"] for r in results)
    tot_p = sum(r["p_score"] for r in results)
    tot_c = sum(r["c_score"] for r in results)
    wins = sum(1 for r in results if r["won"])
    draws = sum(1 for r in results if r["draw"])
    avg_coins = tot_coins / n
    return {
        "games": n,
        "avg_coins": round(avg_coins, 4),
        "win_pct": round(100.0 * wins / n, 3),
        "draw_pct": round(100.0 * draws / n, 3),
        "loss_pct": round(100.0 * (n - wins - draws) / n, 3),
        "avg_player_score": round(tot_p / n, 4),
        "avg_npc_score": round(tot_c / n, 4),
        "games_for_60_coins": round(60.0 / avg_coins, 3) if avg_coins > 0 else None,
        "p_ge_5_pct": round(100.0 * sum(1 for r in results if r["coins"] >= 5) / n, 3),
        "p_ge_6_pct": round(100.0 * sum(1 for r in results if r["coins"] >= 6) / n, 3),
    }


def _run_crn_strategy(
    name: str,
    make_policy: Callable[[str, int], Callable[[dict], int]],
    n_per_starter: int = N_GAMES_PER_STARTER,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    by_starter: Dict[str, List[Dict[str, Any]]] = {
        STARTER_NPC: [],
        STARTER_PLAYER: [],
    }
    for starter in (STARTER_NPC, STARTER_PLAYER):
        for seed in range(n_per_starter):
            env = KahinEnv(starter=starter, seed=seed)
            policy, on_round = make_policy(starter, seed)
            for turn in range(9):
                if starter == STARTER_NPC:
                    npc_card = env.draw_npc_card()
                    obs_color = card_color(npc_card)
                    p_card = policy({
                        "starter": starter,
                        "turn": turn,
                        "player_mask": env.player_mask,
                        "player_score": env.player_score,
                        "npc_score": env.npc_score,
                        "observed_color": obs_color,
                    })
                    out = env.apply_round(p_card, npc_card)
                else:
                    p_card = policy({
                        "starter": starter,
                        "turn": turn,
                        "player_mask": env.player_mask,
                        "player_score": env.player_score,
                        "npc_score": env.npc_score,
                        "observed_color": None,
                    })
                    npc_card = env.draw_npc_card()
                    obs_color = card_color(npc_card)
                    out = env.apply_round(p_card, npc_card)
                if on_round is not None:
                    on_round(p_card, obs_color, out)
            res = env.result()
            by_starter[starter].append({
                "coins": res.coins,
                "p_score": res.player_score,
                "c_score": res.npc_score,
                "won": res.won,
                "draw": res.draw,
            })
    elapsed_s = round(time.perf_counter() - t0, 2)
    combined = by_starter[STARTER_NPC] + by_starter[STARTER_PLAYER]
    return {
        "strategy": name,
        "elapsed_s": elapsed_s,
        "npc_starts": _aggregate_metrics(by_starter[STARTER_NPC]),
        "player_starts": _aggregate_metrics(by_starter[STARTER_PLAYER]),
        "combined": _aggregate_metrics(combined),
    }


def make_random_policy(starter: str, seed: int):
    rng = random.Random(seed + (1_000_000 if starter == STARTER_NPC else 2_000_000))

    def choose(state: dict) -> int:
        return rng.choice(mask_to_cards(state["player_mask"]))

    return choose, None


def make_desc_policy(starter: str, seed: int):
    def choose(state: dict) -> int:
        return max(mask_to_cards(state["player_mask"]))

    return choose, None


def make_max_opposite_color_policy(starter: str, seed: int):
    b_count = 5
    w_count = 4

    def choose(state: dict) -> int:
        cards = mask_to_cards(state["player_mask"])
        obs = state["observed_color"]
        if obs is not None:
            target_color = WHITE if obs == BLACK else BLACK
        else:
            target_color = WHITE if b_count >= w_count else BLACK
        opp = [c for c in cards if card_color(c) == target_color]
        return max(opp) if opp else max(cards)

    def on_round(p_card: int, obs_color: str, out: int) -> None:
        nonlocal b_count, w_count
        if obs_color == BLACK:
            b_count -= 1
        else:
            w_count -= 1

    return choose, on_round


def make_greedy_1step_policy(solver: KahinSolver):
    def factory(starter: str, seed: int):
        b_bel: Belief = initial_black_belief()
        w_bel: Belief = initial_white_belief()

        def choose(state: dict) -> int:
            cards = mask_to_cards(state["player_mask"])
            obs = state["observed_color"]
            best_c = cards[0]
            best_key = (-1.0, -1.0)
            if obs is not None:
                bel = b_bel if obs == BLACK else w_bel
                for c in cards:
                    p_win, _ = solver._update_belief(bel, obs, c, 1)
                    p_draw, _ = solver._update_belief(bel, obs, c, 0)
                    k = (p_win, p_draw)
                    if k > best_key:
                        best_key = k
                        best_c = c
            else:
                nb = remaining_count(b_bel)
                nw = remaining_count(w_bel)
                tot = nb + nw
                pb = nb / tot if nb > 0 else 0.0
                pw = nw / tot if nw > 0 else 0.0
                for c in cards:
                    p_win = 0.0
                    p_draw = 0.0
                    if nb > 0:
                        pw_b, _ = solver._update_belief(b_bel, BLACK, c, 1)
                        pd_b, _ = solver._update_belief(b_bel, BLACK, c, 0)
                        p_win += pb * pw_b
                        p_draw += pb * pd_b
                    if nw > 0:
                        pw_w, _ = solver._update_belief(w_bel, WHITE, c, 1)
                        pd_w, _ = solver._update_belief(w_bel, WHITE, c, 0)
                        p_win += pw * pw_w
                        p_draw += pw * pd_w
                    k = (p_win, p_draw)
                    if k > best_key:
                        best_key = k
                        best_c = c
            return best_c

        def on_round(p_card: int, obs_color: str, out: int) -> None:
            nonlocal b_bel, w_bel
            if obs_color == BLACK:
                _, b_bel = solver._update_belief(b_bel, BLACK, p_card, out)
            else:
                _, w_bel = solver._update_belief(w_bel, WHITE, p_card, out)

        return choose, on_round

    return factory


def make_exact_expectimax_policy(solver: KahinSolver):
    def factory(starter: str, seed: int):
        b_bel: Belief = initial_black_belief()
        w_bel: Belief = initial_white_belief()

        def choose(state: dict) -> int:
            pmask = state["player_mask"]
            d = state["player_score"] - state["npc_score"]
            if starter == STARTER_NPC:
                card, _, _ = solver.best_action_npc(
                    pmask, b_bel, w_bel, d, state["observed_color"]
                )
            else:
                card, _, _ = solver.best_action_player(pmask, b_bel, w_bel, d)
            return card

        def on_round(p_card: int, obs_color: str, out: int) -> None:
            nonlocal b_bel, w_bel
            if obs_color == BLACK:
                _, b_bel = solver._update_belief(b_bel, BLACK, p_card, out)
            else:
                _, w_bel = solver._update_belief(w_bel, WHITE, p_card, out)

        return choose, on_round

    return factory


def make_target_coins_policy(solver: KahinSolver, target_k: int):
    def factory(starter: str, seed: int):
        b_bel: Belief = initial_black_belief()
        w_bel: Belief = initial_white_belief()

        def choose(state: dict) -> int:
            pmask = state["player_mask"]
            ps = state["player_score"]
            cs = state["npc_score"]
            if starter == STARTER_NPC:
                card, _ = solver.best_action_target_npc(
                    pmask, b_bel, w_bel, ps, cs, state["observed_color"], target_k
                )
            else:
                card, _ = solver.best_action_target_player(
                    pmask, b_bel, w_bel, ps, cs, target_k
                )
            return card

        def on_round(p_card: int, obs_color: str, out: int) -> None:
            nonlocal b_bel, w_bel
            if obs_color == BLACK:
                _, b_bel = solver._update_belief(b_bel, BLACK, p_card, out)
            else:
                _, w_bel = solver._update_belief(w_bel, WHITE, p_card, out)

        return choose, on_round

    return factory


def run_benchmark(n_per_starter: int = N_GAMES_PER_STARTER) -> Dict[str, Any]:
    solver = KahinSolver()

    strategies = [
        _run_crn_strategy("random", make_random_policy, n_per_starter),
        _run_crn_strategy("desc_8_to_0", make_desc_policy, n_per_starter),
        _run_crn_strategy("max_opposite_color", make_max_opposite_color_policy, n_per_starter),
        _run_crn_strategy("greedy_1step", make_greedy_1step_policy(solver), n_per_starter),
        _run_crn_strategy("exact_expectimax", make_exact_expectimax_policy(solver), n_per_starter),
    ]

    target_k5 = _run_crn_strategy(
        "target_coins_k5", make_target_coins_policy(solver, 5), n_per_starter
    )
    target_k6 = _run_crn_strategy(
        "target_coins_k6", make_target_coins_policy(solver, 6), n_per_starter
    )

    depth_profile = profile_depths()
    opening_table = export_opening_table(max_depth_from_start=2, solver=solver)

    report = {
        "n_games_per_starter": n_per_starter,
        "total_games_per_strategy": 2 * n_per_starter,
        "strategies": strategies,
        "target_coins_comparison": {
            "K5": target_k5,
            "K6": target_k6,
        },
        "solver_profile": depth_profile,
        "opening_table_summary": {
            "max_depth_from_start": opening_table["max_depth_from_start"],
            "num_entries": opening_table["num_entries"],
            "size_kb": opening_table["size_kb"],
        },
    }
    return report


def main() -> None:
    out_dir = Path(__file__).resolve().parents[2] / "artifacts" / "kahin"
    out_dir.mkdir(parents=True, exist_ok=True)
    report = run_benchmark(N_GAMES_PER_STARTER)
    out_path = out_dir / "benchmark_report.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved benchmark report to {out_path}")
    print("\n=== 5-Strategy Comparison (Combined 100k Games) ===")
    for s in report["strategies"]:
        c = s["combined"]
        print(
            f"{s['strategy']:20s} | avg_coins={c['avg_coins']:.4f} | "
            f"win={c['win_pct']:.2f}% | draw={c['draw_pct']:.2f}% | "
            f"avg_p={c['avg_player_score']:.4f} | 60/avg={c['games_for_60_coins']:.3f} | "
            f"time={s['elapsed_s']}s"
        )
    print("\n=== Target Coins Comparison ===")
    exp_c = report["strategies"][-1]["combined"]
    for label, tk in [("K=5", report["target_coins_comparison"]["K5"]), ("K=6", report["target_coins_comparison"]["K6"])]:
        tc = tk["combined"]
        key_p = "p_ge_5_pct" if label == "K=5" else "p_ge_6_pct"
        print(
            f"{label}: target_coins {key_p}={tc[key_p]:.3f}% (avg_coins={tc['avg_coins']:.4f}) "
            f"vs max_coins {key_p}={exp_c[key_p]:.3f}% (avg_coins={exp_c['avg_coins']:.4f})"
        )
    print("\n=== Solver Profile ===")
    print(json.dumps(report["solver_profile"], indent=2))
    print("\n=== Opening Table ===")
    print(json.dumps(report["opening_table_summary"], indent=2))


if __name__ == "__main__":
    main()
