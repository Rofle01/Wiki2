"""50,000-game CRN Monte Carlo benchmark comparing Yutnori strategies against Exact Bellman MDP."""

from __future__ import annotations

import json
import time
from typing import Tuple

import numpy as np
import torch

from .pc_ai import _DIST_TO_FINISH, _action_src_dst, choose_pc_action
from .rules import (
    EXTRA_ROLLS,
    FINISH,
    HOME,
    NUM_ROLLS,
    ROLL_BACKDO,
    ROLL_DO,
    ROLL_MO,
    ROLL_NAMES,
    apply_move,
    get_legal_actions,
    get_pc_probs,
    get_player_probs,
    player_starts_opening,
)
from .solver import (
    INIT_SCORE_BUCKET,
    MAX_THROWS,
    NUM_SCORE_BUCKETS,
    YutnoriSolver,
    _reward_vector,
)

NUM_GAMES = 50_000
SEED = 20261214


def _sample_from_cdf(cdf: np.ndarray, u: float) -> int:
    idx = int(np.searchsorted(cdf, u, side="right"))
    return min(idx, len(cdf) - 1)


def _extract_policy_tables(solver: YutnoriSolver, objective: str) -> dict:
    """Extract compact uint8 policy arrays on GPU from solved value tables for fast simulation."""
    tbl = solver.solve(objective)
    device = solver.device
    B = solver.num_b
    S = NUM_SCORE_BUCKETS

    p_next_b_t = torch.from_numpy(solver.p_next_b).to(device=device, dtype=torch.int64)
    p_delta_s_t = torch.from_numpy(solver.p_delta_s).to(device=device, dtype=torch.int64)
    s_grid = torch.arange(S, device=device, dtype=torch.int64)
    R = _reward_vector(objective, device)
    P_norm_t = torch.from_numpy(solver.P_norm_np).to(device).t()
    P_extra_t = torch.from_numpy(solver.P_extra_np).to(device).t()

    menu_norm = np.zeros((MAX_THROWS + 1, B, S), dtype=np.uint8)
    menu_extra = np.zeros((MAX_THROWS + 1, B, S), dtype=np.uint8)
    act_norm = np.zeros((MAX_THROWS + 1, B, S, NUM_ROLLS), dtype=np.uint8)
    act_extra = np.zeros((MAX_THROWS + 1, B, S, NUM_ROLLS), dtype=np.uint8)

    def _compute_layer(V_ext_t: torch.Tensor, V_cn_t: torch.Tensor, cost: int, P_t: torch.Tensor):
        Q = torch.empty((B, S, NUM_ROLLS), device=device, dtype=torch.float32)
        acts = torch.zeros((B, S, NUM_ROLLS), device=device, dtype=torch.uint8)
        for r in range(NUM_ROLLS):
            target = V_ext_t if r in EXTRA_ROLLS else V_cn_t
            nb0 = p_next_b_t[:, r, 0]
            ds0 = p_delta_s_t[:, r, 0]
            s0 = torch.clamp(s_grid.unsqueeze(0) - cost + ds0.unsqueeze(1), 0, S - 1)
            v0 = torch.where((nb0 == -1).unsqueeze(1), R[s0], target[torch.clamp(nb0, min=0).unsqueeze(1), s0])

            nb1 = p_next_b_t[:, r, 1]
            valid1 = (nb1 != -3).unsqueeze(1)
            if valid1.any():
                ds1 = p_delta_s_t[:, r, 1]
                s1 = torch.clamp(s_grid.unsqueeze(0) - cost + ds1.unsqueeze(1), 0, S - 1)
                v1 = torch.where((nb1 == -1).unsqueeze(1), R[s1], target[torch.clamp(nb1, min=0).unsqueeze(1), s1])
                choose1 = valid1 & (v1 > v0)
                Q[:, :, r] = torch.where(choose1, v1, v0)
                acts[:, :, r] = choose1.to(torch.uint8)
            else:
                Q[:, :, r] = v0
        menus = torch.matmul(Q, P_t).argmax(dim=-1).to(torch.uint8)
        return menus.cpu().numpy(), acts.cpu().numpy()

    for t in range(MAX_THROWS + 1):
        V_ext_t = tbl["V_p_extra"][t].to(device)
        V_cn_t = tbl["V_c_norm"][t].to(device)
        m_e, a_e = _compute_layer(V_ext_t, V_cn_t, cost=0, P_t=P_extra_t)
        menu_extra[t] = m_e
        act_extra[t] = a_e

        if t >= 1:
            V_ext_prev = tbl["V_p_extra"][t - 1].to(device)
            V_cn_prev = tbl["V_c_norm"][t - 1].to(device)
            m_n, a_n = _compute_layer(V_ext_prev, V_cn_prev, cost=1, P_t=P_norm_t)
            menu_norm[t] = m_n
            act_norm[t] = a_n

    best_open, _, v_p_root, v_c_root, best_open_ev = solver.best_opening_menu(objective)
    return {
        "menu_norm": menu_norm,
        "menu_extra": menu_extra,
        "act_norm": act_norm,
        "act_extra": act_extra,
        "open_menu": best_open,
        "v_p_root": v_p_root,
        "v_c_root": v_c_root,
        "best_open_ev": best_open_ev,
    }


def _furthest_piece_action(p_pair: Tuple[int, int], roll: int) -> int:
    actions = get_legal_actions(p_pair, roll)
    if len(actions) == 1:
        return actions[0]
    best_a = actions[0]
    best_prog = -9999
    for a in actions:
        src, dst = _action_src_dst(p_pair, a, roll)
        prog = -_DIST_TO_FINISH[dst] if src > HOME else (-100 - _DIST_TO_FINISH[dst])
        if prog > best_prog:
            best_prog = prog
            best_a = a
    return best_a


def _heuristic_basic_menu(p_pair: Tuple[int, int], c_pair: Tuple[int, int]) -> int:
    # Check if any single roll gives capture or finish; otherwise prefer shortcut (22, 10, 5) or Mo
    best_r = ROLL_MO
    best_score = -1
    for r in range(NUM_ROLLS):
        for a in get_legal_actions(p_pair, r):
            _, dst = _action_src_dst(p_pair, a, r)
            _, _, cap, fin = apply_move(p_pair, c_pair, a, r)
            sc = cap * 100 + fin * 80 + (30 if dst == 22 else 20 if dst == 10 else 10 if dst == 5 else 0)
            if sc > best_score:
                best_score = sc
                best_r = r
    return best_r if best_score > 0 else ROLL_MO


def _backdo_ambush_menu(p_pair: Tuple[int, int], c_pair: Tuple[int, int]) -> int:
    pa, pb = p_pair
    if pa == 1 or pb == 1:
        return ROLL_BACKDO
    if pa == HOME and (pb == HOME or pb == FINISH):
        return ROLL_DO
    return _heuristic_basic_menu(p_pair, c_pair)


def simulate_strategy(
    solver: YutnoriSolver,
    strategy_name: str,
    num_games: int = NUM_GAMES,
    seed: int = SEED,
    policy: dict | None = None,
) -> dict:
    """Simulate num_games with CRN RNG stream and return metrics."""
    cfg = solver.cfg
    p_norm_cdfs = [np.cumsum(get_player_probs(cfg, m, False)) for m in range(NUM_ROLLS)]
    p_extra_cdfs = [np.cumsum(get_player_probs(cfg, m, True)) for m in range(NUM_ROLLS)]
    pc_norm_cdf = np.cumsum(get_pc_probs(cfg, False))
    pc_extra_cdf = np.cumsum(get_pc_probs(cfg, True))

    p_next_b = solver.p_next_b
    p_delta_s = solver.p_delta_s
    c_next_b = solver.c_next_b
    c_delta_s = solver.c_delta_s
    idx_to_state = solver.idx_to_state
    b_init = solver.b_init

    wins = 0
    gold = 0
    silver_plus = 0
    total_score = 0

    for g_idx in range(num_games):
        # Independent per-game CRN uniform stream (no cross-game stream drift)
        game_rng = np.random.default_rng(seed + g_idx)
        u_stream = game_rng.random(120)
        u_idx = 0

        # Opening throw
        if strategy_name.startswith("exact_mdp_"):
            open_m = policy["open_menu"]
        elif strategy_name == "mo_spam":
            open_m = ROLL_MO
        elif strategy_name == "heuristic_basic":
            open_m = ROLL_BACKDO
        elif strategy_name == "backdo_ambush":
            open_m = ROLL_BACKDO
        else:
            raise ValueError(strategy_name)

        p_open_roll = _sample_from_cdf(p_norm_cdfs[open_m], u_stream[u_idx])
        c_open_roll = _sample_from_cdf(pc_norm_cdf, u_stream[u_idx + 1])
        u_idx += 2

        player_turn = player_starts_opening(p_open_roll, c_open_roll)
        b = b_init
        s = INIT_SCORE_BUCKET
        t = MAX_THROWS
        is_extra = False
        final_score = 0

        while True:
            if u_idx >= len(u_stream):
                u_stream = np.concatenate([u_stream, game_rng.random(64)])
            u = u_stream[u_idx]
            u_idx += 1

            if player_turn:
                if not is_extra and t == 0:
                    final_score = 0
                    break

                pa, pb, ca, cb = idx_to_state[b]
                p_pair = (pa, pb)
                c_pair = (ca, cb)

                if strategy_name.startswith("exact_mdp_"):
                    m = int(policy["menu_extra"][t, b, s] if is_extra else policy["menu_norm"][t, b, s])
                elif strategy_name == "mo_spam":
                    m = ROLL_MO
                elif strategy_name == "heuristic_basic":
                    m = _heuristic_basic_menu(p_pair, c_pair)
                elif strategy_name == "backdo_ambush":
                    m = _backdo_ambush_menu(p_pair, c_pair)

                roll = _sample_from_cdf(p_extra_cdfs[m] if is_extra else p_norm_cdfs[m], u)

                if strategy_name.startswith("exact_mdp_"):
                    act = int(policy["act_extra"][t, b, s, roll] if is_extra else policy["act_norm"][t, b, s, roll])
                elif strategy_name == "mo_spam":
                    act = _furthest_piece_action(p_pair, roll)
                elif strategy_name in ("heuristic_basic", "backdo_ambush"):
                    act = choose_pc_action(p_pair, c_pair, roll)

                cost = 0 if is_extra else 1
                if not is_extra:
                    t -= 1

                nb = int(p_next_b[b, roll, act])
                ds = int(p_delta_s[b, roll, act])
                s = max(0, min(NUM_SCORE_BUCKETS - 1, s - cost + ds))

                if nb == -1:
                    final_score = 10 * s
                    wins += 1
                    break

                b = nb
                if roll in EXTRA_ROLLS:
                    is_extra = True
                else:
                    is_extra = False
                    if t == 0:
                        final_score = 0
                        break
                    player_turn = False
            else:
                roll = _sample_from_cdf(pc_extra_cdf if is_extra else pc_norm_cdf, u)
                nb = int(c_next_b[b, roll])
                ds = int(c_delta_s[b, roll])
                s = max(0, min(NUM_SCORE_BUCKETS - 1, s + ds))

                if nb == -2:
                    final_score = 0
                    break

                b = nb
                if roll in EXTRA_ROLLS:
                    is_extra = True
                else:
                    is_extra = False
                    player_turn = True

        total_score += final_score
        if final_score >= 220:
            gold += 1
        if final_score >= 150:
            silver_plus += 1

    return {
        "strategy": strategy_name,
        "num_games": num_games,
        "gold_rate": gold / num_games,
        "silver_plus_rate": silver_plus / num_games,
        "win_rate": wins / num_games,
        "avg_score": total_score / num_games,
    }


def run_benchmark(num_games: int = NUM_GAMES, seed: int = SEED) -> dict:
    """Run full benchmark and write artifacts/yutnori/benchmark_report.json."""
    solver = YutnoriSolver()
    t0 = time.perf_counter()
    gold_tbl = solver.solve("gold")
    silver_tbl = solver.solve("silver")

    gold_policy = _extract_policy_tables(solver, "gold")
    silver_policy = _extract_policy_tables(solver, "silver")

    results = {}
    for name, pol in (
        ("mo_spam", None),
        ("heuristic_basic", None),
        ("backdo_ambush", None),
        ("exact_mdp_gold", gold_policy),
        ("exact_mdp_silver", silver_policy),
    ):
        results[name] = simulate_strategy(solver, name, num_games=num_games, seed=seed, policy=pol)

    open_m_g, open_evs_g, vp_g, vc_g, tot_g = solver.best_opening_menu("gold")
    open_m_s, open_evs_s, vp_s, vc_s, tot_s = solver.best_opening_menu("silver")

    report = {
        "num_games": num_games,
        "seed": seed,
        "board_states_B": solver.num_b,
        "device": str(solver.device),
        "solve_seconds": {
            "gold": gold_tbl["solve_seconds"],
            "silver": silver_tbl["solve_seconds"],
        },
        "total_benchmark_seconds": time.perf_counter() - t0,
        "analytical_root": {
            "gold": {
                "V_p_norm_20_25_b_init": vp_g,
                "V_c_norm_20_25_b_init": vc_g,
                "optimal_opening_menu_idx": open_m_g,
                "optimal_opening_menu_name": ROLL_NAMES[open_m_g],
                "opening_menu_evs": {ROLL_NAMES[i]: float(open_evs_g[i]) for i in range(NUM_ROLLS)},
                "theoretical_gold_rate": tot_g,
            },
            "silver": {
                "V_p_norm_20_25_b_init": vp_s,
                "V_c_norm_20_25_b_init": vc_s,
                "optimal_opening_menu_idx": open_m_s,
                "optimal_opening_menu_name": ROLL_NAMES[open_m_s],
                "opening_menu_evs": {ROLL_NAMES[i]: float(open_evs_s[i]) for i in range(NUM_ROLLS)},
                "theoretical_silver_plus_rate": tot_s,
            },
        },
        "strategies": results,
    }

    out_path = solver.artifacts_dir / "benchmark_report.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    return report


def main() -> None:
    report = run_benchmark()
    print(f"Board states B = {report['board_states_B']} | Device = {report['device']}")
    print(
        f"Solve times: gold={report['solve_seconds']['gold']:.2f}s, "
        f"silver={report['solve_seconds']['silver']:.2f}s"
    )
    print("\n--- 50,000-Game CRN Benchmark ---")
    print(f"{'Strategy':<20} {'Gold (>=220)':>13} {'Silver+ (>=150)':>16} {'Win Rate':>10} {'Avg Score':>11}")
    for name, m in report["strategies"].items():
        print(
            f"{name:<20} {m['gold_rate']*100:>12.2f}% {m['silver_plus_rate']*100:>15.2f}% "
            f"{m['win_rate']*100:>9.2f}% {m['avg_score']:>11.2f}"
        )

    rg = report["analytical_root"]["gold"]
    print("\n--- Exact Analytical Root (Gold) ---")
    print(
        f"V_p_norm(20,25,init)={rg['V_p_norm_20_25_b_init']*100:.2f}%, "
        f"V_c_norm(20,25,init)={rg['V_c_norm_20_25_b_init']*100:.2f}%, "
        f"Optimal opening menu={rg['optimal_opening_menu_name']} ({rg['optimal_opening_menu_idx']}), "
        f"Theoretical Gold={rg['theoretical_gold_rate']*100:.2f}%"
    )


if __name__ == "__main__":
    main()
