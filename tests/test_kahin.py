"""Unit, mathematical equivalence, and dominance tests for engines.kahin."""

from __future__ import annotations

import itertools
import math
from typing import Dict, List, Tuple

import pytest

from engines.kahin.belief import (
    BLACK,
    WHITE,
    Belief,
    current_draw_probs,
    initial_black_belief,
    initial_white_belief,
    marginal_card_probs,
    remaining_count,
    update_color_belief,
    valid_outcomes,
)
from engines.kahin.benchmark import (
    _run_crn_strategy,
    make_desc_policy,
    make_exact_expectimax_policy,
    make_greedy_1step_policy,
    make_max_opposite_color_policy,
    make_random_policy,
    make_target_coins_policy,
)
from engines.kahin.rules import (
    BLACK_CARDS,
    FULL_MASK,
    STARTER_NPC,
    STARTER_PLAYER,
    WHITE_CARDS,
    coins,
    mask_to_cards,
    round_outcome,
)
from engines.kahin.solver import KahinSolver


# ----------------------------------------------------------------------
# 1. Probability sums, marginals, and impossible outcomes
# ----------------------------------------------------------------------


def test_belief_probability_sums_and_impossible_outcomes() -> None:
    b_bel = initial_black_belief()
    w_bel = initial_white_belief()

    for color, bel, cards in ((BLACK, b_bel, BLACK_CARDS), (WHITE, w_bel, WHITE_CARDS)):
        marg = marginal_card_probs(bel, color)
        assert math.isclose(sum(marg.values()), len(cards), rel_tol=0.0, abs_tol=1e-12)
        draw = current_draw_probs(bel, color)
        assert math.isclose(sum(draw.values()), 1.0, rel_tol=0.0, abs_tol=1e-12)

        for p_card in range(9):
            probs = [update_color_belief(bel, color, p_card, o)[0] for o in (1, 0, -1)]
            assert math.isclose(sum(probs), 1.0, rel_tol=0.0, abs_tol=1e-12)

    # Impossible outcomes return (0.0, ())
    # Player plays 0 against Black {0,2,4,6,8}: player cannot win (+1)
    p_win, next_b = update_color_belief(b_bel, BLACK, 0, 1)
    assert p_win == 0.0
    assert next_b == ()
    assert valid_outcomes(b_bel, BLACK, 0) == [0, -1]

    # Player plays 8 against White {1,3,5,7}: player must win (+1)
    assert valid_outcomes(w_bel, WHITE, 8) == [1]
    assert update_color_belief(w_bel, WHITE, 8, 0) == (0.0, ())
    assert update_color_belief(w_bel, WHITE, 8, -1) == (0.0, ())


# ----------------------------------------------------------------------
# 2. Brute-force permutation equivalence (5! = 120 and 4! = 24)
# ----------------------------------------------------------------------


def _brute_force_permutation_belief(
    cards: Tuple[int, ...],
    history: List[Tuple[int, int]],
) -> Tuple[float, Dict[int, float], Dict[int, float]]:
    """Filter all len(cards)! permutations consistent with `history` of (player_card, outcome)."""
    perms = list(itertools.permutations(cards))
    valid_perms = []
    step_prob = 1.0

    current_perms = perms
    for p_card, out in history:
        t = len(valid_perms)  # unused
        _ = t
        matched = [p for p in current_perms if round_outcome(p_card, p[0]) == out]
        step_prob = len(matched) / len(current_perms)
        # Advance remaining suffix
        current_perms = [p[1:] for p in matched]

    rem_n = len(current_perms[0]) if current_perms else 0
    marg: Dict[int, float] = {c: 0.0 for c in cards}
    draw: Dict[int, float] = {c: 0.0 for c in cards}
    for p in current_perms:
        for c in p:
            marg[c] += 1.0 / len(current_perms)
        if rem_n > 0:
            draw[p[0]] += 1.0 / len(current_perms)
    return step_prob, marg, draw


@pytest.mark.parametrize(
    "color,cards,history",
    [
        (BLACK, BLACK_CARDS, [(3, 1), (4, -1), (6, 0)]),
        (BLACK, BLACK_CARDS, [(5, 1), (1, -1), (2, 1), (8, 1)]),
        (WHITE, WHITE_CARDS, [(4, 1), (3, 0)]),
        (WHITE, WHITE_CARDS, [(2, -1), (6, 1), (5, -1)]),
    ],
)
def test_exact_belief_matches_brute_force_permutations(
    color: str,
    cards: Tuple[int, ...],
    history: List[Tuple[int, int]],
) -> None:
    bel = initial_black_belief() if color == BLACK else initial_white_belief()
    last_prob = 1.0
    for p_card, out in history:
        last_prob, bel = update_color_belief(bel, color, p_card, out)
        assert last_prob > 0.0

    bf_last_prob, bf_marg, bf_draw = _brute_force_permutation_belief(cards, history)
    assert math.isclose(last_prob, bf_last_prob, rel_tol=0.0, abs_tol=1e-12)

    marg = marginal_card_probs(bel, color)
    draw = current_draw_probs(bel, color)
    for c in cards:
        assert math.isclose(marg[c], bf_marg[c], rel_tol=0.0, abs_tol=1e-12)
        assert math.isclose(draw[c], bf_draw[c], rel_tol=0.0, abs_tol=1e-12)


# ----------------------------------------------------------------------
# 3. Clamp equivalence test (d >= r and d <= -r vs unclamped (p, c) DP)
# ----------------------------------------------------------------------


def _solve_unclamped_total_coins(
    starter: str,
    pmask: int,
    b_bel: Belief,
    w_bel: Belief,
    p_score: int,
    c_score: int,
) -> float:
    memo: Dict[Tuple[str, int, Belief, Belief, int, int], float] = {}

    def v(st: str, pm: int, bb: Belief, wb: Belief, ps: int, cs: int) -> float:
        if pm == 0:
            return float(coins(ps, cs))
        key = (st, pm, bb, wb, ps, cs)
        if key in memo:
            return memo[key]
        nb = remaining_count(bb)
        nw = remaining_count(wb)
        tot = nb + nw
        if st == STARTER_NPC:
            val = 0.0
            for obs, cnt in ((BLACK, nb), (WHITE, nw)):
                if cnt == 0:
                    continue
                best_q = -1.0
                for a in mask_to_cards(pm):
                    q = 0.0
                    for o in (1, 0, -1):
                        if obs == BLACK:
                            prob, nbb = update_color_belief(bb, BLACK, a, o)
                            nwb = wb
                        else:
                            prob, nwb = update_color_belief(wb, WHITE, a, o)
                            nbb = bb
                        if prob == 0.0:
                            continue
                        q += prob * v(
                            st,
                            pm ^ (1 << a),
                            nbb,
                            nwb,
                            ps + (1 if o == 1 else 0),
                            cs + (1 if o == -1 else 0),
                        )
                    if q > best_q:
                        best_q = q
                val += (cnt / tot) * best_q
        else:
            best_q = -1.0
            for a in mask_to_cards(pm):
                q = 0.0
                for obs, cnt in ((BLACK, nb), (WHITE, nw)):
                    if cnt == 0:
                        continue
                    qc = 0.0
                    for o in (1, 0, -1):
                        if obs == BLACK:
                            prob, nbb = update_color_belief(bb, BLACK, a, o)
                            nwb = wb
                        else:
                            prob, nwb = update_color_belief(wb, WHITE, a, o)
                            nbb = bb
                        if prob == 0.0:
                            continue
                        qc += prob * v(
                            st,
                            pm ^ (1 << a),
                            nbb,
                            nwb,
                            ps + (1 if o == 1 else 0),
                            cs + (1 if o == -1 else 0),
                        )
                    q += (cnt / tot) * qc
                if q > best_q:
                    best_q = q
            val = best_q
        memo[key] = val
        return val

    return v(starter, pmask, b_bel, w_bel, p_score, c_score)


@pytest.mark.parametrize("starter", [STARTER_NPC, STARTER_PLAYER])
@pytest.mark.parametrize("p_score,c_score", [(5, 0), (6, 1), (0, 5), (1, 6), (4, 4)])
def test_clamp_equivalence_against_unclamped_dp(
    starter: str,
    p_score: int,
    c_score: int,
) -> None:
    # Advance 5 turns so r = 4 remaining turns (tests both d >= r and d <= -r)
    b_bel = initial_black_belief()
    w_bel = initial_white_belief()
    _, b_bel = update_color_belief(b_bel, BLACK, 5, 1)
    _, b_bel = update_color_belief(b_bel, BLACK, 3, -1)
    _, b_bel = update_color_belief(b_bel, BLACK, 7, 1)
    _, w_bel = update_color_belief(w_bel, WHITE, 4, 1)
    _, w_bel = update_color_belief(w_bel, WHITE, 2, -1)
    pmask = (1 << 0) | (1 << 1) | (1 << 6) | (1 << 8)  # r = 4

    solver = KahinSolver()
    clamped_total = p_score + solver.solve_value(
        starter, pmask, b_bel, w_bel, p_score - c_score
    )
    unclamped_total = _solve_unclamped_total_coins(
        starter, pmask, b_bel, w_bel, p_score, c_score
    )
    assert math.isclose(clamped_total, unclamped_total, rel_tol=0.0, abs_tol=1e-12)


# ----------------------------------------------------------------------
# 4. Analytical root E[coins] vs 50,000-game Monte Carlo (< 0.08 diff)
# ----------------------------------------------------------------------


def test_analytical_vs_monte_carlo_50k() -> None:
    solver = KahinSolver()
    b0 = initial_black_belief()
    w0 = initial_white_belief()

    v_npc = solver.solve_value(STARTER_NPC, FULL_MASK, b0, w0, 0)
    v_player = solver.solve_value(STARTER_PLAYER, FULL_MASK, b0, w0, 0)

    res = _run_crn_strategy(
        "exact_expectimax",
        make_exact_expectimax_policy(solver),
        n_per_starter=50_000,
    )
    mc_npc = res["npc_starts"]["avg_coins"]
    mc_player = res["player_starts"]["avg_coins"]

    assert abs(v_npc - mc_npc) < 0.08, f"NPC diff too large: {v_npc} vs {mc_npc}"
    assert abs(v_player - mc_player) < 0.08, f"Player diff too large: {v_player} vs {mc_player}"


# ----------------------------------------------------------------------
# 5. Strategy dominance & target_coins non-inferiority
# ----------------------------------------------------------------------


def test_strategy_dominance_and_target_coins() -> None:
    solver = KahinSolver()
    n_per = 10_000

    res_rand = _run_crn_strategy("random", make_random_policy, n_per)
    res_desc = _run_crn_strategy("desc_8_to_0", make_desc_policy, n_per)
    res_opp = _run_crn_strategy("max_opposite_color", make_max_opposite_color_policy, n_per)
    res_greedy = _run_crn_strategy("greedy_1step", make_greedy_1step_policy(solver), n_per)
    res_exact = _run_crn_strategy("exact_expectimax", make_exact_expectimax_policy(solver), n_per)

    exact_avg = res_exact["combined"]["avg_coins"]
    assert exact_avg > res_greedy["combined"]["avg_coins"]
    assert exact_avg > res_opp["combined"]["avg_coins"]
    assert exact_avg > res_desc["combined"]["avg_coins"]
    assert exact_avg > res_rand["combined"]["avg_coins"]

    res_k5 = _run_crn_strategy("target_k5", make_target_coins_policy(solver, 5), n_per)
    res_k6 = _run_crn_strategy("target_k6", make_target_coins_policy(solver, 6), n_per)

    # target_coins must not fall below max_coins on P(coins >= K) (allow tiny MC sampling tolerance of 0.1% if tied)
    assert res_k5["combined"]["p_ge_5_pct"] >= res_exact["combined"]["p_ge_5_pct"] - 0.1
    assert res_k6["combined"]["p_ge_6_pct"] >= res_exact["combined"]["p_ge_6_pct"] - 0.1
