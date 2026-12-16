"""Strongest Catch the King solver: Exact 5/K Endgame DP + Fast Belief Policy + Non-Peeking CRN Rollout."""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .rules import (
    BINGO_LINES,
    CARD_POINTS,
    CELL_LINES,
    KING_VAL,
    BeliefSummary,
    ExactBeliefEngine,
    GameState,
    Mulberry32,
    _ALL_INDICES,
    bingo_bonus_on_capture,
    step_game,
)

OPENING_CORNERS: Tuple[int, ...] = (6, 8, 16, 18)

# Tunable weights for the Fast Belief Policy (overwritten by best_weights.json once optimized)
DEFAULT_WEIGHTS: Dict[str, float] = {
    # Hand 1 (5 scout cards)
    "h1_ent": 32.0,
    "h1_pts": 0.40,
    "h1_find_k": 38.0,
    "h1_five_pen": 6.0,
    "h1_trap_bonus": 6.0,
    "h1_bingo_near": 2.0,
    "h1_use_opening": 1.0,
    # Hand 2 (2 cards) — NEVER burn on known 2 unless no unknown left (hand 3 sweeps 2s for free!)
    "h2_ent": 20.0,
    "h2_pts": 0.60,
    "h2_keep": 28.0,
    "h2_trap_harvest": 48.0,
    "h2_five_pen": 32.0,
    "h2_known_pen": 65.0,
    "h2_bingo_near": 3.0,
    # Hand 3 (2 cards) — NEVER burn on known 3 unless no unknown left (hand 4 sweeps 3s for free!)
    "h3_ent": 12.0,
    "h3_pts": 0.80,
    "h3_keep": 38.0,
    "h3_trap_harvest": 62.0,
    "h3_five_pen": 42.0,
    "h3_known_pen": 65.0,
    "h3_bingo_near": 4.5,
    # Hand 4 (1 card - Bellman + 4->K hunt)
    "h4_ent": 6.0,
    "h4_pts": 1.00,
    "h4_keep": 55.0,
    "h4_trap_harvest": 78.0,
    "h4_five_pen": 55.0,
    "h4_known_danger": 18.0,
    "h4_known_safe_pen": 70.0,
    "h4_bingo_near": 6.0,
    "h4_hunt_k_bonus": 55.0,
}

_BEST_WEIGHTS_PATH = os.path.join(os.path.dirname(__file__), "best_weights.json")


def load_weights(path: Optional[str] = None) -> Dict[str, float]:
    """Load tuned weights from best_weights.json if present, else DEFAULT_WEIGHTS."""
    p = path or _BEST_WEIGHTS_PATH
    w = dict(DEFAULT_WEIGHTS)
    if os.path.isfile(p):
        try:
            with open(p, "r", encoding="utf-8") as f:
                loaded = json.load(f)
            if isinstance(loaded, dict):
                if "weights" in loaded and isinstance(loaded["weights"], dict):
                    loaded = loaded["weights"]
                for k, v in loaded.items():
                    if k in w and isinstance(v, (int, float)):
                        w[k] = float(v)
        except Exception:
            pass
    return w


@dataclass
class MoveEval:
    cell: int
    score_key: Tuple[float, ...]
    p_gold: float
    p_silver: float
    p_650: float
    e_score: float
    reason: str = ""


def _objective_key(
    objective: str,
    p_gold: float,
    p_silver: float,
    p_650: float,
    e_score: float,
    tie: float = 0.0,
) -> Tuple[float, ...]:
    if objective == "p_gold":
        return (p_gold, p_silver, e_score, tie)
    if objective == "p_silver":
        return (p_silver, p_gold, e_score, tie)
    return (e_score, p_650, p_gold, tie)


def _near_bingo_count(captured_mask: int, cell: int) -> int:
    cnt = 0
    for li in CELL_LINES[cell]:
        lm = BINGO_LINES[li]
        if (captured_mask & lm).bit_count() == 3:
            cnt += 1
    return cnt


def _exact_knapsack_1234(pool_1234: Sequence[int], max_k: int) -> List[Dict[int, float]]:
    """
    Exact 1D knapsack DP for drawing k items without replacement from pool_1234.
    Returns dist[k] = {points_in_tens: exact_probability} for k = 0..min(max_k, len(pool_1234)).
    """
    n = len(pool_1234)
    limit = min(max_k, n)
    dp: List[Dict[int, int]] = [{} for _ in range(limit + 1)]
    dp[0][0] = 1

    for idx, val in enumerate(pool_1234):
        hi = min(idx + 1, limit)
        for j in range(hi, 0, -1):
            prev = dp[j - 1]
            cur = dp[j]
            for s, cnt in prev.items():
                ns = s + val
                cur[ns] = cur.get(ns, 0) + cnt

    out: List[Dict[int, float]] = []
    for k in range(limit + 1):
        denom = math.comb(n, k)
        inv = (1.0 / denom) if denom > 0 else 0.0
        out.append({s: cnt * inv for s, cnt in dp[k].items()})
    return out


def _best_king_guess_metrics(
    score: int,
    captured_mask: int,
    belief: BeliefSummary,
    objective: str,
) -> Tuple[int, float, float, float, float]:
    """Exact optimal move & metrics for hand == K (6)."""
    if belief.king_cell is not None and not ((captured_mask >> belief.king_cell) & 1):
        kc = belief.king_cell
        fin = score + 100 + bingo_bonus_on_capture(captured_mask, kc)
        return (
            kc,
            1.0 if fin >= 550 else 0.0,
            1.0 if fin >= 400 else 0.0,
            1.0 if fin >= 650 else 0.0,
            float(fin),
        )

    best_cell = -1
    best_key: Optional[Tuple[float, ...]] = None
    best_stats = (0.0, 0.0, 0.0, float(score))

    for u in range(25):
        if (captured_mask >> u) & 1:
            continue
        p_k = belief.p_val[u][KING_VAL]
        win_sc = score + 100 + bingo_bonus_on_capture(captured_mask, u)
        lose_sc = score
        pg = p_k * (1.0 if win_sc >= 550 else 0.0) + (1.0 - p_k) * (1.0 if lose_sc >= 550 else 0.0)
        ps = p_k * (1.0 if win_sc >= 400 else 0.0) + (1.0 - p_k) * (1.0 if lose_sc >= 400 else 0.0)
        p65 = p_k * (1.0 if win_sc >= 650 else 0.0) + (1.0 - p_k) * (1.0 if lose_sc >= 650 else 0.0)
        es = lose_sc + p_k * (win_sc - lose_sc)
        key = _objective_key(objective, pg, ps, p65, es, tie=p_k)
        if best_key is None or key > best_key:
            best_key = key
            best_cell = u
            best_stats = (pg, ps, p65, es)

    return best_cell, best_stats[0], best_stats[1], best_stats[2], best_stats[3]


def _eval_hand5_k_known_risky(
    u: int,
    score: int,
    captured_mask: int,
    belief: BeliefSummary,
    iso5_cells: Sequence[int],
    king_cell: int,
) -> Tuple[float, float, float, float]:
    """Exact 1-step + optimal continuation evaluation of a risky cell `u` when hand==5 and K is known."""
    p_trap = belief.p_trap5[u]
    p_iso = belief.p_iso5[u]
    pg = ps = p65 = es = 0.0

    # Branch 1: trapped -> 0 pts, 5 burns, K catches king_cell
    if p_trap > 0.0:
        s_trap = score + 100 + bingo_bonus_on_capture(captured_mask, king_cell)
        if s_trap >= 550:
            pg += p_trap
        if s_trap >= 400:
            ps += p_trap
        if s_trap >= 650:
            p65 += p_trap
        es += p_trap * s_trap

    # Branch 2: isolated 5 -> +50 + bingo(u), 5 burns, K catches king_cell
    if p_iso > 0.0:
        b_u = bingo_bonus_on_capture(captured_mask, u)
        m_u = captured_mask | (1 << u)
        s_iso = score + 50 + b_u + 100 + bingo_bonus_on_capture(m_u, king_cell)
        if s_iso >= 550:
            pg += p_iso
        if s_iso >= 400:
            ps += p_iso
        if s_iso >= 650:
            p65 += p_iso
        es += p_iso * s_iso

    # Branch 3: safe non-5 value v in 1..4 -> +10*v + bingo(u), keep 5, then cash best iso5 + K
    b_u = bingo_bonus_on_capture(captured_mask, u)
    m_u = captured_mask | (1 << u)
    best_iso_gain = 0
    for ic in iso5_cells:
        if ic == u:
            continue
        g = 50 + bingo_bonus_on_capture(m_u, ic) + bingo_bonus_on_capture(m_u | (1 << ic), king_cell)
        if g > best_iso_gain:
            best_iso_gain = g
    followup_pts = (best_iso_gain + 100) if best_iso_gain > 0 else (100 + bingo_bonus_on_capture(m_u, king_cell))

    for v in (1, 2, 3, 4):
        pv = belief.p_val_safe[u][v]
        if pv <= 0.0:
            continue
        s_v = score + CARD_POINTS[v] + b_u + followup_pts
        if s_v >= 550:
            pg += pv
        if s_v >= 400:
            ps += pv
        if s_v >= 650:
            p65 += pv
        es += pv * s_v

    return pg, ps, p65, es


def solve_hand5_exact(
    state: GameState,
    belief: BeliefSummary,
    objective: str = "p_gold",
) -> MoveEval:
    """Exact Optimal Stopping + 1D Knapsack DP solver for hand == 5."""
    score = state.score
    cap = state.captured_mask

    # 1. Guaranteed free sweeps: known v <= 4 with p_trap5 == 0
    free_sweeps: List[Tuple[Tuple[int, int, int], int]] = []
    for c in range(25):
        if (cap >> c) & 1:
            continue
        kv = state.known_val[c]
        if kv is not None and kv <= 4 and belief.p_trap5[c] == 0.0:
            b = bingo_bonus_on_capture(cap, c)
            free_sweeps.append(((b, kv, len(CELL_LINES[c])), c))
    if free_sweeps:
        free_sweeps.sort(reverse=True)
        best_c = free_sweeps[0][1]
        val = state.known_val[best_c] or 1
        pts = CARD_POINTS[val] + bingo_bonus_on_capture(cap, best_c)
        return MoveEval(
            cell=best_c,
            score_key=(10.0, float(pts)),
            p_gold=1.0 if score + pts >= 550 else 0.0,
            p_silver=1.0 if score + pts >= 400 else 0.0,
            p_650=1.0 if score + pts >= 650 else 0.0,
            e_score=float(score + pts),
            reason="5-Bedava Süpürme",
        )

    safe_unknown: List[int] = []
    iso5_known: List[int] = []
    for c in range(25):
        if (cap >> c) & 1:
            continue
        if belief.p_iso5[c] >= 0.999999:
            iso5_known.append(c)
        elif state.known_val[c] is None and belief.p_trap5[c] == 0.0 and belief.p_five[c] == 0.0:
            safe_unknown.append(c)

    iso5_known.sort(
        key=lambda c: (bingo_bonus_on_capture(cap, c), len(CELL_LINES[c])),
        reverse=True,
    )

    # 2. Case K is KNOWN
    if belief.king_cell is not None and not ((cap >> belief.king_cell) & 1):
        kc = belief.king_cell
        if safe_unknown:
            ent_all = (
                ExactBeliefEngine.expected_entropy_gains_all(belief.valid_indices)
                if len(safe_unknown) > 1 and belief.n_valid > 1
                else [0.0] * 25
            )
            best_u = max(
                safe_unknown,
                key=lambda u: (
                    bingo_bonus_on_capture(cap, u),
                    ent_all[u],
                    len(CELL_LINES[u]),
                ),
            )
            exp_u = sum(belief.p_val[best_u][v] * CARD_POINTS[v] for v in (1, 2, 3, 4))
            base = score + exp_u + bingo_bonus_on_capture(cap, best_u) + 100 + (50 if iso5_known else 0)
            return MoveEval(
                cell=best_u,
                score_key=(5.0, base),
                p_gold=1.0 if base >= 550 else 0.0,
                p_silver=1.0 if base >= 400 else 0.0,
                p_650=1.0 if base >= 650 else 0.0,
                e_score=base,
                reason="5-Güvenli Süpürme (K Biliniyor)",
            )

        best_eval: Optional[MoveEval] = None
        if iso5_known:
            ic = iso5_known[0]
            b_ic = bingo_bonus_on_capture(cap, ic)
            fin = score + 50 + b_ic + 100 + bingo_bonus_on_capture(cap | (1 << ic), kc)
            pg = 1.0 if fin >= 550 else 0.0
            ps = 1.0 if fin >= 400 else 0.0
            p65 = 1.0 if fin >= 650 else 0.0
            best_eval = MoveEval(
                cell=ic,
                score_key=_objective_key(objective, pg, ps, p65, float(fin), tie=1.0),
                p_gold=pg,
                p_silver=ps,
                p_650=p65,
                e_score=float(fin),
                reason="İzole 5 + Kesin K",
            )

        for u in range(25):
            if (cap >> u) & 1 or u == kc or u in iso5_known:
                continue
            pg, ps, p65, es = _eval_hand5_k_known_risky(u, score, cap, belief, iso5_known, kc)
            ev = MoveEval(
                cell=u,
                score_key=_objective_key(objective, pg, ps, p65, es, tie=1.0 - belief.p_trap5[u]),
                p_gold=pg,
                p_silver=ps,
                p_650=p65,
                e_score=es,
                reason="5-Riskli Değerlendirme (K Biliniyor)",
            )
            if best_eval is None or ev.score_key > best_eval.score_key:
                best_eval = ev

        if best_eval is not None:
            return best_eval
        fin = score + 100 + bingo_bonus_on_capture(cap, kc)
        return MoveEval(
            cell=kc,
            score_key=_objective_key(objective, float(fin >= 550), float(fin >= 400), float(fin >= 650), float(fin)),
            p_gold=float(fin >= 550),
            p_silver=float(fin >= 400),
            p_650=float(fin >= 650),
            e_score=float(fin),
            reason="Son Kare K",
        )

    # 3. Case K is UNKNOWN: Exact Optimal Stopping with 1D Knapsack DP (dp[k][pts])
    ent_all = (
        ExactBeliefEngine.expected_entropy_gains_all(belief.valid_indices)
        if len(safe_unknown) > 1 and belief.n_valid > 1
        else [0.0] * 25
    )
    ordered_safe: List[int] = []
    rem_safe = list(safe_unknown)
    sim_mask = cap
    cum_bingo = [0]
    step_k_bingo: List[int] = []
    masks_after = [cap]

    while rem_safe:
        rem_safe.sort(
            key=lambda u: (
                bingo_bonus_on_capture(sim_mask, u),
                len(CELL_LINES[u]),
                ent_all[u],
            ),
            reverse=True,
        )
        u = rem_safe.pop(0)
        b = bingo_bonus_on_capture(sim_mask, u)
        step_k_bingo.append(b)
        sim_mask |= 1 << u
        ordered_safe.append(u)
        cum_bingo.append(cum_bingo[-1] + b)
        masks_after.append(sim_mask)

    S = len(ordered_safe)
    m_non5 = belief.total_rem_non5

    pool_1234: List[int] = []
    for v in (1, 2, 3, 4):
        pool_1234.extend([v] * belief.rem_non5[v])

    dp_dist = _exact_knapsack_1234(pool_1234, S)

    best_k = 0
    best_k_key: Optional[Tuple[float, ...]] = None
    best_k_stats = (0.0, 0.0, 0.0, float(score))

    k_candidates = range(0, S + 1) if iso5_known else (range(S, S + 1) if S > 0 else range(0, 1))
    best_iso = iso5_known[0] if iso5_known else -1

    for k in k_candidates:
        pg = ps = p65 = es = 0.0
        if m_non5 <= 0:
            break

        # Hit K on step j (1 <= j <= k)
        for j in range(1, k + 1):
            p_hit_j = 1.0 / m_non5
            fixed_pts = score + cum_bingo[j - 1] + 100 + step_k_bingo[j - 1]
            dist_prev = dp_dist[j - 1] if (j - 1) < len(dp_dist) else {0: 1.0}
            for s10, prob in dist_prev.items():
                w = p_hit_j * prob
                tot = fixed_pts + s10 * 10
                if tot >= 550:
                    pg += w
                if tot >= 400:
                    ps += w
                if tot >= 650:
                    p65 += w
                es += w * tot

        # Survive first k steps without hitting K
        p_surv = max(0.0, (m_non5 - k) / m_non5)
        if p_surv > 0.0 and k < len(dp_dist):
            mask_k = masks_after[k]
            iso_pts = 0
            mask_after_iso = mask_k
            if best_iso != -1:
                iso_pts = 50 + bingo_bonus_on_capture(mask_k, best_iso)
                mask_after_iso = mask_k | (1 << best_iso)

            rem_non5_after = m_non5 - k
            if rem_non5_after > 0:
                opened_set = set(ordered_safe[:k])
                if best_iso != -1:
                    opened_set.add(best_iso)
                min_pf = 1.0
                best_k_b = 0
                for u in belief.unknown_cells:
                    if u in opened_set:
                        continue
                    pf = belief.p_five[u]
                    if pf < min_pf - 1e-9:
                        min_pf = pf
                        best_k_b = bingo_bonus_on_capture(mask_after_iso, u)
                    elif abs(pf - min_pf) <= 1e-9:
                        b = bingo_bonus_on_capture(mask_after_iso, u)
                        if b > best_k_b:
                            best_k_b = b
                p_catch_k = min(1.0, (1.0 - min_pf) / rem_non5_after)
            else:
                p_catch_k = 0.0
                best_k_b = 0

            base_pts = score + cum_bingo[k] + iso_pts
            win_k_pts = 100 + best_k_b
            for s10, prob in dp_dist[k].items():
                w = p_surv * prob
                tot_miss = base_pts + s10 * 10
                tot_hit = tot_miss + win_k_pts
                wm = w * (1.0 - p_catch_k)
                if tot_miss >= 550:
                    pg += wm
                if tot_miss >= 400:
                    ps += wm
                if tot_miss >= 650:
                    p65 += wm
                es += wm * tot_miss
                wh = w * p_catch_k
                if tot_hit >= 550:
                    pg += wh
                if tot_hit >= 400:
                    ps += wh
                if tot_hit >= 650:
                    p65 += wh
                es += wh * tot_hit

        key = _objective_key(objective, pg, ps, p65, es, tie=-0.0001 * k)
        if best_k_key is None or key > best_k_key:
            best_k_key = key
            best_k = k
            best_k_stats = (pg, ps, p65, es)

    if S > 0 and best_k >= 1:
        return MoveEval(
            cell=ordered_safe[0],
            score_key=best_k_key or (0.0,),
            p_gold=best_k_stats[0],
            p_silver=best_k_stats[1],
            p_650=best_k_stats[2],
            e_score=best_k_stats[3],
            reason=f"5-DP Devam (k*={best_k}/{S})",
        )

    best_eval_unk: Optional[MoveEval] = None
    if best_iso != -1:
        best_eval_unk = MoveEval(
            cell=best_iso,
            score_key=best_k_key or _objective_key(objective, *best_k_stats),
            p_gold=best_k_stats[0],
            p_silver=best_k_stats[1],
            p_650=best_k_stats[2],
            e_score=best_k_stats[3],
            reason="5-DP Dur & İzole 5 Al",
        )

    for u in range(25):
        if (cap >> u) & 1 or u == best_iso:
            continue
        p_trap = belief.p_trap5[u]
        p_iso = belief.p_iso5[u]
        p_k_safe = belief.p_val_safe[u][KING_VAL]
        pg = ps = p65 = es = 0.0

        if p_trap > 0.0:
            p_k_trap = belief.p_val_trap[u][KING_VAL]
            p_trap_other = max(0.0, p_trap - p_k_trap)
            if p_k_trap > 0.0:
                tot_k = score + 100 + bingo_bonus_on_capture(cap, u)
                if tot_k >= 550:
                    pg += p_k_trap
                if tot_k >= 400:
                    ps += p_k_trap
                if tot_k >= 650:
                    p65 += p_k_trap
                es += p_k_trap * tot_k
            if p_trap_other > 0.0:
                _, k_pg, k_ps, k_p65, k_es = _best_king_guess_metrics(score, cap, belief, objective)
                pg += p_trap_other * k_pg
                ps += p_trap_other * k_ps
                p65 += p_trap_other * k_p65
                es += p_trap_other * k_es

        if p_k_safe > 0.0:
            tot = score + 100 + bingo_bonus_on_capture(cap, u)
            if tot >= 550:
                pg += p_k_safe
            if tot >= 400:
                ps += p_k_safe
            if tot >= 650:
                p65 += p_k_safe
            es += p_k_safe * tot

        if p_iso > 0.0:
            b_u = bingo_bonus_on_capture(cap, u)
            _, k_pg, k_ps, k_p65, k_es = _best_king_guess_metrics(
                score + 50 + b_u, cap | (1 << u), belief, objective
            )
            pg += p_iso * k_pg
            ps += p_iso * k_ps
            p65 += p_iso * k_p65
            es += p_iso * k_es

        b_u = bingo_bonus_on_capture(cap, u)
        m_u = cap | (1 << u)
        iso_gain = 0
        m_after = m_u
        if best_iso != -1:
            iso_gain = 50 + bingo_bonus_on_capture(m_u, best_iso)
            m_after = m_u | (1 << best_iso)
        for v in (1, 2, 3, 4):
            pv = belief.p_val_safe[u][v]
            if pv <= 0.0:
                continue
            sc_v = score + CARD_POINTS[v] + b_u + iso_gain
            _, k_pg, k_ps, k_p65, k_es = _best_king_guess_metrics(sc_v, m_after, belief, objective)
            pg += pv * k_pg
            ps += pv * k_ps
            p65 += pv * k_p65
            es += pv * k_es

        ev = MoveEval(
            cell=u,
            score_key=_objective_key(objective, pg, ps, p65, es, tie=1.0 - p_trap),
            p_gold=pg,
            p_silver=ps,
            p_650=p65,
            e_score=es,
            reason="5-Riskli Değerlendirme",
        )
        if best_eval_unk is None or ev.score_key > best_eval_unk.score_key:
            best_eval_unk = ev

    assert best_eval_unk is not None
    return best_eval_unk


def rank_fast_policy_moves(
    state: GameState,
    belief: BeliefSummary,
    weights: Optional[Dict[str, float]] = None,
    objective: str = "p_gold",
) -> Tuple[List[Tuple[float, int, str]], bool]:
    """
    Rank legal moves for hand = 1..4 using the Parametric Fast Belief Policy (< 0.5 ms).
    Returns (sorted list of (score, cell, reason), is_forced_free_sweep).
    """
    w = weights if weights is not None else DEFAULT_WEIGHTS
    hand = state.current_hand
    cap = state.captured_mask

    # 1. Guaranteed Free Sweep: known_val < hand
    free_sweeps: List[Tuple[float, int, str]] = []
    for c in range(25):
        if (cap >> c) & 1:
            continue
        kv = state.known_val[c]
        if kv is not None and kv < hand:
            b = bingo_bonus_on_capture(cap, c)
            sc = 10000.0 + b * 20.0 + kv * 10.0 + len(CELL_LINES[c])
            free_sweeps.append((sc, c, "Bedava Süpürme"))
    if free_sweeps:
        free_sweeps.sort(reverse=True)
        return free_sweeps, True

    prefix = f"h{hand}_"
    w_ent = w.get(prefix + "ent", 10.0)
    use_opening = hand == 1 and w.get("h1_use_opening", 1.0) > 0.5 and belief.n_valid > 1
    ent_all = (
        ExactBeliefEngine.expected_entropy_gains_all(belief.valid_indices)
        if (w_ent != 0.0 or use_opening) and belief.n_valid > 1
        else [0.0] * 25
    )

    # 2. Adaptive Dominating-Set Opening (hand == 1)
    if use_opening:
        opening_order = (6, 18, 8, 16) if state.flash[6] is False else (6, 8, 16, 18)
        for corner in opening_order:
            if (cap >> corner) & 1 or state.known_val[corner] is not None:
                continue
            if belief.p_five[corner] == 0.0 and ent_all[corner] < 1e-6:
                break
            ranked: List[Tuple[float, int, str]] = [(5000.0, corner, "Dominating-Set Açılışı")]
            for u in belief.unknown_cells:
                if u == corner or ((cap >> u) & 1):
                    continue
                ranked.append((ent_all[u] * 20.0, u, "Alternatif Keşif"))
            ranked.sort(reverse=True)
            return ranked, False

    # 3. Check if hand == 4 danger zone is completely cleared (for 4 -> K hunt)
    danger_zone_exists = False
    if hand == 4:
        for c in range(25):
            if (cap >> c) & 1:
                continue
            kv = state.known_val[c]
            if kv is None:
                if belief.p_trap5[c] > 0.05 and belief.p_five[c] < 0.999:
                    danger_zone_exists = True
                    break
            elif kv == 4 and belief.p_trap5[c] > 0.05:
                danger_zone_exists = True
                break

    hunt_k_mode = (hand == 4) and (not danger_zone_exists) and (belief.king_cell is None)

    w_pts = w.get(prefix + "pts", 1.0)
    w_keep = w.get(prefix + "keep", 0.0)
    w_trap = w.get(prefix + "trap_harvest", w.get("h1_trap_bonus", 0.0))
    w_five = w.get(prefix + "five_pen", 15.0)
    w_near = w.get(prefix + "bingo_near", 4.0)
    w_find_k = (
        w.get("h1_find_k", 38.0)
        if hand == 1
        else (w.get("h4_hunt_k_bonus", 55.0) if hunt_k_mode else 0.0)
    )

    pts_mult = 1.10 if objective == "max_score" else 1.0

    scored: List[Tuple[float, int, str]] = []
    for c in range(25):
        if (cap >> c) & 1:
            continue
        kv = state.known_val[c]
        bingo_pts = bingo_bonus_on_capture(cap, c)
        near_b = _near_bingo_count(cap, c)

        if kv is not None:
            if kv == hand:
                if hand in (2, 3):
                    # Next hand (3 or 4) will sweep this card FOR FREE without burning!
                    sc = (CARD_POINTS[hand] + bingo_pts) * 0.5 - w.get(prefix + "known_pen", 65.0)
                    scored.append((sc, c, "Bilinen Eşleşme (Beklet)"))
                else:
                    # hand == 4 Bellman: compare guaranteed danger-zone 4 (+40+bingo) vs unknown danger cell
                    p_trap = belief.p_trap5[c]
                    sc = (
                        (CARD_POINTS[4] + bingo_pts) * w_pts * pts_mult
                        + near_b * w_near
                        + p_trap * w.get("h4_known_danger", 55.0)
                        - (1.0 - p_trap) * w.get("h4_known_safe_pen", 70.0)
                    )
                    reason = "Tehlike Bölgesi Bilinen 4" if p_trap > 0.05 else "Güvenli Bilinen 4"
                    scored.append((sc, c, reason))
            else:
                scored.append((-1000.0 - kv, c, "Yüksek Bilinen Kart"))
            continue

        pv = belief.p_val[c]
        p_keep = sum(pv[v] for v in range(1, hand))
        exp_pts = sum(pv[v] * (CARD_POINTS[v] + bingo_pts) for v in range(1, hand + 1))
        ent = ent_all[c]
        p_trap_capturable = sum(belief.p_val_trap[c][v] for v in range(1, hand + 1))
        p_five = belief.p_five[c]
        p_k = pv[KING_VAL]

        sc = (
            exp_pts * w_pts * pts_mult
            + p_keep * w_keep
            + ent * w_ent
            + p_trap_capturable * w_trap
            - p_five * w_five
            + p_k * w_find_k
            + near_b * w_near * (p_keep + pv[hand])
        )
        if hunt_k_mode:
            sc += (1.0 - p_five) * 25.0
            reason = "4→K Avı"
        elif hand >= 2 and p_trap_capturable > 0.15:
            reason = "Tehlike Bölgesi Hasadı"
        elif ent > 0.5:
            reason = "Yüksek Bilgi Kazancı"
        else:
            reason = "Dengeli Keşif"

        scored.append((sc, c, reason))

    scored.sort(reverse=True)
    return scored, False


def choose_fast_move(
    state: GameState,
    belief: Optional[BeliefSummary] = None,
    weights: Optional[Dict[str, float]] = None,
    objective: str = "p_gold",
    candidate_indices: Optional[np.ndarray] = None,
) -> MoveEval:
    """Fast policy (< 0.5 ms): Exact 5/K Endgame + Parametric Belief Policy for hand 1..4."""
    if belief is None:
        belief = ExactBeliefEngine.compute(
            state.known_val, state.flash, state.captured_mask, candidate_indices
        )
    hand = state.current_hand
    if hand == KING_VAL:
        c, pg, ps, p65, es = _best_king_guess_metrics(
            state.score, state.captured_mask, belief, objective
        )
        return MoveEval(
            cell=c,
            score_key=_objective_key(objective, pg, ps, p65, es),
            p_gold=pg,
            p_silver=ps,
            p_650=p65,
            e_score=es,
            reason="Kesin K" if belief.king_cell is not None else "K Tahmini",
        )
    if hand == 5:
        return solve_hand5_exact(state, belief, objective)

    ranked, _ = rank_fast_policy_moves(state, belief, weights, objective)
    best_sc, best_c, reason = ranked[0]
    return MoveEval(
        cell=best_c,
        score_key=(best_sc,),
        p_gold=0.0,
        p_silver=0.0,
        p_650=0.0,
        e_score=float(state.score),
        reason=reason,
    )


def _simulate_non_peeking_playout(
    sim_state: GameState,
    valid_indices: np.ndarray,
    weights: Dict[str, float],
    objective: str,
) -> int:
    """Play out sim_state to completion using ONLY observable state (strictly non-peeking)."""
    idx = valid_indices
    while not sim_state.done:
        hand = sim_state.current_hand
        # Fast-path 1: instant free sweeps for hand in 2..4 (does not change belief or burn card)
        if 2 <= hand <= 4:
            cap = sim_state.captured_mask
            kv = sim_state.known_val
            swept = False
            best_c = -1
            best_key = (-1, -1, -1)
            for c in range(25):
                if (cap >> c) & 1:
                    continue
                v = kv[c]
                if v is not None and v < hand:
                    k = (bingo_bonus_on_capture(cap, c), v, len(CELL_LINES[c]))
                    if k > best_key:
                        best_key = k
                        best_c = c
                        swept = True
            if swept:
                step_game(sim_state, best_c)
                continue

        # Fast-path 2: hand == K and K is already known
        if hand == KING_VAL:
            kv = sim_state.known_val
            kc = -1
            for c in range(25):
                if kv[c] == KING_VAL and not ((sim_state.captured_mask >> c) & 1):
                    kc = c
                    break
            if kc != -1:
                step_game(sim_state, kc)
                break

        belief = ExactBeliefEngine.compute(
            sim_state.known_val, sim_state.flash, sim_state.captured_mask, idx, already_filtered=True
        )
        ev = choose_fast_move(sim_state, belief, weights, objective, idx)
        _, _, _, val, fl = step_game(sim_state, ev.cell)
        idx = ExactBeliefEngine.filter_indices_step(idx, ev.cell, val, fl)
    return sim_state.score


def solve_crn_rollout(
    state: GameState,
    belief: Optional[BeliefSummary] = None,
    weights: Optional[Dict[str, float]] = None,
    objective: str = "p_gold",
    top_k: int = 6,
    n_rollouts: int = 64,
) -> Tuple[MoveEval, List[MoveEval]]:
    """
    Top-K Non-Peeking CRN Rollout ("Derin Analiz").
    - Uses exact 5/K endgame solver when hand in (5, K).
    - Uses instant free sweep when known_val < hand exists.
    - Otherwise evaluates top-K fast candidates (+ danger-zone known v==hand) on M=64
      consistent hidden boards sampled with state-seeded Mulberry32 CRN.
    """
    w = weights if weights is not None else DEFAULT_WEIGHTS
    if belief is None:
        belief = ExactBeliefEngine.compute(state.known_val, state.flash, state.captured_mask)

    hand = state.current_hand
    if hand in (5, KING_VAL):
        ev = choose_fast_move(state, belief, w, objective)
        return ev, [ev]

    ranked, is_free_sweep = rank_fast_policy_moves(state, belief, w, objective)
    if is_free_sweep or len(ranked) <= 1:
        best_sc, best_c, reason = ranked[0]
        ev = MoveEval(
            cell=best_c,
            score_key=(best_sc,),
            p_gold=0.0,
            p_silver=0.0,
            p_650=0.0,
            e_score=float(state.score),
            reason=reason,
        )
        return ev, [ev]

    candidates: List[Tuple[int, str]] = []
    seen = set()
    for _, c, reason in ranked[:top_k]:
        candidates.append((c, reason))
        seen.add(c)
    for _, c, reason in ranked[top_k:]:
        if state.known_val[c] == hand and belief.p_trap5[c] > 0.05 and c not in seen:
            candidates.append((c, reason))
            seen.add(c)

    rng = Mulberry32((state.state_hash() ^ 0xA5A5A5A5) & 0xFFFFFFFF)
    boards: List[Tuple[Tuple[int, ...], int]] = []
    for _ in range(n_rollouts):
        b = ExactBeliefEngine.sample_consistent_board(state, belief, rng)
        fm = 0
        for idx, val in enumerate(b):
            if val == 5:
                fm |= 1 << idx
        boards.append((b, fm))

    evals: List[MoveEval] = []
    inv_m = 1.0 / n_rollouts
    base_indices = belief.valid_indices

    for c, reason in candidates:
        c_gold = 0
        c_silver = 0
        c_650 = 0
        sum_sc = 0
        for b, fm in boards:
            sim = GameState(
                hand_idx=state.hand_idx,
                score=state.score,
                captured_mask=state.captured_mask,
                known_val=state.known_val.copy(),
                flash=state.flash.copy(),
                done=False,
                board=b,
                fives_mask=fm,
            )
            _, _, _, val0, fl0 = step_game(sim, c)
            idx0 = ExactBeliefEngine.filter_indices_step(base_indices, c, val0, fl0)
            fin = _simulate_non_peeking_playout(sim, idx0, w, objective)
            sum_sc += fin
            if fin >= 550:
                c_gold += 1
            if fin >= 400:
                c_silver += 1
            if fin >= 650:
                c_650 += 1

        pg = c_gold * inv_m
        ps = c_silver * inv_m
        p65 = c_650 * inv_m
        es = sum_sc * inv_m
        evals.append(
            MoveEval(
                cell=c,
                score_key=_objective_key(objective, pg, ps, p65, es),
                p_gold=pg,
                p_silver=ps,
                p_650=p65,
                e_score=es,
                reason=reason,
            )
        )

    evals.sort(key=lambda e: e.score_key, reverse=True)
    return evals[0], evals


def play_full_game(
    board: Tuple[int, ...],
    mode: str = "fast",
    objective: str = "p_gold",
    weights: Optional[Dict[str, float]] = None,
    top_k: int = 6,
    n_rollouts: int = 64,
) -> Tuple[int, int]:
    """
    Play a complete game on `board`.
    Returns (final_score, num_moves).
    """
    w = weights if weights is not None else DEFAULT_WEIGHTS
    state = GameState(board=board)
    idx: Optional[np.ndarray] = _ALL_INDICES
    moves = 0

    while not state.done:
        belief = ExactBeliefEngine.compute(
            state.known_val, state.flash, state.captured_mask, idx
        )
        idx = belief.valid_indices
        if mode == "deep":
            ev, _ = solve_crn_rollout(
                state, belief, w, objective, top_k=top_k, n_rollouts=n_rollouts
            )
        else:
            ev = choose_fast_move(state, belief, w, objective, idx)
        step_game(state, ev.cell)
        moves += 1

    return state.score, moves
