"""Exact Expectimax solver for Kahin Yarismasi (max_coins and target_coins modes)."""

from __future__ import annotations

import json
import time
from typing import Any, Dict, List, Optional, Tuple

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
    FULL_MASK,
    STARTER_NPC,
    STARTER_PLAYER,
    coins,
)

# Precompute available cards for every 9-bit player_mask (0..511)
_MASK_CARDS: Tuple[Tuple[int, ...], ...] = tuple(
    tuple(c for c in range(9) if (m >> c) & 1) for m in range(512)
)
_POPCOUNT: Tuple[int, ...] = tuple(m.bit_count() for m in range(512))

MaxCoinsKey = Tuple[int, int, int, int, int]
TargetCoinsKey = Tuple[int, int, int, int, int, int, int]


def _clamp_d(d: int, r: int) -> int:
    if d >= r:
        return r
    if d <= -r:
        return -r
    return d


class KahinSolver:
    """Memoized exact Expectimax solver for Kahin Yarismasi."""

    def __init__(self) -> None:
        self._memo_max: Dict[MaxCoinsKey, float] = {}
        self._memo_target: Dict[TargetCoinsKey, Tuple[float, float]] = {}
        self._belief_to_id: Dict[Belief, int] = {}
        self._id_to_belief: List[Belief] = []
        self._id_rem_count: List[int] = []
        self._trans_cache: Dict[Tuple[int, int, int, int], Tuple[float, int]] = {}

    def clear_cache(self) -> None:
        self._memo_max.clear()
        self._memo_target.clear()
        self._belief_to_id.clear()
        self._id_to_belief.clear()
        self._id_rem_count.clear()
        self._trans_cache.clear()

    def stats(self) -> Dict[str, int]:
        return {
            "memo_max_coins_states": len(self._memo_max),
            "memo_target_states": len(self._memo_target),
            "belief_cache_size": len(self._trans_cache),
        }

    def _intern(self, bel: Belief) -> int:
        bid = self._belief_to_id.get(bel)
        if bid is None:
            bid = len(self._id_to_belief)
            self._belief_to_id[bel] = bid
            self._id_to_belief.append(bel)
            self._id_rem_count.append(remaining_count(bel))
        return bid

    def _trans_id(self, bid: int, color_idx: int, player_card: int, outcome: int) -> Tuple[float, int]:
        key = (bid, color_idx, player_card, outcome)
        cached = self._trans_cache.get(key)
        if cached is not None:
            return cached
        color = BLACK if color_idx == 0 else WHITE
        prob, next_bel = update_color_belief(self._id_to_belief[bid], color, player_card, outcome)
        next_bid = self._intern(next_bel) if prob > 0.0 else -1
        res = (prob, next_bid)
        self._trans_cache[key] = res
        return res

    def _update_belief(
        self,
        belief: Belief,
        color: str,
        player_card: int,
        outcome: int,
    ) -> Tuple[float, Belief]:
        bid = self._intern(belief)
        cidx = 0 if color == BLACK else 1
        prob, nbid = self._trans_id(bid, cidx, player_card, outcome)
        if prob == 0.0:
            return (0.0, ())
        return (prob, self._id_to_belief[nbid])

    # ------------------------------------------------------------------
    # Mode A: max_coins
    # ------------------------------------------------------------------

    def solve_value(
        self,
        starter: str,
        player_mask: int,
        b_bel: Belief,
        w_bel: Belief,
        d: int,
    ) -> float:
        """Return V(starter, player_mask, b_bel, w_bel, d).

        Total expected coins from a state with player score p_score is:
            p_score + solve_value(starter, player_mask, b_bel, w_bel, p_score - c_score)
        """
        st = 0 if starter == STARTER_NPC else 1
        bid = self._intern(b_bel)
        wid = self._intern(w_bel)
        return self._solve_value_id(st, player_mask, bid, wid, d)

    def _solve_value_id(
        self,
        st: int,
        pmask: int,
        bid: int,
        wid: int,
        d: int,
    ) -> float:
        r = _POPCOUNT[pmask]
        if r == 0:
            return float(d) if d > 0 else 0.0

        if d > r:
            return float(d - r) + self._solve_value_id(st, pmask, bid, wid, r)
        dc = -r if d <= -r else d

        key: MaxCoinsKey = (st, pmask, bid, wid, dc)
        cached = self._memo_max.get(key)
        if cached is not None:
            return cached

        n_b = self._id_rem_count[bid]
        n_w = self._id_rem_count[wid]
        total_npc = n_b + n_w

        if st == 0:  # STARTER_NPC
            val = 0.0
            if n_b > 0:
                _, qb, _ = self._best_action_npc_id(pmask, bid, wid, dc, 0)
                val += (n_b / total_npc) * qb
            if n_w > 0:
                _, qw, _ = self._best_action_npc_id(pmask, bid, wid, dc, 1)
                val += (n_w / total_npc) * qw
        else:
            _, val, _ = self._best_action_player_id(pmask, bid, wid, dc)

        self._memo_max[key] = val
        return val

    def best_action_npc(
        self,
        player_mask: int,
        b_bel: Belief,
        w_bel: Belief,
        d: int,
        observed_color: str,
    ) -> Tuple[int, float, Dict[int, float]]:
        """Decision node when starter == 'npc' and NPC card color is observed."""
        bid = self._intern(b_bel)
        wid = self._intern(w_bel)
        cidx = 0 if observed_color == BLACK else 1
        return self._best_action_npc_id(player_mask, bid, wid, d, cidx)

    def _best_action_npc_id(
        self,
        pmask: int,
        bid: int,
        wid: int,
        d: int,
        cidx: int,
    ) -> Tuple[int, float, Dict[int, float]]:
        r = _POPCOUNT[pmask]
        dc = _clamp_d(d, r)
        offset = float(d - r) if d > r else 0.0

        q_values: Dict[int, float] = {}
        best_card = -1
        best_q = -1.0

        target_bid = bid if cidx == 0 else wid
        for a in _MASK_CARDS[pmask]:
            next_pmask = pmask ^ (1 << a)
            q = 0.0
            for o in (1, 0, -1):
                prob, n_id = self._trans_id(target_bid, cidx, a, o)
                if prob == 0.0:
                    continue
                nb = n_id if cidx == 0 else bid
                nw = wid if cidx == 0 else n_id
                imm_p = 1.0 if o == 1 else 0.0
                q += prob * (imm_p + self._solve_value_id(0, next_pmask, nb, nw, dc + o))

            q_total = q + offset
            q_values[a] = q_total
            if best_card == -1 or q_total > best_q + 1e-12:
                best_card = a
                best_q = q_total

        return best_card, best_q, q_values

    def best_action_player(
        self,
        player_mask: int,
        b_bel: Belief,
        w_bel: Belief,
        d: int,
    ) -> Tuple[int, float, Dict[int, float]]:
        """Decision node when starter == 'player'."""
        bid = self._intern(b_bel)
        wid = self._intern(w_bel)
        return self._best_action_player_id(player_mask, bid, wid, d)

    def _best_action_player_id(
        self,
        pmask: int,
        bid: int,
        wid: int,
        d: int,
    ) -> Tuple[int, float, Dict[int, float]]:
        r = _POPCOUNT[pmask]
        dc = _clamp_d(d, r)
        offset = float(d - r) if d > r else 0.0

        n_b = self._id_rem_count[bid]
        n_w = self._id_rem_count[wid]
        total_npc = n_b + n_w
        p_b = n_b / total_npc if n_b > 0 else 0.0
        p_w = n_w / total_npc if n_w > 0 else 0.0

        q_values: Dict[int, float] = {}
        best_card = -1
        best_q = -1.0

        for a in _MASK_CARDS[pmask]:
            next_pmask = pmask ^ (1 << a)
            q = 0.0
            if n_b > 0:
                qb = 0.0
                for o in (1, 0, -1):
                    prob, nbid = self._trans_id(bid, 0, a, o)
                    if prob == 0.0:
                        continue
                    imm_p = 1.0 if o == 1 else 0.0
                    qb += prob * (imm_p + self._solve_value_id(1, next_pmask, nbid, wid, dc + o))
                q += p_b * qb
            if n_w > 0:
                qw = 0.0
                for o in (1, 0, -1):
                    prob, nwid = self._trans_id(wid, 1, a, o)
                    if prob == 0.0:
                        continue
                    imm_p = 1.0 if o == 1 else 0.0
                    qw += prob * (imm_p + self._solve_value_id(1, next_pmask, bid, nwid, dc + o))
                q += p_w * qw

            q_total = q + offset
            q_values[a] = q_total
            if best_card == -1 or q_total > best_q + 1e-12:
                best_card = a
                best_q = q_total

        return best_card, best_q, q_values

    # ------------------------------------------------------------------
    # Mode B: target_coins (P(coins >= K) with E[coins] tie-break)
    # ------------------------------------------------------------------

    def solve_target(
        self,
        starter: str,
        player_mask: int,
        b_bel: Belief,
        w_bel: Belief,
        p_score: int,
        c_score: int,
        target_k: int,
    ) -> Tuple[float, float]:
        """Return (P(final_coins >= target_k), E[final_coins]) from this state."""
        st = 0 if starter == STARTER_NPC else 1
        bid = self._intern(b_bel)
        wid = self._intern(w_bel)
        return self._solve_target_id(st, player_mask, bid, wid, p_score, c_score, target_k)

    def _solve_target_id(
        self,
        st: int,
        pmask: int,
        bid: int,
        wid: int,
        p_score: int,
        c_score: int,
        target_k: int,
    ) -> Tuple[float, float]:
        r = _POPCOUNT[pmask]
        if r == 0:
            c_final = coins(p_score, c_score)
            return (1.0 if c_final >= target_k else 0.0, float(c_final))

        if p_score >= target_k:
            e_coins = float(p_score) + self._solve_value_id(
                st, pmask, bid, wid, p_score - c_score
            )
            return (1.0, e_coins)

        max_reachable = (p_score + r) + max(0, (p_score + r) - c_score)
        if max_reachable < target_k:
            e_coins = float(p_score) + self._solve_value_id(
                st, pmask, bid, wid, p_score - c_score
            )
            return (0.0, e_coins)

        key: TargetCoinsKey = (st, pmask, bid, wid, p_score, c_score, target_k)
        cached = self._memo_target.get(key)
        if cached is not None:
            return cached

        n_b = self._id_rem_count[bid]
        n_w = self._id_rem_count[wid]
        total_npc = n_b + n_w

        if st == 0:
            prob_sum = 0.0
            exp_sum = 0.0
            if n_b > 0:
                _, (pb, eb) = self._best_action_target_npc_id(
                    pmask, bid, wid, p_score, c_score, 0, target_k
                )
                prob_sum += (n_b / total_npc) * pb
                exp_sum += (n_b / total_npc) * eb
            if n_w > 0:
                _, (pw, ew) = self._best_action_target_npc_id(
                    pmask, bid, wid, p_score, c_score, 1, target_k
                )
                prob_sum += (n_w / total_npc) * pw
                exp_sum += (n_w / total_npc) * ew
            res = (prob_sum, exp_sum)
        else:
            _, res = self._best_action_target_player_id(
                pmask, bid, wid, p_score, c_score, target_k
            )

        self._memo_target[key] = res
        return res

    def best_action_target_npc(
        self,
        player_mask: int,
        b_bel: Belief,
        w_bel: Belief,
        p_score: int,
        c_score: int,
        observed_color: str,
        target_k: int,
    ) -> Tuple[int, Tuple[float, float]]:
        """Decision node for target_coins when starter == 'npc'."""
        bid = self._intern(b_bel)
        wid = self._intern(w_bel)
        cidx = 0 if observed_color == BLACK else 1
        return self._best_action_target_npc_id(
            player_mask, bid, wid, p_score, c_score, cidx, target_k
        )

    def all_actions_target_npc(
        self,
        player_mask: int,
        b_bel: Belief,
        w_bel: Belief,
        p_score: int,
        c_score: int,
        observed_color: str,
        target_k: int,
    ) -> Tuple[int, Tuple[float, float], Dict[int, Tuple[float, float]]]:
        """Return (best_card, best_val, {card: (p_reach, e_coins)}) for target_coins when starter == 'npc'."""
        bid = self._intern(b_bel)
        wid = self._intern(w_bel)
        cidx = 0 if observed_color == BLACK else 1
        r = _POPCOUNT[player_mask]
        max_reachable = (p_score + r) + max(0, (p_score + r) - c_score)
        if p_score >= target_k or max_reachable < target_k:
            a_opt, q_opt, q_map = self._best_action_npc_id(
                player_mask, bid, wid, p_score - c_score, cidx
            )
            p_val = 1.0 if p_score >= target_k else 0.0
            all_vals = {a: (p_val, float(p_score) + qv) for a, qv in q_map.items()}
            return a_opt, (p_val, float(p_score) + q_opt), all_vals

        best_card = -1
        best_val = (-1.0, -1.0)
        all_vals: Dict[int, Tuple[float, float]] = {}
        target_bid = bid if cidx == 0 else wid

        for a in _MASK_CARDS[player_mask]:
            next_pmask = player_mask ^ (1 << a)
            p_reach = 0.0
            e_coins = 0.0
            for o in (1, 0, -1):
                prob, n_id = self._trans_id(target_bid, cidx, a, o)
                if prob == 0.0:
                    continue
                nb = n_id if cidx == 0 else bid
                nw = wid if cidx == 0 else n_id
                np_score = p_score + (1 if o == 1 else 0)
                nc_score = c_score + (1 if o == -1 else 0)
                sub_p, sub_e = self._solve_target_id(
                    0, next_pmask, nb, nw, np_score, nc_score, target_k
                )
                p_reach += prob * sub_p
                e_coins += prob * sub_e
            all_vals[a] = (p_reach, e_coins)
            if _is_better_target((p_reach, e_coins), best_val):
                best_card = a
                best_val = (p_reach, e_coins)

        return best_card, best_val, all_vals

    def _best_action_target_npc_id(
        self,
        pmask: int,
        bid: int,
        wid: int,
        p_score: int,
        c_score: int,
        cidx: int,
        target_k: int,
    ) -> Tuple[int, Tuple[float, float]]:
        r = _POPCOUNT[pmask]
        max_reachable = (p_score + r) + max(0, (p_score + r) - c_score)
        if p_score >= target_k or max_reachable < target_k:
            a_opt, q_opt, _ = self._best_action_npc_id(
                pmask, bid, wid, p_score - c_score, cidx
            )
            p_val = 1.0 if p_score >= target_k else 0.0
            return a_opt, (p_val, float(p_score) + q_opt)

        best_card = -1
        best_val = (-1.0, -1.0)
        target_bid = bid if cidx == 0 else wid

        for a in _MASK_CARDS[pmask]:
            next_pmask = pmask ^ (1 << a)
            p_reach = 0.0
            e_coins = 0.0
            for o in (1, 0, -1):
                prob, n_id = self._trans_id(target_bid, cidx, a, o)
                if prob == 0.0:
                    continue
                nb = n_id if cidx == 0 else bid
                nw = wid if cidx == 0 else n_id
                np_score = p_score + (1 if o == 1 else 0)
                nc_score = c_score + (1 if o == -1 else 0)
                sub_p, sub_e = self._solve_target_id(
                    0, next_pmask, nb, nw, np_score, nc_score, target_k
                )
                p_reach += prob * sub_p
                e_coins += prob * sub_e

            if _is_better_target((p_reach, e_coins), best_val):
                best_card = a
                best_val = (p_reach, e_coins)

        return best_card, best_val

    def best_action_target_player(
        self,
        player_mask: int,
        b_bel: Belief,
        w_bel: Belief,
        p_score: int,
        c_score: int,
        target_k: int,
    ) -> Tuple[int, Tuple[float, float]]:
        """Decision node for target_coins when starter == 'player'."""
        bid = self._intern(b_bel)
        wid = self._intern(w_bel)
        return self._best_action_target_player_id(
            player_mask, bid, wid, p_score, c_score, target_k
        )

    def _best_action_target_player_id(
        self,
        pmask: int,
        bid: int,
        wid: int,
        p_score: int,
        c_score: int,
        target_k: int,
    ) -> Tuple[int, Tuple[float, float]]:
        r = _POPCOUNT[pmask]
        max_reachable = (p_score + r) + max(0, (p_score + r) - c_score)
        if p_score >= target_k or max_reachable < target_k:
            a_opt, q_opt, _ = self._best_action_player_id(
                pmask, bid, wid, p_score - c_score
            )
            p_val = 1.0 if p_score >= target_k else 0.0
            return a_opt, (p_val, float(p_score) + q_opt)

        n_b = self._id_rem_count[bid]
        n_w = self._id_rem_count[wid]
        total_npc = n_b + n_w
        p_b = n_b / total_npc if n_b > 0 else 0.0
        p_w = n_w / total_npc if n_w > 0 else 0.0

        best_card = -1
        best_val = (-1.0, -1.0)

        for a in _MASK_CARDS[pmask]:
            next_pmask = pmask ^ (1 << a)
            p_reach = 0.0
            e_coins = 0.0

            if n_b > 0:
                pb_reach = 0.0
                eb_coins = 0.0
                for o in (1, 0, -1):
                    prob, nbid = self._trans_id(bid, 0, a, o)
                    if prob == 0.0:
                        continue
                    np_score = p_score + (1 if o == 1 else 0)
                    nc_score = c_score + (1 if o == -1 else 0)
                    sub_p, sub_e = self._solve_target_id(
                        1, next_pmask, nbid, wid, np_score, nc_score, target_k
                    )
                    pb_reach += prob * sub_p
                    eb_coins += prob * sub_e
                p_reach += p_b * pb_reach
                e_coins += p_b * eb_coins

            if n_w > 0:
                pw_reach = 0.0
                ew_coins = 0.0
                for o in (1, 0, -1):
                    prob, nwid = self._trans_id(wid, 1, a, o)
                    if prob == 0.0:
                        continue
                    np_score = p_score + (1 if o == 1 else 0)
                    nc_score = c_score + (1 if o == -1 else 0)
                    sub_p, sub_e = self._solve_target_id(
                        1, next_pmask, bid, nwid, np_score, nc_score, target_k
                    )
                    pw_reach += prob * sub_p
                    ew_coins += prob * sub_e
                p_reach += p_w * pw_reach
                e_coins += p_w * ew_coins

            if _is_better_target((p_reach, e_coins), best_val):
                best_card = a
                best_val = (p_reach, e_coins)

        return best_card, best_val


def _is_better_target(cand: Tuple[float, float], best: Tuple[float, float]) -> bool:
    if best[0] < 0.0:
        return True
    if cand[0] > best[0] + 1e-12:
        return True
    if abs(cand[0] - best[0]) <= 1e-12 and cand[1] > best[1] + 1e-12:
        return True
    return False


# ------------------------------------------------------------------
# Opening table export & profiling helpers
# ------------------------------------------------------------------

def _belief_key(bel: Belief) -> str:
    return ",".join(f"{m}:{w}" for m, w in bel)


def export_opening_table(
    max_depth_from_start: int = 2,
    solver: Optional[KahinSolver] = None,
    target_ks: Tuple[int, ...] = (4, 5, 6, 7, 8, 9, 10),
) -> Dict[str, Any]:
    """Export deterministic opening table for r=9 and ALL reachable r=8 NPC states (including off-policy)."""
    if solver is None:
        solver = KahinSolver()

    b0 = initial_black_belief()
    w0 = initial_white_belief()

    # Collect all r=9 and off-policy r=8 states for starter == 'npc'
    # State tuple: (pmask, b_bel, w_bel, p_score, c_score)
    r8_states: List[Tuple[int, Belief, Belief, int, int]] = []
    seen_r8: set[Tuple[int, Belief, Belief, int, int]] = set()
    for obs1 in (BLACK, WHITE):
        for a1 in range(9):
            npm = FULL_MASK ^ (1 << a1)
            for o1 in (1, 0, -1):
                if obs1 == BLACK:
                    prob, nb = update_color_belief(b0, BLACK, a1, o1)
                    nw = w0
                else:
                    prob, nw = update_color_belief(w0, WHITE, a1, o1)
                    nb = b0
                if prob <= 0.0:
                    continue
                ps1 = 1 if o1 == 1 else 0
                cs1 = 1 if o1 == -1 else 0
                st = (npm, nb, nw, ps1, cs1)
                if st not in seen_r8:
                    seen_r8.add(st)
                    r8_states.append(st)

    npc_max_coins: Dict[str, Dict[str, Any]] = {}
    all_states_for_max = [(FULL_MASK, b0, w0, 0, 0)] + r8_states
    for pmask, bb, wb, ps, cs in all_states_for_max:
        r = _POPCOUNT[pmask]
        dc = _clamp_d(ps - cs, r)
        for obs in (BLACK, WHITE):
            k = f"{pmask}|{_belief_key(bb)}|{_belief_key(wb)}|{dc}|{obs}"
            if k in npc_max_coins:
                continue
            a_opt, q_opt, q_map = solver.best_action_npc(pmask, bb, wb, dc, obs)
            npc_max_coins[k] = {
                "card": a_opt,
                "v": round(q_opt, 12),
                "q": {str(c): round(v, 12) for c, v in sorted(q_map.items())},
            }

    npc_target_coins: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for tk in target_ks:
        tk_map: Dict[str, Dict[str, Any]] = {}
        for pmask, bb, wb, ps, cs in all_states_for_max:
            for obs in (BLACK, WHITE):
                k = f"{pmask}|{_belief_key(bb)}|{_belief_key(wb)}|{ps}|{cs}|{obs}"
                if k in tk_map:
                    continue
                a_opt, (p_opt, e_opt), q_map = solver.all_actions_target_npc(
                    pmask, bb, wb, ps, cs, obs, tk
                )
                tk_map[k] = {
                    "card": a_opt,
                    "p": round(p_opt, 12),
                    "e": round(e_opt, 12),
                    "q": {
                        str(c): [round(pv, 12), round(ev, 12)]
                        for c, (pv, ev) in sorted(q_map.items())
                    },
                }
        npc_target_coins[str(tk)] = dict(sorted(tk_map.items()))

    payload: Dict[str, Any] = {
        "max_depth_from_start": max_depth_from_start,
        "num_entries": len(npc_max_coins),
        "npc_max_coins": dict(sorted(npc_max_coins.items())),
        "npc_target_coins": npc_target_coins,
    }
    raw_bytes = len(json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8"))
    payload["size_kb"] = round(raw_bytes / 1024.0, 3)
    return payload


def profile_depths() -> Dict[str, Any]:
    """Measure full r=9 solve stats and per-depth r=1..9 cold-cache single-decision times (ms)."""
    b0 = initial_black_belief()
    w0 = initial_white_belief()

    full_solve: Dict[str, Any] = {}
    for starter in (STARTER_NPC, STARTER_PLAYER):
        s = KahinSolver()
        t0 = time.perf_counter()
        v = s.solve_value(starter, FULL_MASK, b0, w0, 0)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        full_solve[starter] = {
            "root_value": v,
            "unique_memo_states": len(s._memo_max),
            "belief_cache_size": len(s._trans_cache),
            "elapsed_ms": round(elapsed_ms, 2),
        }

    depth_timings_ms: Dict[str, Dict[int, float]] = {STARTER_NPC: {}, STARTER_PLAYER: {}}
    npc_seq = [4, 1, 6, 3, 8, 5, 2, 7, 0]
    player_seq = [5, 2, 7, 4, 0, 6, 1, 8, 3]

    for starter in (STARTER_NPC, STARTER_PLAYER):
        pmask = FULL_MASK
        bb = b0
        wb = w0
        d = 0
        for step in range(9):
            r = 9 - step
            s = KahinSolver()
            t0 = time.perf_counter()
            if starter == STARTER_NPC:
                obs = BLACK if (npc_seq[step] % 2 == 0) else WHITE
                s.best_action_npc(pmask, bb, wb, d, obs)
            else:
                s.best_action_player(pmask, bb, wb, d)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            depth_timings_ms[starter][r] = round(dt_ms, 3)

            p_card = player_seq[step]
            n_card = npc_seq[step]
            out = 1 if p_card > n_card else (-1 if p_card < n_card else 0)
            pmask ^= 1 << p_card
            if n_card % 2 == 0:
                _, bb = update_color_belief(bb, BLACK, p_card, out)
            else:
                _, wb = update_color_belief(wb, WHITE, p_card, out)
            d += out

    return {
        "full_solve": full_solve,
        "depth_cold_ms": depth_timings_ms,
    }
