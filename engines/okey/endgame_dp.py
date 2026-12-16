"""
Metin2 Okey — %100 Kesin Oyun Sonu Cozucusu (Exact Expectimax / DP, u <= 6).

Destede u <= 6 kart kaldiginda:
  - S3 renk kanoniklestirmesi (canonicalize_pair) + memoization
  - Hem karar durumlari (hand, unseen) hem afterstate (kept, unseen) icin kesin ortalama
  - 4 hedefin tamami icin tam kesin deger:
      * e_rem    : Kalan beklenen puan (mevcut skordan bagimsiz)
      * p_gold   : P(final_score >= 400)
      * p_silver : P(final_score >= 300)
      * p_500    : P(final_score >= 500)

NOT: Bu modul sadece u <= 6 (varsayilan) kesin oyun sonu analizi ve Web/Engine
dogrulamasi icindir; GPU self-play egitim dongusune dahil edilmez.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from engines.okey.rules import (
    ANNOUNCE_THRESHOLD,
    GOLD_THRESHOLD,
    HAND_LIMIT,
    SILVER_THRESHOLD,
    Action,
    canonicalize_pair,
    find_combos_in_hand,
    legal_actions,
    mask_to_cards,
    popcount,
)

MAX_EXACT_UNSEEN = 6

OBJECTIVE_THRESHOLDS: Dict[str, int] = {
    "p_silver": SILVER_THRESHOLD,
    "p_gold": GOLD_THRESHOLD,
    "p_500": ANNOUNCE_THRESHOLD,
}


@dataclass(frozen=True)
class ActionEval:
    action: Action
    primary_value: float
    e_rem: float
    p_gold: float
    p_silver: float
    p_500: float
    p_custom: float = 0.0


def _hierarchy_criteria(objective: str) -> List[Tuple[str, float]]:
    """
    Hiyerarsik sandik fallback kurallari (tolerans = 1e-3):
      - p_gold   : P(>=400) -> P(>=300) -> E_rem
      - p_silver : P(>=300) -> P(>=400) -> E_rem
      - p_500    : P(>=500) -> P(>=400) -> P(>=300) -> E_rem
      - custom   : P(>=T)   -> E_rem
      - e_rem    : E_rem    -> P(>=400) -> P(>=300)
    """
    if objective == "p_gold":
        return [("p_gold", 1e-3), ("p_silver", 1e-3), ("e_rem", 0.0)]
    if objective == "p_silver":
        return [("p_silver", 1e-3), ("p_gold", 1e-3), ("e_rem", 0.0)]
    if objective == "p_500":
        return [("p_500", 1e-3), ("p_gold", 1e-3), ("p_silver", 1e-3), ("e_rem", 0.0)]
    if objective == "custom":
        return [("p_custom", 1e-3), ("e_rem", 0.0)]
    return [("e_rem", 0.05), ("p_gold", 1e-3), ("p_silver", 1e-3)]


def select_best_index_hierarchical(
    candidates: List[Dict[str, float]],
    objective: str,
) -> int:
    """
    Aday aksiyon dict listesi ({'p_gold', 'p_silver', 'p_500', 'p_custom', 'e_rem'})
    icinden 1e-3 toleransli hiyerarsik fallback ile en iyi indeksi doner.
    """
    if not candidates:
        raise ValueError("Bos aday listesi.")
    alive = list(range(len(candidates)))
    for field, tol in _hierarchy_criteria(objective):
        best_v = max(candidates[i][field] for i in alive)
        if tol > 0.0:
            alive = [i for i in alive if candidates[i][field] >= best_v - tol]
        else:
            alive = [i for i in alive if candidates[i][field] >= best_v - 1e-9]
        if len(alive) == 1:
            return alive[0]
    return alive[0]


def rank_indices_hierarchical(
    candidates: List[Dict[str, float]],
    objective: str,
) -> List[int]:
    """Tum adaylari hiyerarsik fallback onceligine gore siralar (en iyi -> en kotu)."""
    remaining = list(range(len(candidates)))
    ordered: List[int] = []
    while remaining:
        sub = [candidates[i] for i in remaining]
        best_local = select_best_index_hierarchical(sub, objective)
        ordered.append(remaining.pop(best_local))
    return ordered


def _iter_draw_masks(unseen_cards: List[int], k: int) -> List[int]:
    """unseen_cards icinden tam k kartlik tum bitmask kombinasyonlarini uretir (k in 1..3)."""
    u = len(unseen_cards)
    if k <= 0:
        return [0]
    if k >= u:
        m = 0
        for c in unseen_cards:
            m |= 1 << c
        return [m]
    if k == 1:
        return [1 << c for c in unseen_cards]
    if k == 2:
        out: List[int] = []
        for i in range(u - 1):
            bi = 1 << unseen_cards[i]
            for j in range(i + 1, u):
                out.append(bi | (1 << unseen_cards[j]))
        return out
    if k == 3:
        out = []
        for i in range(u - 2):
            bi = 1 << unseen_cards[i]
            for j in range(i + 1, u - 1):
                bij = bi | (1 << unseen_cards[j])
                for m_idx in range(j + 1, u):
                    out.append(bij | (1 << unseen_cards[m_idx]))
        return out
    raise ValueError(f"Desteklenmeyen cekim sayisi k={k}")


class ExactEndgameSolver:
    """
    u <= max_unseen (varsayilan 6) icin S3-simetrik, memoization tabanli
    %100 kesin Expectimax/DP cozucu.
    """

    def __init__(self, max_unseen: int = MAX_EXACT_UNSEEN):
        self.max_unseen = max_unseen
        # e_rem cache: canon_key -> float
        self._e_state_cache: Dict[int, float] = {}
        self._e_after_cache: Dict[int, float] = {}
        # threshold cache: (canon_key, rem_needed) -> float
        self._t_state_cache: Dict[Tuple[int, int], float] = {}
        self._t_after_cache: Dict[Tuple[int, int], float] = {}

    def clear_cache(self) -> None:
        self._e_state_cache.clear()
        self._e_after_cache.clear()
        self._t_state_cache.clear()
        self._t_after_cache.clear()

    def _check_unseen_limit(self, unseen_mask: int) -> None:
        u = popcount(unseen_mask)
        if u > self.max_unseen:
            raise ValueError(
                f"ExactEndgameSolver u <= {self.max_unseen} icin tasarlandi (gelen u={u})."
            )

    # ------------------------------------------------------------------
    # 1) E_rem: Kalan Beklenen Puan (mevcut skordan bagimsiz)
    # ------------------------------------------------------------------
    def eval_e_rem(self, hand_mask: int, unseen_mask: int) -> float:
        self._check_unseen_limit(unseen_mask)
        return self._solve_e_state(hand_mask, unseen_mask)

    def _solve_e_state(self, hand_mask: int, unseen_mask: int) -> float:
        n_alive = popcount(hand_mask) + popcount(unseen_mask)
        if n_alive < 3:
            return 0.0

        key = canonicalize_pair(hand_mask, unseen_mask)
        cached = self._e_state_cache.get(key)
        if cached is not None:
            return cached

        best = 0.0
        # 1) Gecerli 3'lu kombinasyonlar
        for cmask, pts in find_combos_in_hand(hand_mask):
            kept = hand_mask ^ cmask
            val = pts + self._solve_e_after(kept, unseen_mask)
            if val > best:
                best = val

        # 2) Deste bos degilse 1 kart atma (discard)
        if unseen_mask != 0:
            m = hand_mask
            while m:
                lsb = m & -m
                kept = hand_mask ^ lsb
                val = self._solve_e_after(kept, unseen_mask)
                if val > best:
                    best = val
                m ^= lsb

        self._e_state_cache[key] = best
        return best

    def _solve_e_after(self, kept_mask: int, unseen_mask: int) -> float:
        if unseen_mask == 0:
            if popcount(kept_mask) < 3:
                return 0.0
            return self._solve_e_state(kept_mask, 0)

        key = canonicalize_pair(kept_mask, unseen_mask)
        cached = self._e_after_cache.get(key)
        if cached is not None:
            return cached

        need = HAND_LIMIT - popcount(kept_mask)
        u_cards = mask_to_cards(unseen_mask)
        u = len(u_cards)
        draw_k = need if need < u else u

        if draw_k <= 0:
            res = self._solve_e_state(kept_mask, unseen_mask)
        elif draw_k == u:
            res = self._solve_e_state(kept_mask | unseen_mask, 0)
        else:
            draws = _iter_draw_masks(u_cards, draw_k)
            total = 0.0
            for dm in draws:
                total += self._solve_e_state(kept_mask | dm, unseen_mask ^ dm)
            res = total / len(draws)

        self._e_after_cache[key] = res
        return res

    # ------------------------------------------------------------------
    # 2) Esik Olasiligi: P(remaining_score >= rem_needed)
    # ------------------------------------------------------------------
    def eval_threshold(
        self, hand_mask: int, unseen_mask: int, rem_needed: int
    ) -> float:
        self._check_unseen_limit(unseen_mask)
        if rem_needed <= 0:
            return 1.0
        return self._solve_t_state(hand_mask, unseen_mask, rem_needed)

    def _solve_t_state(
        self, hand_mask: int, unseen_mask: int, rem_needed: int
    ) -> float:
        if rem_needed <= 0:
            return 1.0
        n_alive = popcount(hand_mask) + popcount(unseen_mask)
        max_combos = n_alive // 3
        if max_combos == 0 or rem_needed > max_combos * 100:
            return 0.0

        key = (canonicalize_pair(hand_mask, unseen_mask), rem_needed)
        cached = self._t_state_cache.get(key)
        if cached is not None:
            return cached

        best = 0.0
        # 1) Kombinasyonlar
        for cmask, pts in find_combos_in_hand(hand_mask):
            next_rem = rem_needed - pts
            if next_rem <= 0:
                best = 1.0
                break
            kept = hand_mask ^ cmask
            val = self._solve_t_after(kept, unseen_mask, next_rem)
            if val > best:
                best = val
                if best >= 1.0 - 1e-12:
                    best = 1.0
                    break

        # 2) Kart atma (sadece best < 1.0 ve deste bos degilse)
        if best < 1.0 and unseen_mask != 0:
            # Atma sonrasi 1 kart eksilir; kalan kartlarla esige ulasmak imkansizsa atla
            if rem_needed <= ((n_alive - 1) // 3) * 100:
                m = hand_mask
                while m:
                    lsb = m & -m
                    kept = hand_mask ^ lsb
                    val = self._solve_t_after(kept, unseen_mask, rem_needed)
                    if val > best:
                        best = val
                        if best >= 1.0 - 1e-12:
                            best = 1.0
                            break
                    m ^= lsb

        self._t_state_cache[key] = best
        return best

    def _solve_t_after(
        self, kept_mask: int, unseen_mask: int, rem_needed: int
    ) -> float:
        if rem_needed <= 0:
            return 1.0
        n_alive = popcount(kept_mask) + popcount(unseen_mask)
        if rem_needed > (n_alive // 3) * 100:
            return 0.0

        if unseen_mask == 0:
            return self._solve_t_state(kept_mask, 0, rem_needed)

        key = (canonicalize_pair(kept_mask, unseen_mask), rem_needed)
        cached = self._t_after_cache.get(key)
        if cached is not None:
            return cached

        need = HAND_LIMIT - popcount(kept_mask)
        u_cards = mask_to_cards(unseen_mask)
        u = len(u_cards)
        draw_k = need if need < u else u

        if draw_k <= 0:
            res = self._solve_t_state(kept_mask, unseen_mask, rem_needed)
        elif draw_k == u:
            res = self._solve_t_state(kept_mask | unseen_mask, 0, rem_needed)
        else:
            draws = _iter_draw_masks(u_cards, draw_k)
            total = 0.0
            for dm in draws:
                total += self._solve_t_state(
                    kept_mask | dm, unseen_mask ^ dm, rem_needed
                )
            res = total / len(draws)

        self._t_after_cache[key] = res
        return res

    # ------------------------------------------------------------------
    # 3) Tum 4 Hedef & Hamle Siralama
    # ------------------------------------------------------------------
    def evaluate_state_all(
        self, hand_mask: int, unseen_mask: int, current_score: int
    ) -> Dict[str, float]:
        """Durumun 4 hedef icin kesin degerlerini doner."""
        self._check_unseen_limit(unseen_mask)
        return {
            "e_rem": self._solve_e_state(hand_mask, unseen_mask),
            "p_gold": self.eval_threshold(
                hand_mask, unseen_mask, GOLD_THRESHOLD - current_score
            ),
            "p_silver": self.eval_threshold(
                hand_mask, unseen_mask, SILVER_THRESHOLD - current_score
            ),
            "p_500": self.eval_threshold(
                hand_mask, unseen_mask, ANNOUNCE_THRESHOLD - current_score
            ),
        }

    def rank_actions(
        self,
        hand_mask: int,
        unseen_mask: int,
        current_score: int,
        objective: str = "p_gold",
        custom_target: int = 350,
    ) -> List[ActionEval]:
        """
        Tum yasal hamleleri secilen hedefe gore kesin olarak siralar (1e-3 hiyerarsik fallback).
        """
        self._check_unseen_limit(unseen_mask)
        if objective not in ("e_rem", "p_gold", "p_silver", "p_500", "custom"):
            raise ValueError(f"Gecersiz objective: {objective}")

        actions = legal_actions(hand_mask, unseen_mask)
        evals: List[ActionEval] = []

        for act in actions:
            kept = hand_mask ^ act.mask
            pts = act.points
            new_score = current_score + pts

            e_rem = pts + self._solve_e_after(kept, unseen_mask)
            p_gold = self._solve_t_after(
                kept, unseen_mask, max(0, GOLD_THRESHOLD - new_score)
            )
            p_silver = self._solve_t_after(
                kept, unseen_mask, max(0, SILVER_THRESHOLD - new_score)
            )
            p_500 = self._solve_t_after(
                kept, unseen_mask, max(0, ANNOUNCE_THRESHOLD - new_score)
            )
            p_custom = (
                self._solve_t_after(kept, unseen_mask, max(0, custom_target - new_score))
                if objective == "custom"
                else p_gold
            )

            if objective == "e_rem":
                primary = e_rem
            elif objective == "p_gold":
                primary = p_gold
            elif objective == "p_silver":
                primary = p_silver
            elif objective == "p_500":
                primary = p_500
            else:
                primary = p_custom

            evals.append(
                ActionEval(
                    action=act,
                    primary_value=primary,
                    e_rem=e_rem,
                    p_gold=p_gold,
                    p_silver=p_silver,
                    p_500=p_500,
                    p_custom=p_custom,
                )
            )

        cand_dicts = [
            {
                "p_gold": ev.p_gold,
                "p_silver": ev.p_silver,
                "p_500": ev.p_500,
                "p_custom": ev.p_custom,
                "e_rem": ev.e_rem,
            }
            for ev in evals
        ]
        order = rank_indices_hierarchical(cand_dicts, objective)
        return [evals[i] for i in order]

    def best_action(
        self,
        hand_mask: int,
        unseen_mask: int,
        current_score: int,
        objective: str = "p_gold",
        custom_target: int = 350,
    ) -> Optional[ActionEval]:
        ranked = self.rank_actions(
            hand_mask, unseen_mask, current_score, objective, custom_target=custom_target
        )
        return ranked[0] if ranked else None
