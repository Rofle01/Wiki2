"""Exact factorized Bayesian belief tracking over NPC remaining card subsets."""

from __future__ import annotations

import math
from typing import Dict, List, Tuple

from .rules import BLACK_CARDS, WHITE_CARDS

BLACK = "black"
WHITE = "white"

Belief = Tuple[Tuple[int, int], ...]

_COLOR_CARDS: Dict[str, Tuple[int, ...]] = {
    BLACK: BLACK_CARDS,
    WHITE: WHITE_CARDS,
}


def initial_black_belief() -> Belief:
    """Initial canonical belief for black cards {0,2,4,6,8}: full 5-bit mask."""
    return ((0b11111, 1),)


def initial_white_belief() -> Belief:
    """Initial canonical belief for white cards {1,3,5,7}: full 4-bit mask."""
    return ((0b1111, 1),)


def remaining_count(belief: Belief) -> int:
    """Return number of remaining cards of this color in NPC's hand."""
    if not belief:
        return 0
    return belief[0][0].bit_count()


def _sign(diff: int) -> int:
    if diff > 0:
        return 1
    if diff < 0:
        return -1
    return 0


def update_color_belief(
    belief: Belief,
    color: str,
    player_card: int,
    outcome: int,
) -> Tuple[float, Belief]:
    """Exact Bayesian update for a single color given player_card and round outcome.

    Returns (transition_probability, next_canonical_belief).
    If the outcome is impossible under `belief`, returns (0.0, ()).
    """
    if not belief:
        return (0.0, ())
    cards = _COLOR_CARDS[color]
    n_rem = belief[0][0].bit_count()
    if n_rem == 0:
        return (0.0, ())

    total_w = 0
    for _, w in belief:
        total_w += w

    # Pre-filter matching (bit_index, bit_mask) pairs for (player_card, outcome)
    matching_bits: List[int] = []
    for idx, card_val in enumerate(cards):
        if _sign(player_card - card_val) == outcome:
            matching_bits.append(1 << idx)

    if not matching_bits:
        return (0.0, ())

    next_map: Dict[int, int] = {}
    for mask, w in belief:
        for bit in matching_bits:
            if mask & bit:
                nxt = mask ^ bit
                next_map[nxt] = next_map.get(nxt, 0) + w

    if not next_map:
        return (0.0, ())

    mass = sum(next_map.values())
    prob = mass / (total_w * n_rem)
    g = math.gcd(*next_map.values())
    if g > 1:
        canonical = tuple(sorted((m, w // g) for m, w in next_map.items()))
    else:
        canonical = tuple(sorted(next_map.items()))
    return (prob, canonical)


def marginal_card_probs(belief: Belief, color: str) -> Dict[int, float]:
    """Return {card_val: P(card_val is still in NPC's hand)}."""
    cards = _COLOR_CARDS[color]
    probs: Dict[int, float] = {c: 0.0 for c in cards}
    if not belief:
        return probs
    total_w = sum(w for _, w in belief)
    if total_w <= 0:
        return probs
    for mask, w in belief:
        for idx, card_val in enumerate(cards):
            if (mask >> idx) & 1:
                probs[card_val] += w / total_w
    return probs


def current_draw_probs(belief: Belief, color: str) -> Dict[int, float]:
    """Return {card_val: P(NPC draws card_val on this turn | NPC drew this color)}."""
    cards = _COLOR_CARDS[color]
    n_rem = remaining_count(belief)
    if n_rem == 0:
        return {c: 0.0 for c in cards}
    marg = marginal_card_probs(belief, color)
    return {c: p / n_rem for c, p in marg.items()}


def valid_outcomes(belief: Belief, color: str, player_card: int) -> List[int]:
    """Return list of outcomes in (+1, 0, -1) with strictly positive probability."""
    out: List[int] = []
    for o in (1, 0, -1):
        p, _ = update_color_belief(belief, color, player_card, o)
        if p > 0.0:
            out.append(o)
    return out
