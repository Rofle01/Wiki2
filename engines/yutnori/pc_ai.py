"""Deterministic PC AI policy for Metin2 Yutnori."""

from __future__ import annotations

from typing import Tuple

from .rules import (
    FINISH,
    HOME,
    NEXT_POS,
    ROLL_BACKDO,
    apply_move,
    get_legal_actions,
)

# Minimum 1-step distance to FINISH (29) for progress comparison.
# Lower distance = closer to finish = higher progress (-dist).
_DIST_TO_FINISH = {
    29: 0,
    19: 1, 18: 2, 17: 3, 16: 4, 15: 5,
    28: 1, 27: 2, 22: 3,
    26: 4, 25: 5,
    24: 6, 23: 7,
    21: 8, 20: 9,
    14: 6, 13: 7, 12: 8, 11: 9,
    10: 6,
    9: 11, 8: 12, 7: 13, 6: 14,
    5: 9,
    4: 16, 3: 17, 2: 18, 1: 19,
    0: 20,
}

_SHORTCUT_RANK = {22: 3, 10: 2, 5: 1}


def _action_src_dst(pc_pair: Tuple[int, int], action_idx: int, roll: int) -> Tuple[int, int]:
    """Return (source_square, destination_square) for a legal PC action."""
    a, b = pc_pair
    if 1 <= a <= 28 and a == b:
        return a, NEXT_POS[a][roll]
    if b == FINISH:
        return a, NEXT_POS[a][roll]
    if a == HOME and b == HOME:
        return HOME, NEXT_POS[HOME][roll]
    if a == HOME and roll == ROLL_BACKDO:
        return b, NEXT_POS[b][roll]
    if action_idx == 0:
        return a, NEXT_POS[a][roll]
    return b, NEXT_POS[b][roll]


def choose_pc_action(
    pc_pair: Tuple[int, int],
    player_pair: Tuple[int, int],
    roll: int,
) -> int:
    """Choose PC's deterministic action according to Metin2 priority rules:

    1. Job-gi (capture player piece(s): 2-stack > 1-piece)
    2. Reach finish 29 (2-stack > 1-piece)
    3. Form Up-gi with own piece (prefer further square)
    4. Land on shortcut square (22 > 10 > 5)
    5. Advance piece closest to finish (prefer on-board over home 0)
    """
    actions = get_legal_actions(pc_pair, roll)
    if len(actions) == 1:
        return actions[0]

    best_act = actions[0]
    best_key = None

    for act in actions:
        src, dst = _action_src_dst(pc_pair, act, roll)
        _, _, cap, fin = apply_move(pc_pair, player_pair, act, roll)

        # Check if this move forms an Up-gi stack on 1..28
        other = pc_pair[1] if src == pc_pair[0] else pc_pair[0]
        is_upgi = (1 <= dst <= 28) and (other == dst) and not (1 <= pc_pair[0] <= 28 and pc_pair[0] == pc_pair[1])
        upgi_prog = -_DIST_TO_FINISH[dst] if is_upgi else -999

        shortcut = _SHORTCUT_RANK.get(dst, 0)
        move_prog = -_DIST_TO_FINISH[dst] if src > HOME else (-100 - _DIST_TO_FINISH[dst])

        key = (cap, fin, upgi_prog, shortcut, move_prog)
        if best_key is None or key > best_key:
            best_key = key
            best_act = act

    return best_act
