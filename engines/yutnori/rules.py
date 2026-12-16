"""Metin2 Yutnori board topology, movement rules, probabilities, and transition tables."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

NUM_ROLLS = 6
NUM_POSITIONS = 30
HOME = 0
FINISH = 29

ROLL_DO = 0
ROLL_GAE = 1
ROLL_GEOL = 2
ROLL_YUT = 3
ROLL_MO = 4
ROLL_BACKDO = 5

EXTRA_ROLLS = (ROLL_YUT, ROLL_MO)
ROLL_NAMES = ("Do", "Gae", "Geol", "Yut", "Mo", "Back-do")

# Opening throw rank: Back-do < Do < Gae < Geol < Yut < Mo (lower starts; tie -> PC)
OPENING_RANK: Dict[int, int] = {
    ROLL_BACKDO: 0,
    ROLL_DO: 1,
    ROLL_GAE: 2,
    ROLL_GEOL: 3,
    ROLL_YUT: 4,
    ROLL_MO: 5,
}

_CONFIG_PATH = Path(__file__).with_name("prob_config.json")


def load_prob_config(path: Path | str | None = None) -> dict:
    """Load and validate probability configuration from JSON."""
    cfg_path = Path(path) if path is not None else _CONFIG_PATH
    with cfg_path.open("r", encoding="utf-8") as f:
        cfg = json.load(f)

    for key in ("base_normal", "base_extra", "pc_normal", "pc_extra"):
        vec = cfg[key]
        if len(vec) != NUM_ROLLS:
            raise ValueError(f"{key} must have length {NUM_ROLLS}, got {len(vec)}")
        if any(p < 0.0 for p in vec):
            raise ValueError(f"{key} contains negative probability")
        total = sum(vec)
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"{key} probabilities must sum to 1.0, got {total}")

    for bkey, vkey in (("boost_normal", "base_normal"), ("boost_extra", "base_extra")):
        boost = float(cfg[bkey])
        if boost < 0.0:
            raise ValueError(f"{bkey} must be non-negative")
        for idx, p in enumerate(cfg[vkey]):
            if p + boost > 1.0 + 1e-9:
                raise ValueError(f"{vkey}[{idx}] + {bkey} exceeds 1.0")

    return cfg


def get_player_probs(cfg: dict, menu: int, is_extra: bool) -> np.ndarray:
    """Return 6-element probability vector for player throw given menu choice (0..5)."""
    if not (0 <= menu < NUM_ROLLS):
        raise ValueError(f"menu must be in 0..5, got {menu}")
    base = np.array(cfg["base_extra"] if is_extra else cfg["base_normal"], dtype=np.float64)
    boost = float(cfg["boost_extra"] if is_extra else cfg["boost_normal"])
    p_m = base[menu]
    p_m_new = p_m + boost
    scale = (1.0 - p_m_new) / (1.0 - p_m)
    probs = base * scale
    probs[menu] = p_m_new
    probs /= probs.sum()
    return probs


def get_pc_probs(cfg: dict, is_extra: bool) -> np.ndarray:
    """Return 6-element probability vector for PC throw."""
    vec = cfg["pc_extra"] if is_extra else cfg["pc_normal"]
    return np.array(vec, dtype=np.float64)


def player_starts_opening(p_roll: int, c_roll: int) -> bool:
    """Return True if player wins the opening throw (strictly lower rank; ties go to PC)."""
    return OPENING_RANK[p_roll] < OPENING_RANK[c_roll]


def opening_start_prob(cfg: dict, menu: int) -> float:
    """Exact probability that player starts first when choosing opening menu."""
    p_probs = get_player_probs(cfg, menu, is_extra=False)
    c_probs = get_pc_probs(cfg, is_extra=False)
    prob = 0.0
    for pr in range(NUM_ROLLS):
        for cr in range(NUM_ROLLS):
            if player_starts_opening(pr, cr):
                prob += float(p_probs[pr] * c_probs[cr])
    return prob


def _build_next_pos() -> Tuple[Tuple[int, ...], ...]:
    """Build exact 30x6 NEXT_POS[pos][roll] movement lookup table."""
    table: List[List[int]] = [[0] * NUM_ROLLS for _ in range(NUM_POSITIONS)]

    # Path sequences when already on a diagonal (or starting from corners/center)
    path_from_5 = [20, 21, 22, 23, 24, 15, 16, 17, 18, 19, 29]
    path_from_10 = [25, 26, 22, 27, 28, 29]
    path_from_22 = [27, 28, 29]

    def advance_on_path(path: List[int], start_idx: int, steps: int) -> int:
        idx = start_idx + steps
        return path[idx] if idx < len(path) else FINISH

    for pos in range(NUM_POSITIONS):
        # Forward rolls: 0..4 correspond to steps 1..5
        for roll in range(5):
            steps = roll + 1
            if pos == FINISH:
                table[pos][roll] = FINISH
            elif pos == HOME:
                table[pos][roll] = steps
            elif pos == 5:
                table[pos][roll] = advance_on_path(path_from_5, -1, steps)
            elif pos == 10:
                table[pos][roll] = advance_on_path(path_from_10, -1, steps)
            elif pos == 22:
                table[pos][roll] = advance_on_path(path_from_22, -1, steps)
            elif pos in (20, 21, 23, 24):
                idx = path_from_5.index(pos)
                table[pos][roll] = advance_on_path(path_from_5, idx, steps)
            elif pos in (25, 26):
                idx = path_from_10.index(pos)
                table[pos][roll] = advance_on_path(path_from_10, idx, steps)
            elif pos in (27, 28):
                idx = path_from_22.index(pos)
                table[pos][roll] = advance_on_path(path_from_22, idx, steps)
            else:
                # Outer ring 1..4, 6..9, 11..19 (passing corners does not enter shortcuts)
                nxt = pos + steps
                table[pos][roll] = FINISH if nxt >= 20 else nxt

        # Back-do (roll == 5, -1)
        if pos == HOME:
            table[pos][ROLL_BACKDO] = HOME
        elif pos == FINISH:
            table[pos][ROLL_BACKDO] = FINISH
        elif pos == 1:
            table[pos][ROLL_BACKDO] = FINISH
        elif 2 <= pos <= 19:
            table[pos][ROLL_BACKDO] = pos - 1
        elif pos == 20:
            table[pos][ROLL_BACKDO] = 5
        elif pos == 21:
            table[pos][ROLL_BACKDO] = 20
        elif pos == 22:
            table[pos][ROLL_BACKDO] = 21
        elif pos == 23:
            table[pos][ROLL_BACKDO] = 22
        elif pos == 24:
            table[pos][ROLL_BACKDO] = 23
        elif pos == 25:
            table[pos][ROLL_BACKDO] = 10
        elif pos == 26:
            table[pos][ROLL_BACKDO] = 25
        elif pos == 27:
            table[pos][ROLL_BACKDO] = 22
        elif pos == 28:
            table[pos][ROLL_BACKDO] = 27

    return tuple(tuple(row) for row in table)


NEXT_POS: Tuple[Tuple[int, ...], ...] = _build_next_pos()


def get_legal_actions(mover_pair: Tuple[int, int], roll: int) -> List[int]:
    """Return legal action indices for mover_pair (a <= b) and roll.

    Action 0 moves piece `a` (or the Up-gi stack if a == b in 1..28, or no-op pass
    if no piece on board can move on Back-do).
    Action 1 moves piece `b` when it is a distinct legal move.
    """
    a, b = mover_pair
    if a == FINISH and b == FINISH:
        return []

    # Up-gi stack on board: single unit
    if 1 <= a <= 28 and a == b:
        return [0]

    # One piece finished (b == 29), only piece a can move
    if b == FINISH:
        return [0]

    # Both at home (0, 0): Back-do is pass (action 0), forward brings out 1 piece (action 0)
    if a == HOME and b == HOME:
        return [0]

    # One at home (a == 0), one on board (1 <= b <= 28)
    if a == HOME:
        if roll == ROLL_BACKDO:
            # Piece at 0 cannot move on Back-do; only piece b can move (slot 0)
            return [0]
        return [0, 1]

    # Both on board at distinct squares (1 <= a < b <= 28)
    return [0, 1]


def apply_move(
    mover_pair: Tuple[int, int],
    opp_pair: Tuple[int, int],
    action_idx: int,
    roll: int,
) -> Tuple[Tuple[int, int], Tuple[int, int], int, int]:
    """Apply a move for mover_pair against opp_pair.

    Returns (new_mover_pair, new_opp_pair, captured_count, finished_count).
    """
    a, b = mover_pair
    oa, ob = opp_pair

    # Up-gi stack (both pieces move together)
    if 1 <= a <= 28 and a == b:
        if action_idx != 0:
            raise ValueError("Invalid action_idx=1 for Up-gi stack")
        dst = NEXT_POS[a][roll]
        new_mover = (dst, dst)
        finished_count = 2 if dst == FINISH else 0
    elif a == HOME and b == HOME:
        if action_idx != 0:
            raise ValueError("Invalid action_idx=1 when both pieces are at home")
        if roll == ROLL_BACKDO:
            return mover_pair, opp_pair, 0, 0
        dst = NEXT_POS[HOME][roll]
        new_mover = (HOME, dst)
        finished_count = 0
    elif b == FINISH:
        if action_idx != 0:
            raise ValueError("Invalid action_idx=1 when one piece is already finished")
        if a == HOME and roll == ROLL_BACKDO:
            return mover_pair, opp_pair, 0, 0
        dst = NEXT_POS[a][roll]
        new_mover = (dst, FINISH) if dst <= FINISH else (FINISH, dst)
        if new_mover[0] > new_mover[1]:
            new_mover = (new_mover[1], new_mover[0])
        finished_count = 1 if dst == FINISH else 0
    elif a == HOME and roll == ROLL_BACKDO:
        # Only piece b can move; action_idx 0 maps to moving b
        if action_idx != 0:
            raise ValueError("Invalid action_idx=1 for Back-do with one piece at home")
        dst = NEXT_POS[b][roll]
        p0, p1 = (HOME, dst)
        new_mover = (p0, p1) if p0 <= p1 else (p1, p0)
        finished_count = 1 if dst == FINISH else 0
    else:
        # Two distinct movable pieces
        if action_idx == 0:
            dst = NEXT_POS[a][roll]
            p0, p1 = dst, b
        elif action_idx == 1:
            dst = NEXT_POS[b][roll]
            p0, p1 = a, dst
        else:
            raise ValueError(f"Invalid action_idx {action_idx}")
        new_mover = (p0, p1) if p0 <= p1 else (p1, p0)
        finished_count = 1 if dst == FINISH else 0

    # Job-gi check: only on board squares 1..28
    captured_count = 0
    if 1 <= dst <= 28:
        new_oa, new_ob = oa, ob
        if oa == dst:
            new_oa = HOME
            captured_count += 1
        if ob == dst:
            new_ob = HOME
            captured_count += 1
        new_opp = (new_oa, new_ob) if new_oa <= new_ob else (new_ob, new_oa)
    else:
        new_opp = opp_pair

    return new_mover, new_opp, captured_count, finished_count


def enumerate_piece_pairs() -> List[Tuple[int, int]]:
    """Return all 464 unordered piece pairs (a <= b) excluding (29, 29)."""
    pairs: List[Tuple[int, int]] = []
    for a in range(NUM_POSITIONS):
        for b in range(a, NUM_POSITIONS):
            if a == FINISH and b == FINISH:
                continue
            pairs.append((a, b))
    return pairs


def enumerate_board_states() -> Tuple[List[Tuple[int, int, int, int]], Dict[Tuple[int, int, int, int], int]]:
    """Enumerate all valid non-terminal board states (pa, pb, ca, cb).

    Excludes states where any player piece and PC piece occupy the same board square 1..28.
    """
    pairs = enumerate_piece_pairs()
    states: List[Tuple[int, int, int, int]] = []
    state_to_idx: Dict[Tuple[int, int, int, int], int] = {}

    for pa, pb in pairs:
        p_on = set()
        if 1 <= pa <= 28:
            p_on.add(pa)
        if 1 <= pb <= 28:
            p_on.add(pb)
        for ca, cb in pairs:
            if (1 <= ca <= 28 and ca in p_on) or (1 <= cb <= 28 and cb in p_on):
                continue
            st = (pa, pb, ca, cb)
            state_to_idx[st] = len(states)
            states.append(st)

    return states, state_to_idx


def build_transition_tables() -> dict:
    """Precompute static board transition tables for player and PC AI."""
    from .pc_ai import choose_pc_action

    states, state_to_idx = enumerate_board_states()
    num_b = len(states)

    p_next_b = np.full((num_b, NUM_ROLLS, 2), -3, dtype=np.int32)
    p_delta_s = np.zeros((num_b, NUM_ROLLS, 2), dtype=np.int8)
    c_next_b = np.full((num_b, NUM_ROLLS), -2, dtype=np.int32)
    c_delta_s = np.zeros((num_b, NUM_ROLLS), dtype=np.int8)

    for b_idx, (pa, pb, ca, cb) in enumerate(states):
        p_pair = (pa, pb)
        c_pair = (ca, cb)

        for r in range(NUM_ROLLS):
            # Player actions
            actions = get_legal_actions(p_pair, r)
            for act in actions:
                np_pair, nc_pair, cap, fin = apply_move(p_pair, c_pair, act, r)
                p_delta_s[b_idx, r, act] = cap + fin
                if np_pair == (FINISH, FINISH):
                    p_next_b[b_idx, r, act] = -1
                else:
                    p_next_b[b_idx, r, act] = state_to_idx[(np_pair[0], np_pair[1], nc_pair[0], nc_pair[1])]

            # PC deterministic AI action
            pc_act = choose_pc_action(c_pair, p_pair, r)
            nc_pair, np_pair, cap, fin = apply_move(c_pair, p_pair, pc_act, r)
            c_delta_s[b_idx, r] = -(cap + fin)
            if nc_pair == (FINISH, FINISH):
                c_next_b[b_idx, r] = -2
            else:
                c_next_b[b_idx, r] = state_to_idx[(np_pair[0], np_pair[1], nc_pair[0], nc_pair[1])]

    return {
        "idx_to_state": states,
        "state_to_idx": state_to_idx,
        "p_next_b": p_next_b,
        "p_delta_s": p_delta_s,
        "c_next_b": c_next_b,
        "c_delta_s": c_delta_s,
    }
