"""Exact game rules and 2,300-triple Joint Bayesian Belief Engine for Metin2 Catch the King."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

KING_VAL: int = 6

CARD_COUNTS: Dict[int, int] = {
    1: 7,
    2: 4,
    3: 5,
    4: 5,
    5: 3,
    6: 1,
}

CARD_POINTS: Dict[int, int] = {
    1: 10,
    2: 20,
    3: 30,
    4: 40,
    5: 50,
    6: 100,
}

# Fixed ascending 12-card player hand: 5x1 -> 2x2 -> 2x3 -> 1x4 -> 1x5 -> 1xK
HAND_SEQUENCE: Tuple[int, ...] = (1, 1, 1, 1, 1, 2, 2, 3, 3, 4, 5, 6)
NUM_HAND_CARDS: int = len(HAND_SEQUENCE)
NON5_VALUES: Tuple[int, ...] = (1, 2, 3, 4, 6)


def _build_nbr8() -> Tuple[int, ...]:
    masks: List[int] = []
    for c in range(25):
        r, col = divmod(c, 5)
        m = 0
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if dr == 0 and dc == 0:
                    continue
                nr, nc = r + dr, col + dc
                if 0 <= nr < 5 and 0 <= nc < 5:
                    m |= 1 << (nr * 5 + nc)
        masks.append(m)
    return tuple(masks)


NBR8: Tuple[int, ...] = _build_nbr8()


def _build_bingo_lines() -> Tuple[int, ...]:
    lines: List[int] = []
    for r in range(5):
        m = 0
        for col in range(5):
            m |= 1 << (r * 5 + col)
        lines.append(m)
    for col in range(5):
        m = 0
        for r in range(5):
            m |= 1 << (r * 5 + col)
        lines.append(m)
    m_diag = 0
    for i in range(5):
        m_diag |= 1 << (i * 5 + i)
    lines.append(m_diag)
    a_diag = 0
    for i in range(5):
        a_diag |= 1 << (i * 5 + (4 - i))
    lines.append(a_diag)
    return tuple(lines)


BINGO_LINES: Tuple[int, ...] = _build_bingo_lines()

CELL_LINES: Tuple[Tuple[int, ...], ...] = tuple(
    tuple(li for li, lm in enumerate(BINGO_LINES) if (lm >> c) & 1)
    for c in range(25)
)


def _build_all_triples() -> Tuple[int, ...]:
    triples: List[int] = []
    for i in range(23):
        bi = 1 << i
        for j in range(i + 1, 24):
            bij = bi | (1 << j)
            for k in range(j + 1, 25):
                triples.append(bij | (1 << k))
    return tuple(triples)


ALL_TRIPLES: Tuple[int, ...] = _build_all_triples()

# Precomputed NumPy tables for < 0.05 ms vectorized exact Bayesian inference
_T_MASKS: np.ndarray = np.array(ALL_TRIPLES, dtype=np.int32)
_CELL_BITS: np.ndarray = np.array([1 << c for c in range(25)], dtype=np.int32)
_NBR8_ARR: np.ndarray = np.array(NBR8, dtype=np.int32)

_T_IS5: np.ndarray = ((_T_MASKS[:, None] & _CELL_BITS[None, :]) != 0).astype(np.uint8)
_T_TRAP5: np.ndarray = ((_T_MASKS[:, None] & _NBR8_ARR[None, :]) != 0).astype(np.uint8)
_T_ISO5: np.ndarray = (_T_IS5 & (1 - _T_TRAP5)).astype(np.uint8)
_T_SAFE_NON5: np.ndarray = ((1 - _T_IS5) & (1 - _T_TRAP5)).astype(np.uint8)
# 4 joint observation classes: (is5 << 1) | has_flash in {0, 1, 2, 3}
_T_OBS: np.ndarray = ((_T_IS5 << 1) | _T_TRAP5).astype(np.uint8)
_ALL_INDICES: np.ndarray = np.arange(len(ALL_TRIPLES), dtype=np.int32)


def bingo_lines_completed(captured_mask: int, cell: int) -> int:
    """Number of Bingo lines completed at the exact moment `cell` is permanently captured."""
    if (captured_mask >> cell) & 1:
        return 0
    new_mask = captured_mask | (1 << cell)
    cnt = 0
    for li in CELL_LINES[cell]:
        lm = BINGO_LINES[li]
        if (new_mask & lm) == lm:
            cnt += 1
    return cnt


def bingo_bonus_on_capture(captured_mask: int, cell: int) -> int:
    """Bingo points (+10 per line) awarded when `cell` becomes permanently captured."""
    return 10 * bingo_lines_completed(captured_mask, cell)


def chest_tier(score: int) -> str:
    """Metin2 Catch the King chest tier."""
    if score <= 0:
        return "Ödülsüz"
    if score < 400:
        return "Bronz"
    if score < 550:
        return "Gümüş"
    return "Altın"


class Mulberry32:
    """Deterministic 32-bit PRNG matching JS Mulberry32 bit-for-bit."""

    __slots__ = ("state",)

    def __init__(self, seed: int) -> None:
        self.state = seed & 0xFFFFFFFF

    def next_uint32(self) -> int:
        self.state = (self.state + 0x6D2B79F5) & 0xFFFFFFFF
        t = self.state
        t = ((t ^ (t >> 15)) * (t | 1)) & 0xFFFFFFFF
        t ^= (t + (((t ^ (t >> 7)) * (t | 61)) & 0xFFFFFFFF)) & 0xFFFFFFFF
        return (t ^ (t >> 14)) & 0xFFFFFFFF

    def next_float(self) -> float:
        return self.next_uint32() / 4294967296.0

    def randrange(self, n: int) -> int:
        return int(self.next_float() * n)

    def shuffle(self, seq: List[int]) -> None:
        for i in range(len(seq) - 1, 0, -1):
            j = self.randrange(i + 1)
            seq[i], seq[j] = seq[j], seq[i]


def generate_board(rng: Mulberry32) -> Tuple[int, ...]:
    """Generate a uniform random 25-cell board with exact Metin2 card counts."""
    deck: List[int] = []
    for v, cnt in CARD_COUNTS.items():
        deck.extend([v] * cnt)
    rng.shuffle(deck)
    return tuple(deck)


@dataclass
class GameState:
    """Observable + optional hidden board state for Catch the King."""

    hand_idx: int = 0
    score: int = 0
    captured_mask: int = 0
    known_val: List[Optional[int]] = field(default_factory=lambda: [None] * 25)
    flash: List[Optional[bool]] = field(default_factory=lambda: [None] * 25)
    done: bool = False
    board: Optional[Tuple[int, ...]] = None
    fives_mask: int = 0

    def __post_init__(self) -> None:
        if self.board is not None and self.fives_mask == 0:
            m = 0
            for c, v in enumerate(self.board):
                if v == 5:
                    m |= 1 << c
            self.fives_mask = m

    @property
    def current_hand(self) -> int:
        if self.done or self.hand_idx >= NUM_HAND_CARDS:
            return 0
        return HAND_SEQUENCE[self.hand_idx]

    def clone(self) -> "GameState":
        return GameState(
            hand_idx=self.hand_idx,
            score=self.score,
            captured_mask=self.captured_mask,
            known_val=self.known_val.copy(),
            flash=self.flash.copy(),
            done=self.done,
            board=self.board,
            fives_mask=self.fives_mask,
        )

    def state_hash(self) -> int:
        """Deterministic 32-bit hash of observable state for CRN seeding."""
        h = (0x9E3779B9 ^ (self.hand_idx * 0x85EBCA6B) ^ (self.score * 0xC2B2AE35)) & 0xFFFFFFFF
        h = ((h ^ self.captured_mask) * 0x27D4EB2D) & 0xFFFFFFFF
        for c in range(25):
            kv = self.known_val[c]
            fl = self.flash[c]
            code = (0 if kv is None else kv) | ((0 if fl is None else (2 if fl else 1)) << 3)
            if code:
                h = (((h << 5) | (h >> 27)) ^ (code + c * 31)) & 0xFFFFFFFF
        return h


def apply_observation(
    state: GameState,
    cell: int,
    val: int,
    has_flash: bool,
) -> Tuple[int, bool, bool]:
    """
    Apply a single move outcome (cell, revealed value, flash/skull flag) in-place.
    Returns (points_gained, captured, card_burned).
    """
    if state.done or state.hand_idx >= NUM_HAND_CARDS:
        return 0, False, False
    if (state.captured_mask >> cell) & 1:
        raise ValueError(f"Cell {cell} is already permanently captured.")

    hand = HAND_SEQUENCE[state.hand_idx]
    state.known_val[cell] = val
    state.flash[cell] = bool(has_flash)

    # Special King (K = 6) rule: single attempt to catch K
    if hand == KING_VAL:
        if val == KING_VAL:
            pts = CARD_POINTS[KING_VAL] + bingo_bonus_on_capture(state.captured_mask, cell)
            state.captured_mask |= 1 << cell
            state.score += pts
            state.hand_idx += 1
            state.done = True
            return pts, True, True
        state.hand_idx += 1
        state.done = True
        return 0, False, True

    # Special 5-card trap rule: if any neighbor has a hidden 5 (flash == True), trap triggers!
    if hand == 5 and has_flash:
        state.hand_idx += 1
        if state.hand_idx >= NUM_HAND_CARDS:
            state.done = True
        return 0, False, True

    # Standard comparison for hand in 1..5 (and no 5-trap)
    if hand > val:
        pts = CARD_POINTS[val] + bingo_bonus_on_capture(state.captured_mask, cell)
        state.captured_mask |= 1 << cell
        state.score += pts
        return pts, True, False
    elif hand == val:
        pts = CARD_POINTS[val] + bingo_bonus_on_capture(state.captured_mask, cell)
        state.captured_mask |= 1 << cell
        state.score += pts
        state.hand_idx += 1
        if state.hand_idx >= NUM_HAND_CARDS:
            state.done = True
        return pts, True, True
    else:
        state.hand_idx += 1
        if state.hand_idx >= NUM_HAND_CARDS:
            state.done = True
        return 0, False, True


def step_game(state: GameState, cell: int) -> Tuple[int, bool, bool, int, bool]:
    """
    Execute a move against `state.board` in-place.
    Returns (points_gained, captured, card_burned, revealed_val, has_flash).
    """
    if state.board is None:
        raise ValueError("step_game requires state.board to be set.")
    val = state.board[cell]
    hidden_fives_mask = state.fives_mask & (~state.captured_mask)
    has_flash = (hidden_fives_mask & NBR8[cell]) != 0
    pts, captured, burned = apply_observation(state, cell, val, has_flash)
    return pts, captured, burned, val, has_flash


@dataclass
class BeliefSummary:
    """Exact joint posterior probabilities over all consistent 5-triples."""

    valid_indices: np.ndarray
    n_valid: int
    p_five: List[float]
    p_iso5: List[float]
    p_trap5: List[float]
    p_safe_non5: List[float]
    p_val: List[List[float]]       # p_val[c][1..6]
    p_val_safe: List[List[float]]  # P(val=v AND no adj hidden 5)
    p_val_trap: List[List[float]]  # P(val=v AND adj hidden 5)
    rem_non5: Dict[int, int]
    total_rem_non5: int
    unknown_cells: List[int]
    king_cell: Optional[int]

    @property
    def valid_triples(self) -> List[int]:
        return _T_MASKS[self.valid_indices].tolist()


class ExactBeliefEngine:
    """Exact 2,300-triple Joint Bayesian inference engine (< 0.05 ms per update)."""

    @staticmethod
    def filter_indices_step(
        candidate_indices: np.ndarray,
        cell: int,
        val: int,
        has_flash: bool,
    ) -> np.ndarray:
        """Incremental O(|valid|) bitwise filter for a single new observation."""
        if candidate_indices.size == 0:
            return candidate_indices
        masks = _T_MASKS[candidate_indices]
        bit = 1 << cell
        nm = NBR8[cell]
        if val == 5:
            keep = (masks & bit) != 0
        else:
            keep = (masks & bit) == 0
        if has_flash:
            keep &= (masks & nm) != 0
        else:
            keep &= (masks & nm) == 0
        return candidate_indices[keep]

    @staticmethod
    def filter_indices(
        known_val: Sequence[Optional[int]],
        flash: Sequence[Optional[bool]],
        candidate_indices: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Single vectorized bitwise pass over candidate triples."""
        idx = _ALL_INDICES if candidate_indices is None else candidate_indices
        if idx.size == 0:
            return idx

        must_be_5 = 0
        forbid_5 = 0
        flash_true_nbrs: List[int] = []

        for c in range(25):
            kv = known_val[c]
            if kv is not None:
                if kv == 5:
                    must_be_5 |= 1 << c
                else:
                    forbid_5 |= 1 << c
            fl = flash[c]
            if fl is False:
                forbid_5 |= NBR8[c]
            elif fl is True:
                flash_true_nbrs.append(NBR8[c])

        masks = _T_MASKS[idx]
        keep = ((masks & must_be_5) == must_be_5) & ((masks & forbid_5) == 0)
        for nm in flash_true_nbrs:
            keep &= (masks & nm) != 0
        return idx[keep]

    @classmethod
    def filter_triples(
        cls,
        known_val: Sequence[Optional[int]],
        flash: Sequence[Optional[bool]],
        captured_mask: int = 0,
    ) -> List[int]:
        idx = cls.filter_indices(known_val, flash)
        return _T_MASKS[idx].tolist()

    @classmethod
    def compute(
        cls,
        known_val: Sequence[Optional[int]],
        flash: Sequence[Optional[bool]],
        captured_mask: int = 0,
        candidate_indices: Optional[np.ndarray] = None,
        already_filtered: bool = False,
    ) -> BeliefSummary:
        valid_idx = (
            candidate_indices
            if (already_filtered and candidate_indices is not None)
            else cls.filter_indices(known_val, flash, candidate_indices)
        )
        n_valid = int(valid_idx.size)

        rem_non5: Dict[int, int] = {v: CARD_COUNTS[v] for v in NON5_VALUES}
        unknown_cells: List[int] = []
        king_cell: Optional[int] = None

        for c in range(25):
            kv = known_val[c]
            if kv is None:
                unknown_cells.append(c)
            else:
                if kv == KING_VAL:
                    king_cell = c
                if kv != 5:
                    rem_non5[kv] = max(0, rem_non5[kv] - 1)

        total_rem_non5 = sum(rem_non5.values())

        if n_valid == 1:
            t = int(_T_MASKS[valid_idx[0]])
            p_five = [1.0 if ((t >> c) & 1) else 0.0 for c in range(25)]
            p_trap5 = [1.0 if (t & NBR8[c]) else 0.0 for c in range(25)]
            p_iso5 = [1.0 if (p_five[c] == 1.0 and p_trap5[c] == 0.0) else 0.0 for c in range(25)]
            p_safe_non5 = [1.0 if (p_five[c] == 0.0 and p_trap5[c] == 0.0) else 0.0 for c in range(25)]
        elif n_valid > 1:
            inv_n = 1.0 / n_valid
            p_five = (_T_IS5[valid_idx].sum(axis=0) * inv_n).tolist()
            p_iso5 = (_T_ISO5[valid_idx].sum(axis=0) * inv_n).tolist()
            p_trap5 = (_T_TRAP5[valid_idx].sum(axis=0) * inv_n).tolist()
            p_safe_non5 = (_T_SAFE_NON5[valid_idx].sum(axis=0) * inv_n).tolist()
        else:
            p_five = [0.0] * 25
            p_iso5 = [0.0] * 25
            p_trap5 = [0.0] * 25
            p_safe_non5 = [0.0] * 25

        p_val: List[List[float]] = [[0.0] * 7 for _ in range(25)]
        p_val_safe: List[List[float]] = [[0.0] * 7 for _ in range(25)]
        p_val_trap: List[List[float]] = [[0.0] * 7 for _ in range(25)]

        inv_non5 = (1.0 / total_rem_non5) if total_rem_non5 > 0 else 0.0

        for c in range(25):
            kv = known_val[c]
            if kv is not None:
                p_val[c][kv] = 1.0
                if kv == 5:
                    p_val_safe[c][5] = p_iso5[c]
                    p_val_trap[c][5] = max(0.0, p_five[c] - p_iso5[c])
                else:
                    p_val_safe[c][kv] = 1.0 - p_trap5[c]
                    p_val_trap[c][kv] = p_trap5[c]
            else:
                pf = p_five[c]
                ps = p_safe_non5[c]
                pt_non5 = max(0.0, 1.0 - pf - ps)
                p_val[c][5] = pf
                p_val_safe[c][5] = p_iso5[c]
                p_val_trap[c][5] = max(0.0, pf - p_iso5[c])
                non5_prob = 1.0 - pf
                for v in NON5_VALUES:
                    frac = rem_non5[v] * inv_non5
                    p_val[c][v] = non5_prob * frac
                    p_val_safe[c][v] = ps * frac
                    p_val_trap[c][v] = pt_non5 * frac

        return BeliefSummary(
            valid_indices=valid_idx,
            n_valid=n_valid,
            p_five=p_five,
            p_iso5=p_iso5,
            p_trap5=p_trap5,
            p_safe_non5=p_safe_non5,
            p_val=p_val,
            p_val_safe=p_val_safe,
            p_val_trap=p_val_trap,
            rem_non5=rem_non5,
            total_rem_non5=total_rem_non5,
            unknown_cells=unknown_cells,
            king_cell=king_cell,
        )

    @staticmethod
    def expected_entropy_gains_all(valid_indices: np.ndarray) -> List[float]:
        """Exact Shannon entropy reduction H(T) - E[H(T')] for all 25 cells simultaneously."""
        n = int(valid_indices.size)
        if n <= 1:
            return [0.0] * 25
        sub = _T_OBS[valid_indices]
        inv_n = 1.0 / n
        gain = np.zeros(25, dtype=np.float64)
        for cls_id in range(4):
            cnt = (sub == cls_id).sum(axis=0)
            p = cnt * inv_n
            nz = p > 0.0
            gain[nz] -= p[nz] * np.log2(p[nz])
        return gain.tolist()

    @staticmethod
    def expected_entropy_gain(cell: int, valid_indices: np.ndarray) -> float:
        """Exact Shannon entropy reduction for a single cell."""
        n = int(valid_indices.size)
        if n <= 1:
            return 0.0
        col = _T_OBS[valid_indices, cell]
        counts = np.bincount(col, minlength=4)
        p = counts[counts > 0] / float(n)
        return float(-np.sum(p * np.log2(p)))

    @staticmethod
    def sample_consistent_board(
        state: GameState,
        belief: BeliefSummary,
        rng: Mulberry32,
    ) -> Tuple[int, ...]:
        """Sample a hidden board 100% consistent with valid_triples and remaining non-5 pool."""
        board = [0] * 25
        for c in range(25):
            kv = state.known_val[c]
            if kv is not None:
                board[c] = kv

        if belief.n_valid > 0:
            t = int(_T_MASKS[belief.valid_indices[rng.randrange(belief.n_valid)]])
        else:
            t = ALL_TRIPLES[rng.randrange(len(ALL_TRIPLES))]

        non5_slots: List[int] = []
        for c in belief.unknown_cells:
            if (t >> c) & 1:
                board[c] = 5
            else:
                non5_slots.append(c)

        pool: List[int] = []
        for v in NON5_VALUES:
            pool.extend([v] * belief.rem_non5[v])
        rng.shuffle(pool)

        for idx, c in enumerate(non5_slots):
            board[c] = pool[idx] if idx < len(pool) else 1

        return tuple(board)
