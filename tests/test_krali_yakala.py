"""Comprehensive pytest suite for Metin2 Kralı Yakala (Catch the King)."""

from __future__ import annotations

from itertools import combinations
from typing import List, Optional

import pytest

from engines.krali_yakala.rules import (
    ALL_TRIPLES,
    BINGO_LINES,
    CARD_COUNTS,
    CARD_POINTS,
    HAND_SEQUENCE,
    KING_VAL,
    NBR8,
    ExactBeliefEngine,
    GameState,
    Mulberry32,
    apply_observation,
    bingo_bonus_on_capture,
    chest_tier,
    generate_board,
    step_game,
)
from engines.krali_yakala.solver import solve_crn_rollout, solve_hand5_exact


def test_12_bingo_lines_and_870_theoretical_ceiling():
    """Verify exact 12 Bingo lines (5 rows, 5 cols, 2 diagonals) and 870 max score."""
    assert len(BINGO_LINES) == 12
    assert len(set(BINGO_LINES)) == 12
    for lm in BINGO_LINES:
        assert lm.bit_count() == 5

    # Verify sum of all 25 cards + 12 Bingos == 870
    card_sum = sum(CARD_COUNTS[v] * CARD_POINTS[v] for v in CARD_COUNTS)
    assert sum(CARD_COUNTS.values()) == 25
    assert card_sum == 750

    # Capture all 25 cells one by one and sum incremental Bingo bonuses
    captured = 0
    total_bingo = 0
    for c in range(25):
        total_bingo += bingo_bonus_on_capture(captured, c)
        captured |= 1 << c

    assert total_bingo == 120
    assert card_sum + total_bingo == 870

    # Verify chest tiers
    assert chest_tier(0) == "Ödülsüz"
    assert chest_tier(10) == "Bronz"
    assert chest_tier(399) == "Bronz"
    assert chest_tier(400) == "Gümüş"
    assert chest_tier(549) == "Gümüş"
    assert chest_tier(550) == "Altın"
    assert chest_tier(650) == "Altın"


def test_five_flash_excludes_self():
    """Opening a 5 must set flash=False if no OTHER hidden 5 is in NBR8, and flash=True if one is."""
    # Verify NBR8[c] never includes c itself
    for c in range(25):
        assert ((NBR8[c] >> c) & 1) == 0

    # Board with fives at:
    # - cell 0 (0,0) [isolated]
    # - cell 18 (3,3) and cell 24 (4,4) [adjacent to each other!]
    board = [1] * 25
    board[0] = 5
    board[18] = 5
    board[24] = 5
    board[12] = KING_VAL

    # Open isolated 5 at cell 0 with hand == 1 -> loses (0 pts), flash MUST be False
    st1 = GameState(board=tuple(board))
    pts, cap, burned, val, fl = step_game(st1, 0)
    assert val == 5
    assert fl is False
    assert pts == 0 and not cap and burned
    assert st1.known_val[0] == 5 and st1.flash[0] is False

    # Open adjacent 5 at cell 18 with hand == 1 -> loses (0 pts), flash MUST be True (cell 24 is in NBR8[18])
    pts2, cap2, burned2, val2, fl2 = step_game(st1, 18)
    assert val2 == 5
    assert fl2 is True
    assert pts2 == 0 and not cap2 and burned2
    assert st1.known_val[18] == 5 and st1.flash[18] is True


def test_isolated_five_capture_vs_adjacent_five_trap():
    """hand==5 captures isolated 5 (+50) vs adjacent 5 triggers trap (0 pts, advances to K)."""
    board = [1] * 25
    board[0] = 5   # isolated 5
    board[18] = 5  # adjacent pair (18, 24)
    board[24] = 5
    board[12] = KING_VAL
    hand5_idx = HAND_SEQUENCE.index(5)

    # Case A: Isolated 5 at cell 0 -> +50, captured, advances to K
    st_iso = GameState(hand_idx=hand5_idx, score=200, board=tuple(board))
    pts, cap, burned, val, fl = step_game(st_iso, 0)
    assert val == 5 and fl is False
    assert pts == 50 and cap is True and burned is True
    assert st_iso.score == 250
    assert (st_iso.captured_mask >> 0) & 1 == 1
    assert st_iso.current_hand == KING_VAL

    # Case B: Adjacent 5 at cell 18 -> trap triggers, 0 pts, NOT captured, advances directly to K
    st_trap = GameState(hand_idx=hand5_idx, score=200, board=tuple(board))
    pts, cap, burned, val, fl = step_game(st_trap, 18)
    assert val == 5 and fl is True
    assert pts == 0 and cap is False and burned is True
    assert st_trap.score == 200
    assert (st_trap.captured_mask >> 18) & 1 == 0
    assert st_trap.current_hand == KING_VAL

    # Case C: Non-5 cell adjacent to a 5 (cell 1 is adjacent to cell 0) -> trap triggers!
    st_nbr = GameState(hand_idx=hand5_idx, score=200, board=tuple(board))
    pts, cap, burned, val, fl = step_game(st_nbr, 1)
    assert val == 1 and fl is True
    assert pts == 0 and cap is False and burned is True
    assert st_nbr.score == 200
    assert st_nbr.current_hand == KING_VAL


def test_exact_belief_engine_brute_force_parity():
    """ExactBeliefEngine 2,300-triple posterior must match brute-force counting to < 1e-12."""
    assert len(ALL_TRIPLES) == 2300

    # Construct a rich mid-game observation state with separate known_val and flash
    known_val: List[Optional[int]] = [None] * 25
    flash: List[Optional[bool]] = [None] * 25
    known_val[6] = 3
    flash[6] = True
    known_val[18] = 1
    flash[18] = False
    known_val[8] = 5
    flash[8] = False  # cell 8 is an isolated 5!
    known_val[16] = 2
    flash[16] = True

    belief = ExactBeliefEngine.compute(known_val, flash)

    # Independent brute-force enumeration over all C(25, 3) triples
    bf_valid: List[int] = []
    for i, j, k in combinations(range(25), 3):
        t = (1 << i) | (1 << j) | (1 << k)
        ok = True
        for c in range(25):
            kv = known_val[c]
            if kv is not None:
                is5 = bool((t >> c) & 1)
                if (kv == 5) != is5:
                    ok = False
                    break
            fl = flash[c]
            if fl is not None:
                has_adj5 = (t & NBR8[c]) != 0
                if has_adj5 != fl:
                    ok = False
                    break
        if ok:
            bf_valid.append(t)

    assert belief.n_valid == len(bf_valid)
    assert belief.n_valid > 0

    # Compare all joint probabilities to < 1e-12
    n = float(len(bf_valid))
    for c in range(25):
        bf_five = sum(1 for t in bf_valid if (t >> c) & 1) / n
        bf_trap = sum(1 for t in bf_valid if (t & NBR8[c]) != 0) / n
        bf_iso5 = sum(1 for t in bf_valid if ((t >> c) & 1) and (t & NBR8[c]) == 0) / n
        bf_safe_non5 = sum(1 for t in bf_valid if not ((t >> c) & 1) and (t & NBR8[c]) == 0) / n

        assert abs(belief.p_five[c] - bf_five) < 1e-12
        assert abs(belief.p_trap5[c] - bf_trap) < 1e-12
        assert abs(belief.p_iso5[c] - bf_iso5) < 1e-12
        assert abs(belief.p_safe_non5[c] - bf_safe_non5) < 1e-12
        # Check probability sum == 1.0
        assert abs(sum(belief.p_val[c][1:7]) - 1.0) < 1e-12
        for v in range(1, 7):
            assert abs((belief.p_val_safe[c][v] + belief.p_val_trap[c][v]) - belief.p_val[c][v]) < 1e-12


def test_hand5_optimal_stopping_gold_threshold_divergence():
    """hand==5 optimal stopping must diverge based on Gold (>=550) threshold vs risky/safe continuation."""
    hand5_idx = HAND_SEQUENCE.index(5)

    # Setup: K is known at cell 24 (+100).
    # Two isolated 5s are known at cell 0 (+50, p_iso5 == 1.0) and cell 8 (+50, p_iso5 == 1.0).
    # Third 5 is constrained to adjacent pair {20, 21} (via cell 15 having flash=True),
    # while cell 22 is unknown non-5 (flash[17]=False? No, 17 neighbors 21/22; use cell 18 flash=False?
    # Better: cell 16 (3,1) has flash=True (neighbors 20,21,22), cell 18 (3,3) has flash=False (forbids 22,23,24),
    # so 3rd 5 is uniformly in {20, 21}! Since 20 and 21 are adjacent:
    # - p_trap5[20] = 0.5, p_trap5[21] = 0.5, p_trap5[22] = 0.5, p_five[22] = 0.0!
    known_val: List[Optional[int]] = [None] * 25
    flash: List[Optional[bool]] = [None] * 25
    captured_mask = 0

    known_val[0] = 5
    flash[0] = False
    known_val[8] = 5
    flash[8] = False
    known_val[24] = KING_VAL
    flash[24] = False

    known_5_nbrs = NBR8[0] | NBR8[8]
    ambig_nbrs = (NBR8[20] | NBR8[21]) & (~(1 << 16))
    for c in range(25):
        if c in (0, 8, 20, 21, 22, 24):
            continue
        known_val[c] = 1
        captured_mask |= 1 << c
        if c == 16 or ((known_5_nbrs >> c) & 1):
            flash[c] = True
        elif (ambig_nbrs >> c) & 1:
            flash[c] = None
        else:
            flash[c] = False

    belief = ExactBeliefEngine.compute(known_val, flash, captured_mask)
    assert belief.n_valid == 2
    assert belief.p_iso5[0] == 1.0
    assert abs(belief.p_trap5[20] - 0.5) < 1e-12
    assert abs(belief.p_trap5[21] - 0.5) < 1e-12
    assert abs(belief.p_trap5[22] - 0.5) < 1e-12
    assert belief.p_five[22] == 0.0

    # Scenario A: score = 400. Taking iso5 (0 or 8) + K (24) guarantees >= 550 (100% Gold)!
    # Opening any risky cell (20, 21, 22) has 50% chance to trap -> 400 + 100 (+bingos < 50) < 550!
    st_lock = GameState(
        hand_idx=hand5_idx,
        score=400,
        captured_mask=captured_mask,
        known_val=known_val.copy(),
        flash=flash.copy(),
    )
    ev_lock = solve_hand5_exact(st_lock, belief, objective="p_gold")
    assert ev_lock.cell in (0, 8), f"Expected isolated 5 to lock 100% Gold, got {ev_lock.cell}"
    assert ev_lock.p_gold == 1.0

    # Scenario B: score = 360. Taking iso5 + K cannot reach 550 (0% Gold).
    # Opening risky cell 22 (p_trap5=0.5, val in {2,3,4}) reaches >= 550 with 50% probability!
    st_push = GameState(
        hand_idx=hand5_idx,
        score=360,
        captured_mask=captured_mask,
        known_val=known_val.copy(),
        flash=flash.copy(),
    )
    ev_push = solve_hand5_exact(st_push, belief, objective="p_gold")
    assert ev_push.cell not in (0, 8), f"Expected risky cell to chase Gold >=550, got iso5 {ev_push.cell}"
    assert ev_push.p_gold > 0.0


def test_deterministic_crn_rollout_reproducibility():
    """CRN rollout must be 100% deterministic across repeated calls on the same observable state."""
    rng = Mulberry32(2026)
    board = generate_board(rng)
    st = GameState(board=board)
    # Play 4 moves to reach a non-trivial mid-game state
    for c in (6, 8, 16, 18):
        step_game(st, c)

    # Remove hidden board (solver mode) to ensure strict non-peeking
    obs = st.clone()
    obs.board = None
    obs.fives_mask = 0

    best1, evals1 = solve_crn_rollout(obs, objective="p_gold", top_k=6, n_rollouts=32)
    best2, evals2 = solve_crn_rollout(obs, objective="p_gold", top_k=6, n_rollouts=32)

    assert best1.cell == best2.cell
    assert best1.p_gold == best2.p_gold
    assert best1.p_silver == best2.p_silver
    assert best1.e_score == best2.e_score
    assert [(e.cell, e.e_score, e.p_gold) for e in evals1] == [
        (e.cell, e.e_score, e.p_gold) for e in evals2
    ]
