import os
import sys
import numpy as np
import cv2
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from engines.balik.shapes import rot180_bitmask_np
from engines.balik.dp_solver.solve_dp import FULL_BOARD, QUANT_RANGES, dequantize_u16
from engines.balik.overlay.engine import BalikStockfishEngine, GameReviewTracker
from engines.balik.overlay.vision import PassiveScreenReader


def test_180_degree_symmetry_invariance():
    """Exact DP |V(b) - V(rot180(b))| < 5e-4, ONNX TTA < 1e-6 across 500 random boards."""
    rng = np.random.default_rng(77)
    boards = rng.integers(0, FULL_BOARD, size=500, dtype=np.uint32)
    boards_rot = rot180_bitmask_np(boards)

    # 1. Exact DP uint16 symmetry check (when local ~2.7 GB tablebase is present)
    e_dp = BalikStockfishEngine(prefer_exact_dp=True, objective="renewal")
    if e_dp.use_exact and e_dp.V_ren_u16 is not None:
        for t in (0, 5, 15):
            v1 = dequantize_u16(e_dp.V_ren_u16[t, boards], *QUANT_RANGES["V_renewal"])
            v2 = dequantize_u16(e_dp.V_ren_u16[t, boards_rot], *QUANT_RANGES["V_renewal"])
            max_diff = float(np.max(np.abs(v1 - v2)))
            assert max_diff < 5e-4, f"Exact DP symmetry diff {max_diff} >= 5e-4 at t={t}"

    # 2. ONNX TTA symmetry check
    e_onnx = BalikStockfishEngine(prefer_exact_dp=False, objective="renewal", use_tta=True)
    vals1 = e_onnx._eval_states_batch_onnx(boards.tolist(), step_next=5, use_tta=True)
    vals2 = e_onnx._eval_states_batch_onnx(boards_rot.tolist(), step_next=5, use_tta=True)
    max_tta_diff = float(np.max(np.abs(vals1 - vals2)))
    assert max_tta_diff < 1e-6, f"ONNX TTA symmetry diff {max_tta_diff} >= 1e-6"


@pytest.mark.parametrize("objective", ["renewal", "ev"])
@pytest.mark.parametrize("step_t", [0, 23])
def test_onnx_only_game_review_tracker_blunders(objective, step_t):
    """ONNX-only GameReviewTracker must detect blunders (ev_loss > 0.05) for both t<23 and t>=23, ev and renewal."""
    e_onnx = BalikStockfishEngine(prefer_exact_dp=False, objective=objective, use_tta=True)
    tracker = GameReviewTracker(e_onnx)
    # Trashing a 2x2 square on an empty board is a clear blunder in both objectives & steps
    entry = tracker.record_move(board_before=0, shape_id=1, step_t=step_t, player_action=24)
    assert entry["ev_loss"] > 0.05, f"Expected blunder ev_loss > 0.05 for obj={objective}, t={step_t}, got {entry}"


def test_deluxe_timing_empty_and_endgame():
    """evaluate_deluxe_timing returns sensible marginal_gain on empty board and 2x3-cavity endgame board."""
    e_dp = BalikStockfishEngine(prefer_exact_dp=True, objective="renewal")
    if not (e_dp.use_exact and e_dp.V_ren_del_u16 is not None and e_dp.E_del_u16 is not None):
        pytest.skip("Local Balik DP tablebase (.npy) not present; run engines/balik/dp_solver/solve_dp.py to enable.")

    # 1. Empty board at t=0
    res_empty = e_dp.evaluate_deluxe_timing(board=0, step_t=0)
    assert res_empty["can_fit"] is True
    assert res_empty["best_action"] is not None
    assert res_empty["decision"] in ("SIMDI BAS", "SAKLA")

    # 2. Endgame board with exact 2x3 empty hole at top-left (rows 0..1, cols 0..2) -> 1 move to win!
    hole_2x3 = 0
    for r in (0, 1):
        for c in (0, 1, 2):
            hole_2x3 |= (1 << (r * 6 + c))
    endgame_board = FULL_BOARD ^ hole_2x3
    res_end = e_dp.evaluate_deluxe_timing(board=endgame_board, step_t=8)
    assert res_end["can_fit"] is True
    assert res_end["best_action"] == 0
    assert res_end["decision"] == "SIMDI BAS"
    assert res_end["marginal_gain"] > 0.1, f"Expected large positive gain on 1-move-to-Gold-L board, got {res_end}"


def test_vision_1x1_vs_2x2_separation():
    """Synthetic preview box with LAB background calibration separates empty, 1x1, and 2x2 cleanly."""
    vr = PassiveScreenReader()
    vr.sprite_templates = {}  # Force Delta-E + scale fallback test
    vr.board_rect = (0, 0, 192, 128)  # cell_w=32, cell_h=32
    vr.shape_rect = (0, 0, 96, 96)

    # Calibrate dark-gray empty preview box background
    bg_img = np.full((96, 96, 3), (30, 32, 36), dtype=np.uint8)
    bg_lab = cv2.cvtColor(bg_img, cv2.COLOR_BGR2LAB).astype(np.float32)
    vr.shape_bg_lab = [float(v) for v in bg_lab.mean(axis=(0, 1))]

    # Empty box -> None
    vr.grab_region = lambda rect: bg_img
    assert vr.read_incoming_shape() is None

    # 1x1 block (32x32 px) -> shape_id 0 (even with identical neutral bright color, scale separates it!)
    img_1x1 = bg_img.copy()
    img_1x1[32:64, 32:64] = (200, 200, 200)
    vr.grab_region = lambda rect: img_1x1
    assert vr.read_incoming_shape() == 0

    # 2x2 block (64x64 px) -> shape_id 1 (even with identical neutral bright color!)
    img_2x2 = bg_img.copy()
    img_2x2[16:80, 16:80] = (200, 200, 200)
    vr.grab_region = lambda rect: img_2x2
    assert vr.read_incoming_shape() == 1
