"""Unit, rule, analytical-vs-Monte-Carlo, and dominance tests for Yutnori engine."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from engines.yutnori.pc_ai import choose_pc_action
from engines.yutnori.rules import (
    FINISH,
    HOME,
    NEXT_POS,
    NUM_ROLLS,
    ROLL_BACKDO,
    ROLL_DO,
    ROLL_GAE,
    ROLL_GEOL,
    ROLL_MO,
    ROLL_YUT,
    apply_move,
    get_pc_probs,
    get_player_probs,
    load_prob_config,
)
from engines.yutnori.solver import YutnoriSolver


def test_board_topology_and_shortcuts() -> None:
    assert NEXT_POS[HOME][ROLL_MO] == 5
    assert NEXT_POS[5][ROLL_GEOL] == 22
    assert NEXT_POS[22][ROLL_GEOL] == FINISH
    assert NEXT_POS[22][ROLL_YUT] == FINISH
    assert NEXT_POS[22][ROLL_MO] == FINISH

    # Passing corner 5 without stopping does not enter shortcut
    assert NEXT_POS[3][ROLL_GEOL] == 6
    assert NEXT_POS[8][ROLL_GEOL] == 11


def test_backdo_instant_finish_and_upgi() -> None:
    # Single piece at 1 with Back-do finishes immediately
    assert NEXT_POS[1][ROLL_BACKDO] == FINISH
    np_pair, nc_pair, cap, fin = apply_move((1, 5), (0, 0), 0, ROLL_BACKDO)
    assert np_pair == (5, FINISH)
    assert nc_pair == (0, 0)
    assert cap == 0
    assert fin == 1

    # Up-gi stack at (1, 1) with Back-do finishes both (+20p) and wins immediately
    np_pair, nc_pair, cap, fin = apply_move((1, 1), (0, 0), 0, ROLL_BACKDO)
    assert np_pair == (FINISH, FINISH)
    assert fin == 2


def test_backdo_no_piece_on_board_noop() -> None:
    # Both at home (0, 0) -> Back-do is a no-op
    np_pair, nc_pair, cap, fin = apply_move((0, 0), (3, 7), 0, ROLL_BACKDO)
    assert np_pair == (0, 0)
    assert nc_pair == (3, 7)
    assert cap == 0
    assert fin == 0

    # Verify in transition table: board stays identical and delta_s == 0
    solver = YutnoriSolver()
    b0 = solver.b_init
    assert int(solver.p_next_b[b0, ROLL_BACKDO, 0]) == b0
    assert int(solver.p_delta_s[b0, ROLL_BACKDO, 0]) == 0
    assert int(solver.p_next_b[b0, ROLL_BACKDO, 1]) == -3


def test_upgi_capture_by_pc() -> None:
    # Player has Up-gi stack at 5; PC at 2 rolls Geol (+3 -> 5) and captures both!
    pc_pair = (0, 2)
    p_pair = (5, 5)
    act = choose_pc_action(pc_pair, p_pair, ROLL_GEOL)
    new_pc, new_p, cap, fin = apply_move(pc_pair, p_pair, act, ROLL_GEOL)
    assert new_pc == (0, 5)
    assert new_p == (0, 0)
    assert cap == 2
    assert fin == 0

    # Check transition table c_delta_s == -2 (-20p)
    solver = YutnoriSolver()
    b = solver.state_to_idx[(5, 5, 0, 2)]
    assert int(solver.c_delta_s[b, ROLL_GEOL]) == -2


def test_probability_vectors_sum_to_one() -> None:
    cfg = load_prob_config()
    for is_extra in (False, True):
        pc_p = get_pc_probs(cfg, is_extra=is_extra)
        assert np.isclose(pc_p.sum(), 1.0, atol=1e-9)
        assert np.all(pc_p >= 0.0)
        for m in range(NUM_ROLLS):
            p = get_player_probs(cfg, m, is_extra=is_extra)
            assert np.isclose(p.sum(), 1.0, atol=1e-9)
            assert np.all(p >= 0.0)


def test_pc_ai_prefers_capture_over_finish_and_shortcut() -> None:
    # PC has piece a=3 (with Geol -> 6, captures player at 6) and piece b=18 (with Geol -> 29, finishes)
    pc_pair = (3, 18)
    p_pair = (6, 12)
    act = choose_pc_action(pc_pair, p_pair, ROLL_GEOL)
    assert act == 0  # Capturing at 6 beats finishing at 29

    # PC has piece a=2 (with Geol -> 5, shortcut) and piece b=4 (with Geol -> 7, captures player at 7)
    pc_pair2 = (2, 4)
    p_pair2 = (7, 12)
    act2 = choose_pc_action(pc_pair2, p_pair2, ROLL_GEOL)
    assert act2 == 1  # Capturing at 7 beats shortcut 5


def test_solver_query_apis() -> None:
    solver = YutnoriSolver()
    b0 = solver.b_init

    best_m, m_evs = solver.best_menu(20, 25, b0, is_extra=False, objective="gold")
    assert 0 <= best_m < NUM_ROLLS
    assert m_evs.shape == (NUM_ROLLS,)
    assert np.isclose(m_evs[best_m], np.max(m_evs))

    best_a, act_dict = solver.best_piece_action(20, 25, b0, ROLL_MO, is_extra=False, objective="gold")
    assert best_a == 0
    assert set(act_dict.keys()) == {0}

    open_m, open_evs, vp, vc, tot = solver.best_opening_menu("gold")
    assert 0 <= open_m < NUM_ROLLS
    assert open_evs.shape == (NUM_ROLLS,)
    assert 0.0 < vp < 1.0 and 0.0 < vc < 1.0
    assert np.isclose(tot, np.max(open_evs))


def test_analytical_vs_monte_carlo_and_dominance() -> None:
    report_path = Path(__file__).resolve().parents[1] / "artifacts" / "yutnori" / "benchmark_report.json"
    if not report_path.exists():
        pytest.skip("Local artifacts/yutnori/benchmark_report.json not present; run python -m engines.yutnori.benchmark.")

    with report_path.open("r", encoding="utf-8") as f:
        report = json.load(f)

    assert report["num_games"] == 50_000
    strats = report["strategies"]

    # Analytical vs Monte Carlo equivalence (< 0.015)
    theo_gold = report["analytical_root"]["gold"]["theoretical_gold_rate"]
    mc_gold = strats["exact_mdp_gold"]["gold_rate"]
    assert abs(theo_gold - mc_gold) < 0.015

    theo_silver = report["analytical_root"]["silver"]["theoretical_silver_plus_rate"]
    mc_silver = strats["exact_mdp_silver"]["silver_plus_rate"]
    assert abs(theo_silver - mc_silver) < 0.015

    # Dominance tests
    for baseline in ("mo_spam", "heuristic_basic", "backdo_ambush"):
        assert strats["exact_mdp_gold"]["gold_rate"] > strats[baseline]["gold_rate"]
        assert strats["exact_mdp_silver"]["silver_plus_rate"] > strats[baseline]["silver_plus_rate"]


def test_onnx_model_single_file_shape_and_range() -> None:
    import onnxruntime as ort

    project_root = Path(__file__).resolve().parents[1]
    artifacts_onnx = project_root / "artifacts" / "yutnori" / "yabby_yutnori.onnx"
    web_onnx = project_root / "web" / "events" / "yutnori" / "yabby_yutnori.onnx"
    onnx_path = artifacts_onnx if artifacts_onnx.exists() else web_onnx
    assert onnx_path.exists(), "Published web/events/yutnori/yabby_yutnori.onnx must exist."
    assert not Path(f"{onnx_path}.data").exists()

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0]
    out = sess.get_outputs()[0]
    assert inp.name == "features"
    assert out.name == "values"
    assert inp.shape[1] == 128
    assert out.shape[1] == 4

    from engines.yutnori.model import encode_state

    sample = np.stack(
        [
            encode_state(20, 25, 0, 0, 0, 0),
            encode_state(10, 22, 5, 10, 22, 27),
            encode_state(3, 16, 1, 29, 15, 29),
        ],
        axis=0,
    )
    preds = sess.run(["values"], {"features": sample})[0]
    assert preds.shape == (3, 4)
    assert np.all(preds >= 0.0) and np.all(preds <= 1.0)


def test_pytorch_vs_onnxruntime_parity() -> None:
    import torch

    from engines.yutnori.model import FEATURE_DIM, YutnoriValueNet, encode_states_batch
    from engines.yutnori.onnx_eval import YutnoriOnnxEngine

    artifacts_dir = Path(__file__).resolve().parents[1] / "artifacts" / "yutnori"
    pth_path = artifacts_dir / "yabby_yutnori.pth"
    if not pth_path.exists():
        pytest.skip("Local artifacts/yutnori/yabby_yutnori.pth not present in clean clone.")
    ckpt = torch.load(pth_path, map_location="cpu", weights_only=False)
    pt_model = YutnoriValueNet(
        in_dim=FEATURE_DIM, hidden=ckpt["hidden"], num_blocks=ckpt["num_blocks"]
    )
    pt_model.load_state_dict(ckpt["state_dict"])
    pt_model.eval()

    engine = YutnoriOnnxEngine(artifacts_dir)

    rng = np.random.default_rng(123)
    n = 64
    t_arr = rng.integers(0, 21, size=n)
    s_arr = rng.integers(0, 31, size=n)
    pa = rng.integers(0, 29, size=n)
    pb = np.maximum(pa, rng.integers(0, 30, size=n))
    ca = rng.integers(0, 29, size=n)
    cb = np.maximum(ca, rng.integers(0, 30, size=n))
    pieces = np.stack([pa, pb, ca, cb], axis=1)

    feats = encode_states_batch(t_arr, s_arr, pieces)
    with torch.no_grad():
        pt_out = pt_model(torch.from_numpy(feats)).numpy()
    ort_out = engine.predict_batch(feats)

    max_diff = float(np.max(np.abs(pt_out - ort_out)))
    assert max_diff < 1e-5


def test_onnx_vs_exact_mdp_mae_and_policy_agreement() -> None:
    from engines.yutnori.model import encode_states_batch
    from engines.yutnori.onnx_eval import YutnoriOnnxEngine

    solver = YutnoriSolver()
    engine = YutnoriOnnxEngine(solver.artifacts_dir)
    gold_tbl = solver.solve("gold")
    silver_tbl = solver.solve("silver")

    # Sample 200 reachable states from simulated trajectories
    from engines.yutnori.pc_ai import choose_pc_action
    from engines.yutnori.rules import (
        EXTRA_ROLLS,
        apply_move,
        get_legal_actions,
        get_pc_probs,
        get_player_probs,
    )

    cfg = solver.cfg
    rng = np.random.default_rng(999)
    p_norm_cdf = np.cumsum(get_player_probs(cfg, 4, False))
    pc_norm_cdf = np.cumsum(get_pc_probs(cfg, False))

    t_list, s_list, b_list = [], [], []
    while len(t_list) < 200:
        b = solver.b_init
        s = 25
        t = 20
        is_extra = False
        player_turn = bool(rng.integers(0, 2))
        while len(t_list) < 200:
            if player_turn:
                if not is_extra and t == 0:
                    break
                t_list.append(t)
                s_list.append(s)
                b_list.append(b)
                pa, pb, ca, cb = solver.idx_to_state[b]
                roll = int(np.searchsorted(p_norm_cdf, rng.random(), side="right"))
                roll = min(roll, 5)
                legal = get_legal_actions((pa, pb), roll)
                act = int(legal[rng.integers(0, len(legal))])
                cost = 0 if is_extra else 1
                if not is_extra:
                    t -= 1
                nb = int(solver.p_next_b[b, roll, act])
                ds = int(solver.p_delta_s[b, roll, act])
                s = max(0, min(30, s - cost + ds))
                if nb == -1:
                    break
                b = nb
                if roll in EXTRA_ROLLS:
                    is_extra = True
                else:
                    is_extra = False
                    if t == 0:
                        break
                    player_turn = False
            else:
                roll = int(np.searchsorted(pc_norm_cdf, rng.random(), side="right"))
                roll = min(roll, 5)
                nb = int(solver.c_next_b[b, roll])
                ds = int(solver.c_delta_s[b, roll])
                s = max(0, min(30, s + ds))
                if nb == -2:
                    break
                b = nb
                if roll in EXTRA_ROLLS:
                    is_extra = True
                else:
                    is_extra = False
                    player_turn = True

    t_arr = np.array(t_list, dtype=np.int64)
    s_arr = np.array(s_list, dtype=np.int64)
    pieces = np.array(solver.idx_to_state, dtype=np.int64)[b_list]
    feats = encode_states_batch(t_arr, s_arr, pieces)
    preds = engine.predict_batch(feats)

    exact_y = np.stack(
        [
            gold_tbl["V_c_norm"].numpy()[t_arr, b_list, s_arr],
            gold_tbl["V_p_extra"].numpy()[t_arr, b_list, s_arr],
            silver_tbl["V_c_norm"].numpy()[t_arr, b_list, s_arr],
            silver_tbl["V_p_extra"].numpy()[t_arr, b_list, s_arr],
        ],
        axis=1,
    )
    mae = float(np.mean(np.abs(preds - exact_y)))
    assert mae < 0.015

    # Policy agreement & EV regret on 100 reachable states
    menu_agree = 0
    regrets = []
    for i in range(100):
        t, s, b = t_list[i], s_list[i], b_list[i]
        pa, pb, ca, cb = solver.idx_to_state[b]
        m_exact, evs_exact = solver.best_menu(t, s, b, is_extra=False, objective="gold")
        m_onnx, _ = engine.best_menu(t, s, (pa, pb), (ca, cb), is_extra=False, objective="gold")
        if m_exact == m_onnx:
            menu_agree += 1
        regrets.append(float(evs_exact[m_exact] - evs_exact[m_onnx]))
    assert menu_agree >= 70
    assert float(np.mean(regrets)) < 0.005

    # Verify distill_report.json quality gate (<= 0.6 pp gap) when local training report exists
    report_path = solver.artifacts_dir / "distill_report.json"
    if report_path.exists():
        with report_path.open("r", encoding="utf-8") as f:
            rep = json.load(f)
        assert rep["num_games"] >= 20_000
        assert rep["gold_gap_pp"] <= 0.6
        assert rep["silver_gap_pp"] <= 0.6
