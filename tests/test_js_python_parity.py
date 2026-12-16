"""Runtime Python <-> JavaScript 1:1 parity tests executed via Node.js.

Unlike static constant checks, these tests execute the actual production
browser engine scripts (`web/events/*/engine.js`) inside Node.js and assert
exact numerical and decision parity against the Python reference engines.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
NODE_BIN = shutil.which("node")

pytestmark = pytest.mark.skipif(
    NODE_BIN is None,
    reason="Node.js runtime not available; install Node.js to execute JS<->Python parity tests.",
)


def _run_node(script: str) -> dict:
    proc = subprocess.run(
        [NODE_BIN, "-e", script],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, f"Node parity script failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    return json.loads(proc.stdout.strip())


def test_js_python_parity_canavar_uclusu():
    """Verify web/events/canavar-uclusu/engine.js matches Python Exact Bellman DP to <1e-12."""
    from engines.canavar_uclusu.solver import get_solver

    py_solver = get_solver()
    py_root = py_solver.root_values()

    js_out = _run_node(
        r"""
const fs = require('fs');
const vm = require('vm');
const ctx = { globalThis: {}, console, performance };
ctx.globalThis = ctx;
vm.runInNewContext(fs.readFileSync('web/events/canavar-uclusu/engine.js', 'utf8'), ctx);
const solver = ctx.CanavarEngine.getSolver();
const root = solver.rootValues();

// Midgame board: species 0 cleared (3 cards), species 1 known-closed x2, species 2 opened once in turn 5
const known = new Array(27).fill(null);
const cleared = new Array(27).fill(false);
known[0] = known[1] = known[2] = 0;
cleared[0] = cleared[1] = cleared[2] = true;
known[3] = known[4] = 1;
known[5] = 2;
const actGold = solver.bestAction({ knownSpecies: known, cleared, opened: [5], turnsUsed: 5 }, 'gold');
const actMin = solver.bestAction({ knownSpecies: known, cleared, opened: [5], turnsUsed: 5 }, 'min_turns');
console.log(JSON.stringify({ root, actGold, actMin }));
"""
    )

    assert js_out["root"]["expectedTurnsMinTurns"] == pytest.approx(py_root["expected_turns_min_turns"], abs=1e-12)
    assert js_out["root"]["goldProb"] == pytest.approx(py_root["gold_prob"], abs=1e-12)
    assert js_out["root"]["expectedTurnsGold"] == pytest.approx(py_root["expected_turns_gold"], abs=1e-12)
    assert js_out["actGold"]["action"] == "FLIP_UNKNOWN"
    assert js_out["actMin"]["action"] == "FLIP_UNKNOWN"
    assert 0.0 < js_out["actGold"]["goldProb"] <= 1.0
    assert js_out["actMin"]["expectedRemainingTurns"] > 0.0


def test_js_python_parity_kahin():
    """Verify web/events/kahin/engine.js matches Python Exact Bayes + Expectimax to <1e-12."""
    from engines.kahin.belief import initial_black_belief, initial_white_belief, update_color_belief
    from engines.kahin.rules import FULL_MASK
    from engines.kahin.solver import KahinSolver

    BLACK, WHITE = "black", "white"

    py_solver = KahinSolver()
    # Test 1: Opening NPC-start decision (both black and white observed)
    py_b_card, py_b_q, py_b_qs = py_solver.best_action_npc(
        FULL_MASK, initial_black_belief(), initial_white_belief(), 0, BLACK
    )
    py_w_card, py_w_q, py_w_qs = py_solver.best_action_npc(
        FULL_MASK, initial_black_belief(), initial_white_belief(), 0, WHITE
    )

    # Test 2: Midgame after 2 rounds with Bayes belief updates
    p_mask = FULL_MASK ^ (1 << 4) ^ (1 << 5)
    p_b1, b_bel = update_color_belief(initial_black_belief(), BLACK, 4, 1)  # player 4 beat black
    p_w1, w_bel = update_color_belief(initial_white_belief(), WHITE, 5, -1)  # player 5 lost to white
    assert p_b1 > 0 and p_w1 > 0
    py_mid_card, py_mid_q, _ = py_solver.best_action_npc(p_mask, b_bel, w_bel, 0, BLACK)

    js_out = _run_node(
        r"""
const fs = require('fs');
const vm = require('vm');
const ctx = { globalThis: {}, console };
ctx.globalThis = ctx;
vm.runInNewContext(fs.readFileSync('web/events/kahin/engine.js', 'utf8'), ctx);
const K = ctx.KahinEngine;
const table = JSON.parse(fs.readFileSync('web/events/kahin/opening_table.json', 'utf8'));
const solver = new K.KahinSolver();
solver.setOpeningTable(table);

const rB = solver.bestActionNpc(K.FULL_MASK, K.initialBlackBelief(), K.initialWhiteBelief(), 0, K.BLACK);
const rW = solver.bestActionNpc(K.FULL_MASK, K.initialBlackBelief(), K.initialWhiteBelief(), 0, K.WHITE);

const uB = K.updateColorBelief(K.initialBlackBelief(), K.BLACK, 4, 1);
const uW = K.updateColorBelief(K.initialWhiteBelief(), K.WHITE, 5, -1);
const midMask = K.FULL_MASK ^ (1 << 4) ^ (1 << 5);
const rMid = solver.bestActionNpc(midMask, uB.belief, uW.belief, 0, K.BLACK);

console.log(JSON.stringify({ rB, rW, uBProb: uB.prob, uWProb: uW.prob, rMid }));
"""
    )

    assert js_out["rB"]["bestCard"] == py_b_card
    assert js_out["rB"]["bestQ"] == pytest.approx(py_b_q, abs=1e-12)
    assert js_out["rW"]["bestCard"] == py_w_card
    assert js_out["rW"]["bestQ"] == pytest.approx(py_w_q, abs=1e-12)
    assert js_out["uBProb"] == pytest.approx(p_b1, abs=1e-12)
    assert js_out["uWProb"] == pytest.approx(p_w1, abs=1e-12)
    assert js_out["rMid"]["bestCard"] == py_mid_card
    assert js_out["rMid"]["bestQ"] == pytest.approx(py_mid_q, abs=1e-12)
    for c, qv in py_b_qs.items():
        assert js_out["rB"]["qValues"][str(c)] == pytest.approx(qv, abs=1e-12)


def test_js_python_parity_yutnori():
    """Verify web/events/yutnori/engine.js matches Python rules, PC AI, and 128-dim feature encoding."""
    from engines.yutnori.model import encode_state
    from engines.yutnori.pc_ai import choose_pc_action
    from engines.yutnori.rules import apply_move, get_pc_probs, get_player_probs, load_prob_config

    cfg = load_prob_config()
    cases = [
        (20, 25, (0, 0), (0, 0), 4),
        (14, 23, (5, 10), (12, 22), 2),
        (8, 19, (1, 1), (15, 29), 5),
        (3, 21, (22, 27), (5, 22), 3),
    ]

    js_out = _run_node(
        f"""
const Y = require('./web/events/yutnori/engine.js');
const cases = {json.dumps([[t, s, list(p), list(c), r] for t, s, p, c, r in cases])};
const playerProbs = [];
for (let m = 0; m < 6; m++) {{
  playerProbs.push([Array.from(Y.getPlayerProbs(m, false)), Array.from(Y.getPlayerProbs(m, true))]);
}}
const pcProbs = [Array.from(Y.getPcProbs(false)), Array.from(Y.getPcProbs(true))];
const evals = cases.map(([t, s, p, c, r]) => {{
  const mv = Y.applyMove(p, c, 0, r);
  const pcAct = Y.choosePcAction(c, p, r);
  const feat = Array.from(Y.encodeState(t, s, p[0], p[1], c[0], c[1]));
  return {{ mv, pcAct, feat }};
}});
console.log(JSON.stringify({{ playerProbs, pcProbs, evals }}));
"""
    )

    for m in range(6):
        np.testing.assert_allclose(js_out["playerProbs"][m][0], get_player_probs(cfg, m, False), atol=1e-12)
        np.testing.assert_allclose(js_out["playerProbs"][m][1], get_player_probs(cfg, m, True), atol=1e-12)
    np.testing.assert_allclose(js_out["pcProbs"][0], get_pc_probs(cfg, False), atol=1e-12)
    np.testing.assert_allclose(js_out["pcProbs"][1], get_pc_probs(cfg, True), atol=1e-12)

    for idx, (t, s, p, c, r) in enumerate(cases):
        np_pair, nc_pair, cap, fin = apply_move(p, c, 0, r)
        ev = js_out["evals"][idx]
        assert tuple(ev["mv"]["newMover"]) == np_pair
        assert tuple(ev["mv"]["newOpp"]) == nc_pair
        assert ev["mv"]["capturedCount"] == cap
        assert ev["mv"]["finishedCount"] == fin
        assert ev["pcAct"] == choose_pc_action(c, p, r)
        py_feat = encode_state(t, s, p[0], p[1], c[0], c[1])
        np.testing.assert_allclose(ev["feat"], py_feat, atol=1e-6)


def test_js_python_parity_krali_yakala():
    """Verify web/events/krali-yakala/engine.js matches Python Exact 2300-triple Bayes & fast move selection."""
    from engines.krali_yakala.rules import (
        NBR8,
        ExactBeliefEngine,
        GameState,
        Mulberry32,
        apply_observation,
        generate_board,
    )
    from engines.krali_yakala.solver import choose_fast_move, load_weights

    weights = load_weights()
    rng = Mulberry32(2026)
    boards = [generate_board(rng) for _ in range(5)]

    py_traces = []
    for b in boards:
        st = GameState(board=b)
        # Play 3 asymmetric opening observations (cells 12, 6, 17) and compare Bayes + fast move
        obs = []
        for cell in (12, 6, 17):
            val = b[cell]
            fl = bool(((st.fives_mask & (~st.captured_mask)) & NBR8[cell]) != 0)
            apply_observation(st, cell, val, fl)
            obs.append([cell, val, fl])
        bel = ExactBeliefEngine.compute(st.known_val, st.flash, st.captured_mask)
        mv = choose_fast_move(st, bel, weights, "p_gold")
        py_traces.append(
            {
                "obs": obs,
                "n_valid": int(bel.n_valid),
                "p_trap5": [round(float(x), 10) for x in bel.p_trap5],
                "best_cell": int(mv.cell),
                "best_score": float(mv.score_key[0]),
            }
        )

    js_out = _run_node(
        f"""
const fs = require('fs');
const vm = require('vm');
const weights = JSON.parse(fs.readFileSync('engines/krali_yakala/best_weights.json', 'utf8')).weights;
const ctx = {{ WEIGHTS: weights, console, performance }};
vm.runInNewContext(fs.readFileSync('web/events/krali-yakala/engine.js', 'utf8'), ctx);
const traces = {json.dumps([t["obs"] for t in py_traces])};
const results = traces.map((obs) => {{
  const st = {{
    handIdx: 0,
    score: 0,
    capturedMask: 0,
    knownVal: new Array(25).fill(null),
    flash: new Array(25).fill(null),
    done: false,
  }};
  for (const [cell, val, fl] of obs) {{
    ctx.applyObs(st, cell, val, fl);
  }}
  const bel = ctx.computeBelief(st.knownVal, st.flash, null);
  const {{ ranked }} = ctx.rankFastMoves(st, bel, 'p_gold');
  const mv = ctx.chooseFastMove(st, bel, 'p_gold');
  return {{
    nValid: bel.nValid,
    pTrap5: Array.from(bel.pTrap5),
    bestCell: mv.cell,
    bestScore: ranked[0].sc,
    tiedCells: ranked.filter((r) => Math.abs(r.sc - ranked[0].sc) <= 1e-9).map((r) => r.cell),
  }};
}});
console.log(JSON.stringify({{ results }}));
"""
    )

    for py_t, js_r in zip(py_traces, js_out["results"]):
        assert js_r["nValid"] == py_t["n_valid"]
        np.testing.assert_allclose(js_r["pTrap5"], py_t["p_trap5"], atol=1e-9)
        assert js_r["bestScore"] == pytest.approx(py_t["best_score"], abs=1e-9)
        assert py_t["best_cell"] in js_r["tiedCells"]
