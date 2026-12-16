"""Unit, probability, dominance, and performance tests for Canavar Üçlüsü."""

from __future__ import annotations

import json
import math
import random
import shutil
import subprocess
from pathlib import Path

from engines.canavar_uclusu.benchmark import (
    evaluate_strategy,
    make_dp_policy,
    policy_greedy_match,
    policy_naive_memory,
)
from engines.canavar_uclusu.rules import (
    NUM_SPECIES,
    MonsterTrioEnv,
    classify_tier,
)
from engines.canavar_uclusu.solver import (
    CanavarUclusuSolver,
    best_action,
    generate_step0_actions,
    generate_step1_actions,
    generate_step2_diff_actions,
    generate_step2_same_actions,
    get_solver,
    iter_all_counts,
)


def test_rules_and_tier_classification() -> None:
    assert classify_tier(9) == "gold"
    assert classify_tier(16) == "gold"
    assert classify_tier(17) == "silver"
    assert classify_tier(24) == "silver"
    assert classify_tier(25) == "bronze"

    env = MonsterTrioEnv(seed=42)
    assert len(env.deck) == 27
    for sp in range(NUM_SPECIES):
        assert env.deck.count(sp) == 3

    policy = make_dp_policy(get_solver(), "min_turns")
    while not env.done:
        assert env.cleared_count < 9
        idx = policy(env)
        res = env.flip_card(idx)
        if res["done"]:
            assert env.cleared_count == 9
    assert env.done
    assert env.legal_card_indices() == []


def test_all_transition_probabilities_sum_to_one() -> None:
    for c in iter_all_counts(NUM_SPECIES):
        acts = generate_step0_actions(c)
        if sum(c) == 0:
            assert acts == {}
            continue
        for name, trans in acts.items():
            assert math.isclose(sum(p for p, _ in trans), 1.0, abs_tol=1e-12), (
                f"step0 {c} {name}"
            )

    for c in iter_all_counts(NUM_SPECIES - 1):
        for kc_a in (0, 1, 2):
            for name, trans in generate_step1_actions(c, kc_a).items():
                assert math.isclose(sum(p for p, _ in trans), 1.0, abs_tol=1e-12), (
                    f"step1 {c} kc_a={kc_a} {name}"
                )
        for kc_a in (0, 1):
            for name, trans in generate_step2_same_actions(c, kc_a).items():
                assert math.isclose(sum(p for p, _ in trans), 1.0, abs_tol=1e-12), (
                    f"step2_same {c} kc_a={kc_a} {name}"
                )

    for c in iter_all_counts(NUM_SPECIES - 2):
        for kc_a in (0, 1, 2):
            for kc_b in (0, 1, 2):
                for name, trans in generate_step2_diff_actions(c, kc_a, kc_b).items():
                    assert math.isclose(
                        sum(p for p, _ in trans), 1.0, abs_tol=1e-12
                    ), f"step2_diff {c} kc_a={kc_a} kc_b={kc_b} {name}"


def test_zero_unknown_only_s3_legal_at_step0() -> None:
    for s3 in range(1, NUM_SPECIES + 1):
        acts = generate_step0_actions((0, 0, 0, s3))
        assert list(acts.keys()) == ["PICK_KNOWN_S3"]


def test_best_action_api_and_solve_time() -> None:
    solver = CanavarUclusuSolver()
    assert (solver.min_turns_ms + solver.gold_ms) < 5000.0
    assert solver.total_solve_ms < 10000.0

    env = MonsterTrioEnv(seed=7)
    res_gold = best_action(env, objective="gold")
    assert res_gold["action"] == "FLIP_UNKNOWN"
    assert res_gold["card_idx"] in env.unknown_card_indices()
    assert len(res_gold["actions"]) == 1

    res_min = best_action(env, objective="min_turns")
    assert res_min["action"] == "FLIP_UNKNOWN"

    res_silver = best_action(env, objective="silver")
    assert res_silver["action"] == "FLIP_UNKNOWN"


def test_analytical_vs_mc_and_dominance_50k() -> None:
    solver = get_solver()
    root = solver.root_values()

    naive_res = evaluate_strategy("naive_memory", policy_naive_memory, num_games=50000)
    greedy_res = evaluate_strategy("greedy_match", policy_greedy_match, num_games=50000)
    dp_min_res = evaluate_strategy(
        "exact_dp_min_turns", make_dp_policy(solver, "min_turns"), num_games=50000
    )
    dp_gold_res = evaluate_strategy(
        "exact_dp_gold", make_dp_policy(solver, "gold"), num_games=50000
    )

    assert abs(float(root["expected_turns_min_turns"]) - float(dp_min_res["avg_turns"])) < 0.05
    assert abs(float(root["gold_prob"]) - float(dp_gold_res["gold_rate"])) < 0.01

    assert float(dp_gold_res["gold_rate"]) >= float(naive_res["gold_rate"])
    assert float(dp_gold_res["gold_rate"]) >= float(greedy_res["gold_rate"])
    assert float(dp_min_res["avg_turns"]) < float(naive_res["avg_turns"])
    assert float(dp_min_res["avg_turns"]) <= float(greedy_res["avg_turns"])


def test_python_vs_js_exact_parity() -> None:
    node_bin = shutil.which("node")
    assert node_bin is not None, "Node.js is required for JS-Python parity test"

    engine_js = (
        Path(__file__).resolve().parents[1]
        / "web"
        / "events"
        / "canavar-uclusu"
        / "engine.js"
    )
    assert engine_js.is_file()

    solver = get_solver()
    rng = random.Random(2026)

    # Collect root + 60 random intermediate states across step 0, 1, 2
    samples = []
    for seed in range(25):
        env = MonsterTrioEnv(seed=seed)
        policy = make_dp_policy(solver, "gold")
        while not env.done:
            st = env.canonical_state()
            intra = st["intra_state"]
            kind = intra[0]
            if kind == "step0":
                payload = {
                    "step": 0,
                    "turnsUsed": st["turns_used"],
                    "counts": list(intra[1]),
                    "kcA": 0,
                    "kcB": 0,
                    "same": False,
                }
            elif kind == "step1":
                payload = {
                    "step": 1,
                    "turnsUsed": st["turns_used"],
                    "counts": list(intra[1]),
                    "kcA": intra[2],
                    "kcB": 0,
                    "same": False,
                }
            elif kind == "step2_same":
                payload = {
                    "step": 2,
                    "turnsUsed": st["turns_used"],
                    "counts": list(intra[1]),
                    "kcA": intra[2],
                    "kcB": 0,
                    "same": True,
                }
            else:
                payload = {
                    "step": 2,
                    "turnsUsed": st["turns_used"],
                    "counts": list(intra[1]),
                    "kcA": intra[2],
                    "kcB": intra[3],
                    "same": False,
                }

            for obj in ("gold", "min_turns"):
                py_res = solver.best_action(st, objective=obj)
                if obj == "gold":
                    py_gp, py_ne = py_res["value"]  # type: ignore[misc]
                    py_exp = st["turns_used"] - py_ne
                else:
                    py_gp = 0.0
                    py_exp = st["turns_used"] + float(py_res["value"])  # type: ignore[arg-type]
                samples.append(
                    {
                        "state": payload,
                        "objective": obj,
                        "py_action": py_res["action"],
                        "py_gold_prob": py_gp,
                        "py_exp_turns": py_exp,
                    }
                )
            env.flip_card(policy(env))

    # Root + at least 50 random intermediate samples
    chosen = [samples[0], samples[1]] + rng.sample(samples[2:], 60)

    js_script = (
        f"const engine = require({json.dumps(str(engine_js))});\n"
        "const E = globalThis.CanavarEngine;\n"
        "const s = E.getSolver();\n"
        "const cases = JSON.parse(process.argv[1]);\n"
        "const out = cases.map(c => {\n"
        "  const r = s.bestAction(c.state, c.objective);\n"
        "  return { action: r.action, goldProb: r.goldProb, expectedTurns: r.expectedTurns };\n"
        "});\n"
        "console.log(JSON.stringify({ root: s.rootValues(), out }));\n"
    )
    proc = subprocess.run(
        [node_bin, "-e", js_script, json.dumps([c["state"] and {"state": c["state"], "objective": c["objective"]} for c in chosen])],
        capture_output=True,
        text=True,
        check=True,
    )
    parsed = json.loads(proc.stdout)

    py_root = solver.root_values()
    js_root = parsed["root"]
    assert math.isclose(float(py_root["gold_prob"]), js_root["goldProb"], abs_tol=1e-9)
    assert math.isclose(
        float(py_root["expected_turns_min_turns"]),
        js_root["expectedTurnsMinTurns"],
        abs_tol=1e-9,
    )
    assert math.isclose(
        float(py_root["expected_turns_gold"]),
        js_root["expectedTurnsGold"],
        abs_tol=1e-9,
    )

    for c, js_r in zip(chosen, parsed["out"]):
        assert js_r["action"] == c["py_action"], f"Action mismatch: {c} vs {js_r}"
        assert math.isclose(js_r["expectedTurns"], c["py_exp_turns"], abs_tol=1e-9), (
            f"Expected turns mismatch: {c} vs {js_r}"
        )
        if c["objective"] == "gold":
            assert math.isclose(js_r["goldProb"], c["py_gold_prob"], abs_tol=1e-9), (
                f"Gold prob mismatch: {c} vs {js_r}"
            )
