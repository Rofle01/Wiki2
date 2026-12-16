"""50,000-game Common Random Numbers (CRN) benchmark for Canavar Üçlüsü."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

from .rules import GOLD_MAX_TURNS, SILVER_MAX_TURNS, MonsterTrioEnv
from .solver import CanavarUclusuSolver, get_solver


def _pick_known_action_card(
    action_name: str, state: Dict[str, object]
) -> Optional[int]:
    other_groups: Dict[str, List[int]] = state["other_groups"]  # type: ignore[assignment]
    opened_species: Tuple[int, ...] = state["opened_species"]  # type: ignore[assignment]
    unknown_indices: List[int] = state["unknown_indices"]  # type: ignore[assignment]
    known_by_sp: Dict[int, List[int]] = state["known_closed_by_species"]  # type: ignore[assignment]

    if action_name == "FLIP_UNKNOWN":
        return unknown_indices[0]

    sp: Optional[int] = None
    if action_name in ("PICK_KNOWN_S1", "PICK_KNOWN_OTHER_S1"):
        sp = other_groups["s1"][0]
    elif action_name in ("PICK_KNOWN_S2", "PICK_KNOWN_OTHER_S2"):
        sp = other_groups["s2"][0]
    elif action_name in ("PICK_KNOWN_S3", "PICK_KNOWN_OTHER_S3"):
        sp = other_groups["s3"][0]
    elif action_name == "PICK_KNOWN_A":
        sp = opened_species[0]
    elif action_name == "PICK_KNOWN_B":
        sp = opened_species[1]

    if sp is None:
        raise ValueError(f"Could not map action {action_name} to species")
    return known_by_sp[sp][0]


def _any_known_card(env: MonsterTrioEnv) -> int:
    known_by_sp = env.known_closed_by_species()
    for sp in sorted(known_by_sp):
        if known_by_sp[sp]:
            return known_by_sp[sp][0]
    raise RuntimeError("No known closed card available")


def make_naive_memory_policy() -> Callable[[MonsterTrioEnv], int]:
    """Clear known trios (s3) at turn start; otherwise always flip 3 unknown cards."""
    clearing_species: Optional[int] = None

    def _policy(env: MonsterTrioEnv) -> int:
        nonlocal clearing_species
        state = env.canonical_state()
        step = state["step"]
        other_groups: Dict[str, List[int]] = state["other_groups"]  # type: ignore[assignment]
        unknown_indices: List[int] = state["unknown_indices"]  # type: ignore[assignment]
        known_by_sp: Dict[int, List[int]] = state["known_closed_by_species"]  # type: ignore[assignment]

        if step == 0:
            if other_groups["s3"]:
                clearing_species = other_groups["s3"][0]
                return known_by_sp[clearing_species][0]
            clearing_species = None
            if unknown_indices:
                return unknown_indices[0]
            return _any_known_card(env)

        if clearing_species is not None:
            return known_by_sp[clearing_species][0]
        if unknown_indices:
            return unknown_indices[0]
        return _any_known_card(env)

    return _policy


policy_naive_memory = make_naive_memory_policy()


def policy_greedy_match(env: MonsterTrioEnv) -> int:
    """Clear s3; opportunistically match s2 on step 1 or same-pair on step 2."""
    state = env.canonical_state()
    step = state["step"]
    other_groups: Dict[str, List[int]] = state["other_groups"]  # type: ignore[assignment]
    opened_species: Tuple[int, ...] = state["opened_species"]  # type: ignore[assignment]
    kc_map: Dict[int, int] = state["known_closed_count"]  # type: ignore[assignment]
    unknown_indices: List[int] = state["unknown_indices"]  # type: ignore[assignment]
    known_by_sp: Dict[int, List[int]] = state["known_closed_by_species"]  # type: ignore[assignment]

    if step == 0:
        if other_groups["s3"]:
            sp = other_groups["s3"][0]
            return known_by_sp[sp][0]
        if unknown_indices:
            return unknown_indices[0]
        return _any_known_card(env)

    if step == 1:
        sp_a = opened_species[0]
        if kc_map[sp_a] == 2:
            return known_by_sp[sp_a][0]
        if unknown_indices:
            return unknown_indices[0]
        return _any_known_card(env)

    # step == 2
    if len(opened_species) == 1:
        sp_a = opened_species[0]
        if kc_map[sp_a] == 1:
            return known_by_sp[sp_a][0]
    if unknown_indices:
        return unknown_indices[0]
    return _any_known_card(env)


def make_dp_policy(
    solver: CanavarUclusuSolver, objective: str
) -> Callable[[MonsterTrioEnv], int]:
    """Build a memoized fast policy function backed by the exact DP solver."""
    policy_cache: Dict[Tuple[object, int], str] = {}

    def _policy(env: MonsterTrioEnv) -> int:
        state = env.canonical_state()
        intra = state["intra_state"]
        if objective == "min_turns":
            t_key = 0
        elif objective == "silver":
            t_key = min(int(state["turns_used"]), SILVER_MAX_TURNS + 1)  # type: ignore[arg-type]
        else:
            t_key = min(int(state["turns_used"]), GOLD_MAX_TURNS + 1)  # type: ignore[arg-type]
        cache_key = (intra, t_key)
        action_name = policy_cache.get(cache_key)
        if action_name is None:
            res = solver.best_action(state, objective=objective)
            action_name = str(res["action"])
            policy_cache[cache_key] = action_name
        card_idx = _pick_known_action_card(action_name, state)
        if card_idx is None:
            raise RuntimeError(f"Null card_idx for action {action_name}")
        return card_idx

    return _policy


def _percentile(sorted_vals: List[int], q: float) -> float:
    idx = int(q * (len(sorted_vals) - 1))
    return float(sorted_vals[idx])


def evaluate_strategy(
    name: str,
    policy_fn: Callable[[MonsterTrioEnv], int],
    num_games: int = 50000,
    seed_offset: int = 0,
) -> Dict[str, object]:
    """Run num_games deterministic CRN games and compute summary metrics."""
    t0 = time.perf_counter()
    turns_list: List[int] = []
    gold_count = 0
    silver_plus_count = 0

    env = MonsterTrioEnv(seed=0)
    for g in range(num_games):
        env.reset(seed=seed_offset + g)
        while not env.done:
            card_idx = policy_fn(env)
            env.flip_card(card_idx)
        t = env.turns
        turns_list.append(t)
        if t <= GOLD_MAX_TURNS:
            gold_count += 1
        if t <= SILVER_MAX_TURNS:
            silver_plus_count += 1

    turns_list.sort()
    elapsed_s = time.perf_counter() - t0
    return {
        "strategy": name,
        "games": num_games,
        "gold_rate": gold_count / num_games,
        "silver_plus_rate": silver_plus_count / num_games,
        "avg_turns": sum(turns_list) / num_games,
        "p50_turns": _percentile(turns_list, 0.50),
        "p90_turns": _percentile(turns_list, 0.90),
        "min_turns": turns_list[0],
        "max_turns": turns_list[-1],
        "eval_seconds": round(elapsed_s, 3),
    }


def run_benchmark(
    num_games: int = 50000,
    output_path: Optional[Path] = None,
) -> Dict[str, object]:
    """Run full 4-strategy CRN benchmark and save JSON report."""
    solver = get_solver()
    root_vals = solver.root_values()

    strategies = [
        ("naive_memory", policy_naive_memory),
        ("greedy_match", policy_greedy_match),
        ("exact_dp_min_turns", make_dp_policy(solver, "min_turns")),
        ("exact_dp_gold", make_dp_policy(solver, "gold")),
    ]

    results: Dict[str, Dict[str, object]] = {}
    for name, fn in strategies:
        results[name] = evaluate_strategy(name, fn, num_games=num_games)

    report = {
        "num_games": num_games,
        "solver_stats": {
            "num_turn_states": solver.num_turn_states,
            "num_intra_nodes": solver.num_intra_nodes,
            "min_turns_ms": round(solver.min_turns_ms, 2),
            "gold_ms": round(solver.gold_ms, 2),
            "silver_ms": round(solver.silver_ms, 2),
            "total_solve_ms": round(solver.total_solve_ms, 2),
        },
        "analytical": root_vals,
        "strategies": results,
        "analytical_vs_mc": {
            "exact_dp_min_turns": {
                "analytical_avg_turns": root_vals["expected_turns_min_turns"],
                "mc_avg_turns": results["exact_dp_min_turns"]["avg_turns"],
                "diff_avg_turns": abs(
                    float(root_vals["expected_turns_min_turns"])  # type: ignore[arg-type]
                    - float(results["exact_dp_min_turns"]["avg_turns"])  # type: ignore[arg-type]
                ),
            },
            "exact_dp_gold": {
                "analytical_gold_rate": root_vals["gold_prob"],
                "mc_gold_rate": results["exact_dp_gold"]["gold_rate"],
                "diff_gold_rate": abs(
                    float(root_vals["gold_prob"])  # type: ignore[arg-type]
                    - float(results["exact_dp_gold"]["gold_rate"])  # type: ignore[arg-type]
                ),
                "analytical_avg_turns": root_vals["expected_turns_gold"],
                "mc_avg_turns": results["exact_dp_gold"]["avg_turns"],
                "diff_avg_turns": abs(
                    float(root_vals["expected_turns_gold"])  # type: ignore[arg-type]
                    - float(results["exact_dp_gold"]["avg_turns"])  # type: ignore[arg-type]
                ),
            },
        },
    }

    if output_path is None:
        output_path = (
            Path(__file__).resolve().parents[2]
            / "artifacts"
            / "canavar_uclusu"
            / "benchmark_report.json"
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    report = run_benchmark(num_games=50000)
    stats = report["solver_stats"]
    print(
        f"Solver: {stats['num_turn_states']} turn states, "
        f"{stats['num_intra_nodes']} intra nodes | "
        f"min_turns={stats['min_turns_ms']}ms, gold={stats['gold_ms']}ms, "
        f"silver={stats['silver_ms']}ms, total={stats['total_solve_ms']}ms"
    )
    print("\nStrategy Comparison (50,000 CRN games):")
    header = f"{'Strategy':<20} {'Gold(<=16)':>10} {'Silver+(<=24)':>14} {'AvgTurns':>10} {'P50':>6} {'P90':>6}"
    print(header)
    print("-" * len(header))
    for name, row in report["strategies"].items():  # type: ignore[union-attr]
        print(
            f"{name:<20} "
            f"{row['gold_rate']*100:>9.2f}% "
            f"{row['silver_plus_rate']*100:>13.2f}% "
            f"{row['avg_turns']:>10.4f} "
            f"{row['p50_turns']:>6.1f} "
            f"{row['p90_turns']:>6.1f}"
        )
    cmp = report["analytical_vs_mc"]
    print("\nAnalytical vs 50k MC:")
    print(
        f"  min_turns avg: analytical={cmp['exact_dp_min_turns']['analytical_avg_turns']:.5f}, "
        f"mc={cmp['exact_dp_min_turns']['mc_avg_turns']:.5f}, "
        f"diff={cmp['exact_dp_min_turns']['diff_avg_turns']:.5f}"
    )
    print(
        f"  gold rate:     analytical={cmp['exact_dp_gold']['analytical_gold_rate']:.5f}, "
        f"mc={cmp['exact_dp_gold']['mc_gold_rate']:.5f}, "
        f"diff={cmp['exact_dp_gold']['diff_gold_rate']:.5f}"
    )


if __name__ == "__main__":
    main()
