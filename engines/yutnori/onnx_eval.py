"""1-step exact lookahead ONNX inference and 20,000+ CRN benchmark verification."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import onnxruntime as ort

from .benchmark import SEED, _extract_policy_tables, _sample_from_cdf, simulate_strategy
from .model import FEATURE_DIM, encode_states_batch
from .rules import (
    EXTRA_ROLLS,
    FINISH,
    NUM_ROLLS,
    apply_move,
    get_legal_actions,
    get_pc_probs,
    get_player_probs,
    load_prob_config,
    player_starts_opening,
)
from .solver import INIT_SCORE_BUCKET, MAX_THROWS, NUM_SCORE_BUCKETS, YutnoriSolver

EVAL_GAMES = 20_000


class YutnoriOnnxEngine:
    """CPU ONNX Runtime 1-step lookahead decision engine (mirrors browser JS logic)."""

    def __init__(self, artifacts_dir: Path | str | None = None) -> None:
        if artifacts_dir is None:
            self.artifacts_dir = Path(__file__).resolve().parents[2] / "artifacts" / "yutnori"
        else:
            self.artifacts_dir = Path(artifacts_dir)

        self.cfg = load_prob_config()
        self.P_norm = np.stack(
            [get_player_probs(self.cfg, m, False) for m in range(NUM_ROLLS)], axis=0
        ).astype(np.float64)
        self.P_extra = np.stack(
            [get_player_probs(self.cfg, m, True) for m in range(NUM_ROLLS)], axis=0
        ).astype(np.float64)

        self.onnx_path = self.artifacts_dir / "yabby_yutnori.onnx"
        if not self.onnx_path.is_file():
            web_onnx = Path(__file__).resolve().parents[2] / "web" / "events" / "yutnori" / "yabby_yutnori.onnx"
            if web_onnx.is_file():
                self.onnx_path = web_onnx
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        self.sess = ort.InferenceSession(
            str(self.onnx_path), sess_options=opts, providers=["CPUExecutionProvider"]
        )
        self.input_name = self.sess.get_inputs()[0].name
        self.output_name = self.sess.get_outputs()[0].name

        meta_path = self.artifacts_dir / "opening_meta.json"
        if meta_path.exists():
            with meta_path.open("r", encoding="utf-8") as f:
                self.opening_meta = json.load(f)
        else:
            self.opening_meta = {}

    def predict_batch(self, features: np.ndarray) -> np.ndarray:
        """Run ONNX inference on (N, 128) float32 features -> (N, 4) float32 values."""
        return self.sess.run([self.output_name], {self.input_name: features})[0]

    @staticmethod
    def _terminal_value(s_next: int, objective: str) -> float:
        if objective == "gold":
            return 1.0 if s_next >= 22 else 0.0
        if objective == "silver":
            return 1.0 if s_next >= 15 else 0.0
        raise ValueError(f"Unsupported objective: {objective}")

    @staticmethod
    def _col_index(roll: int, objective: str) -> int:
        is_ext = roll in EXTRA_ROLLS
        if objective == "gold":
            return 1 if is_ext else 0
        if objective == "silver":
            return 3 if is_ext else 2
        raise ValueError(f"Unsupported objective: {objective}")

    def _eval_leaves(
        self,
        t: int,
        s: int,
        p_pair: Tuple[int, int],
        c_pair: Tuple[int, int],
        rolls: List[int],
        is_extra: bool,
        objective: str,
    ) -> Dict[int, List[float]]:
        """Evaluate all legal actions for the given rolls in a single ONNX batch call."""
        cost = 0 if is_extra else 1
        t_next = t if is_extra else t - 1

        results: Dict[int, List[float]] = {}
        query_meta: List[Tuple[int, int, int]] = []  # (roll, act_slot, col_idx)
        q_t: List[int] = []
        q_s: List[int] = []
        q_pieces: List[Tuple[int, int, int, int]] = []

        for r in rolls:
            actions = get_legal_actions(p_pair, r)
            vals = [0.0] * len(actions)
            for slot, act in enumerate(actions):
                np_pair, nc_pair, cap, fin = apply_move(p_pair, c_pair, act, r)
                s_next = max(0, min(NUM_SCORE_BUCKETS - 1, s - cost + cap + fin))

                if np_pair == (FINISH, FINISH):
                    vals[slot] = self._terminal_value(s_next, objective)
                elif (r not in EXTRA_ROLLS) and t_next == 0:
                    vals[slot] = 0.0
                else:
                    query_meta.append((r, slot, self._col_index(r, objective)))
                    q_t.append(t_next)
                    q_s.append(s_next)
                    q_pieces.append((np_pair[0], np_pair[1], nc_pair[0], nc_pair[1]))
            results[r] = vals

        if q_t:
            feats = encode_states_batch(
                np.array(q_t, dtype=np.int64),
                np.array(q_s, dtype=np.int64),
                np.array(q_pieces, dtype=np.int64),
            )
            preds = self.predict_batch(feats)
            for idx, (r, slot, col) in enumerate(query_meta):
                results[r][slot] = float(preds[idx, col])

        return results

    def best_piece_action(
        self,
        t: int,
        s: int,
        p_pair: Tuple[int, int],
        c_pair: Tuple[int, int],
        roll: int,
        is_extra: bool,
        objective: str = "gold",
    ) -> Tuple[int, List[float]]:
        """Choose best piece action using 1-step exact lookahead + ONNX value."""
        actions = get_legal_actions(p_pair, roll)
        vals = self._eval_leaves(t, s, p_pair, c_pair, [roll], is_extra, objective)[roll]
        if len(actions) == 1:
            return actions[0], vals
        return int(np.argmax(vals)), vals

    def best_menu(
        self,
        t: int,
        s: int,
        p_pair: Tuple[int, int],
        c_pair: Tuple[int, int],
        is_extra: bool,
        objective: str = "gold",
    ) -> Tuple[int, np.ndarray]:
        """Choose best menu (0..5) using single-batch (<=12) ONNX lookahead."""
        leaves = self._eval_leaves(
            t, s, p_pair, c_pair, list(range(NUM_ROLLS)), is_extra, objective
        )
        q_rolls = np.array([max(leaves[r]) for r in range(NUM_ROLLS)], dtype=np.float64)
        P_mat = self.P_extra if is_extra else self.P_norm
        menu_vals = P_mat @ q_rolls
        return int(np.argmax(menu_vals)), menu_vals


def benchmark_latency(engine: YutnoriOnnxEngine, n_iters: int = 1000) -> dict:
    """Measure single-batch (batch=12) CPU ONNX inference latency in milliseconds."""
    dummy = np.random.default_rng(42).random((12, FEATURE_DIM), dtype=np.float32)
    for _ in range(50):
        engine.predict_batch(dummy)
    times_ms = []
    for _ in range(n_iters):
        t0 = time.perf_counter()
        engine.predict_batch(dummy)
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    arr = np.array(times_ms, dtype=np.float64)
    return {
        "batch_size": 12,
        "mean_ms": float(arr.mean()),
        "p50_ms": float(np.median(arr)),
        "p95_ms": float(np.percentile(arr, 95)),
    }


def simulate_onnx_strategy(
    solver: YutnoriSolver,
    engine: YutnoriOnnxEngine,
    objective: str,
    num_games: int = EVAL_GAMES,
    seed: int = SEED,
) -> dict:
    """Simulate num_games with CRN RNG stream using 1-step lookahead ONNX engine."""
    cfg = solver.cfg
    p_norm_cdfs = [np.cumsum(get_player_probs(cfg, m, False)) for m in range(NUM_ROLLS)]
    p_extra_cdfs = [np.cumsum(get_player_probs(cfg, m, True)) for m in range(NUM_ROLLS)]
    pc_norm_cdf = np.cumsum(get_pc_probs(cfg, False))
    pc_extra_cdf = np.cumsum(get_pc_probs(cfg, True))

    p_next_b = solver.p_next_b
    p_delta_s = solver.p_delta_s
    c_next_b = solver.c_next_b
    c_delta_s = solver.c_delta_s
    idx_to_state = solver.idx_to_state
    b_init = solver.b_init

    if objective not in engine.opening_meta:
        raise KeyError(
            f"Missing opening_meta entry for objective={objective!r}. "
            "Run engines/yutnori/train_distill.py or provide a valid opening_meta.json."
        )
    open_m = int(engine.opening_meta[objective]["optimal_opening_menu_idx"])

    wins = 0
    gold = 0
    silver_plus = 0
    total_score = 0

    for g_idx in range(num_games):
        game_rng = np.random.default_rng(seed + g_idx)
        u_stream = game_rng.random(120)
        u_idx = 0

        p_open_roll = _sample_from_cdf(p_norm_cdfs[open_m], u_stream[u_idx])
        c_open_roll = _sample_from_cdf(pc_norm_cdf, u_stream[u_idx + 1])
        u_idx += 2

        player_turn = player_starts_opening(p_open_roll, c_open_roll)
        b = b_init
        s = INIT_SCORE_BUCKET
        t = MAX_THROWS
        is_extra = False
        final_score = 0

        while True:
            if u_idx >= len(u_stream):
                u_stream = np.concatenate([u_stream, game_rng.random(64)])
            u = u_stream[u_idx]
            u_idx += 1

            if player_turn:
                if not is_extra and t == 0:
                    final_score = 0
                    break

                pa, pb, ca, cb = idx_to_state[b]
                p_pair = (pa, pb)
                c_pair = (ca, cb)

                m, _ = engine.best_menu(t, s, p_pair, c_pair, is_extra, objective)
                roll = _sample_from_cdf(p_extra_cdfs[m] if is_extra else p_norm_cdfs[m], u)
                act, _ = engine.best_piece_action(t, s, p_pair, c_pair, roll, is_extra, objective)

                cost = 0 if is_extra else 1
                if not is_extra:
                    t -= 1

                nb = int(p_next_b[b, roll, act])
                ds = int(p_delta_s[b, roll, act])
                s = max(0, min(NUM_SCORE_BUCKETS - 1, s - cost + ds))

                if nb == -1:
                    final_score = 10 * s
                    wins += 1
                    break

                b = nb
                if roll in EXTRA_ROLLS:
                    is_extra = True
                else:
                    is_extra = False
                    if t == 0:
                        final_score = 0
                        break
                    player_turn = False
            else:
                roll = _sample_from_cdf(pc_extra_cdf if is_extra else pc_norm_cdf, u)
                nb = int(c_next_b[b, roll])
                ds = int(c_delta_s[b, roll])
                s = max(0, min(NUM_SCORE_BUCKETS - 1, s + ds))

                if nb == -2:
                    final_score = 0
                    break

                b = nb
                if roll in EXTRA_ROLLS:
                    is_extra = True
                else:
                    is_extra = False
                    player_turn = True

        total_score += final_score
        if final_score >= 220:
            gold += 1
        if final_score >= 150:
            silver_plus += 1

    return {
        "strategy": f"onnx_{objective}",
        "num_games": num_games,
        "gold_rate": gold / num_games,
        "silver_plus_rate": silver_plus / num_games,
        "win_rate": wins / num_games,
        "avg_score": total_score / num_games,
    }


def run_distill_eval(num_games: int = EVAL_GAMES, seed: int = SEED) -> dict:
    """Compare exact_mdp vs onnx on num_games CRN games and save distill_report.json."""
    solver = YutnoriSolver()
    engine = YutnoriOnnxEngine(solver.artifacts_dir)

    latency = benchmark_latency(engine)
    onnx_bytes = engine.onnx_path.stat().st_size

    gold_pol = _extract_policy_tables(solver, "gold")
    silver_pol = _extract_policy_tables(solver, "silver")

    t0 = time.perf_counter()
    res_exact_gold = simulate_strategy(solver, "exact_mdp_gold", num_games=num_games, seed=seed, policy=gold_pol)
    res_exact_silver = simulate_strategy(solver, "exact_mdp_silver", num_games=num_games, seed=seed, policy=silver_pol)
    res_onnx_gold = simulate_onnx_strategy(solver, engine, "gold", num_games=num_games, seed=seed)
    res_onnx_silver = simulate_onnx_strategy(solver, engine, "silver", num_games=num_games, seed=seed)
    eval_sec = time.perf_counter() - t0

    gold_gap_pp = (res_exact_gold["gold_rate"] - res_onnx_gold["gold_rate"]) * 100.0
    silver_gap_pp = (res_exact_silver["silver_plus_rate"] - res_onnx_silver["silver_plus_rate"]) * 100.0

    report = {
        "num_games": num_games,
        "seed": seed,
        "onnx_bytes": onnx_bytes,
        "onnx_kb": onnx_bytes / 1024.0,
        "latency_batch12": latency,
        "eval_seconds": eval_sec,
        "gold_gap_pp": gold_gap_pp,
        "silver_gap_pp": silver_gap_pp,
        "results": {
            "exact_mdp_gold": res_exact_gold,
            "onnx_gold": res_onnx_gold,
            "exact_mdp_silver": res_exact_silver,
            "onnx_silver": res_onnx_silver,
        },
    }

    out_path = solver.artifacts_dir / "distill_report.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    return report


def main() -> None:
    report = run_distill_eval()
    lat = report["latency_batch12"]
    print(
        f"ONNX size: {report['onnx_kb']:.1f} KB | "
        f"batch=12 latency: mean={lat['mean_ms']:.3f} ms, p50={lat['p50_ms']:.3f} ms, p95={lat['p95_ms']:.3f} ms"
    )
    print(f"\n--- {report['num_games']:,}-Game CRN Exact MDP vs ONNX ---")
    print(f"{'Strategy':<20} {'Gold (>=220)':>13} {'Silver+ (>=150)':>16} {'Win Rate':>10} {'Avg Score':>11}")
    for name, m in report["results"].items():
        print(
            f"{name:<20} {m['gold_rate']*100:>12.2f}% {m['silver_plus_rate']*100:>15.2f}% "
            f"{m['win_rate']*100:>9.2f}% {m['avg_score']:>11.2f}"
        )
    print(
        f"\nGaps (exact - onnx): Gold={report['gold_gap_pp']:+.2f} pp | "
        f"Silver+={report['silver_gap_pp']:+.2f} pp"
    )


if __name__ == "__main__":
    main()
