"""Vectorized Exact Layered Bellman MDP Solver for Metin2 Yutnori."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch

from .rules import (
    EXTRA_ROLLS,
    NUM_ROLLS,
    build_transition_tables,
    get_pc_probs,
    get_player_probs,
    load_prob_config,
    opening_start_prob,
)

MAX_THROWS = 20
MAX_SCORE_BUCKET = 30
NUM_SCORE_BUCKETS = MAX_SCORE_BUCKET + 1  # 0..30 (10-point units)
INIT_SCORE_BUCKET = 25  # 250 points
FIXED_POINT_TOL = 1e-6

_ARTIFACTS_DIR = Path(__file__).resolve().parents[2] / "artifacts" / "yutnori"


def _reward_vector(objective: str, device: torch.device) -> torch.Tensor:
    """Return terminal win reward vector R[s] of shape (31,) on device."""
    s = torch.arange(NUM_SCORE_BUCKETS, device=device, dtype=torch.float32)
    if objective == "gold":
        return (s >= 22).to(torch.float32)
    if objective == "silver":
        return (s >= 15).to(torch.float32)
    if objective == "ev_score":
        return 10.0 * s
    raise ValueError(f"Unknown objective: {objective!r}")


class YutnoriSolver:
    """Exact layered Bellman MDP solver and policy query engine for Yutnori."""

    def __init__(
        self,
        artifacts_dir: Path | str | None = None,
        device: str | None = None,
    ) -> None:
        self.artifacts_dir = Path(artifacts_dir) if artifacts_dir is not None else _ARTIFACTS_DIR
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)
        self.cfg = load_prob_config()

        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        self._load_or_build_transitions()

        # Precompute probability matrices: (6 menus, 6 rolls)
        self.P_norm_np = np.stack(
            [get_player_probs(self.cfg, m, is_extra=False) for m in range(NUM_ROLLS)],
            axis=0,
        ).astype(np.float32)
        self.P_extra_np = np.stack(
            [get_player_probs(self.cfg, m, is_extra=True) for m in range(NUM_ROLLS)],
            axis=0,
        ).astype(np.float32)
        self.pc_norm_np = get_pc_probs(self.cfg, is_extra=False).astype(np.float32)
        self.pc_extra_np = get_pc_probs(self.cfg, is_extra=True).astype(np.float32)

        # Solved tables per objective (kept on CPU float32 for fast indexing & saving)
        self._tables: Dict[str, dict] = {}

    def _load_or_build_transitions(self) -> None:
        cache_path = self.artifacts_dir / "transitions.npz"
        if cache_path.exists():
            data = np.load(cache_path, allow_pickle=False)
            self.idx_to_state = [tuple(int(x) for x in row) for row in data["idx_to_state"]]
            self.state_to_idx = {st: i for i, st in enumerate(self.idx_to_state)}
            self.p_next_b = data["p_next_b"]
            self.p_delta_s = data["p_delta_s"]
            self.c_next_b = data["c_next_b"]
            self.c_delta_s = data["c_delta_s"]
        else:
            tbl = build_transition_tables()
            self.idx_to_state = tbl["idx_to_state"]
            self.state_to_idx = tbl["state_to_idx"]
            self.p_next_b = tbl["p_next_b"]
            self.p_delta_s = tbl["p_delta_s"]
            self.c_next_b = tbl["c_next_b"]
            self.c_delta_s = tbl["c_delta_s"]
            np.savez(
                cache_path,
                idx_to_state=np.array(self.idx_to_state, dtype=np.int16),
                p_next_b=self.p_next_b,
                p_delta_s=self.p_delta_s,
                c_next_b=self.c_next_b,
                c_delta_s=self.c_delta_s,
            )

        self.num_b = len(self.idx_to_state)
        self.b_init = self.state_to_idx[(0, 0, 0, 0)]

    def _player_q_values(
        self,
        p_next_b_t: torch.Tensor,
        p_delta_s_t: torch.Tensor,
        s_grid: torch.Tensor,
        R: torch.Tensor,
        V_extra_target: torch.Tensor,
        V_norm_target: torch.Tensor,
        cost: int,
    ) -> torch.Tensor:
        """Compute Q[B, S, 6] for player over all 6 rolls, taking max over legal piece actions."""
        B = self.num_b
        S = NUM_SCORE_BUCKETS
        Q = torch.empty((B, S, NUM_ROLLS), device=self.device, dtype=torch.float32)

        for r in range(NUM_ROLLS):
            target = V_extra_target if r in EXTRA_ROLLS else V_norm_target

            nb0 = p_next_b_t[:, r, 0]
            ds0 = p_delta_s_t[:, r, 0]
            s_idx0 = torch.clamp(s_grid.unsqueeze(0) - cost + ds0.unsqueeze(1), 0, S - 1)
            nb0_c = torch.clamp(nb0, min=0)
            val0 = target[nb0_c.unsqueeze(1), s_idx0]
            val0 = torch.where((nb0 == -1).unsqueeze(1), R[s_idx0], val0)

            nb1 = p_next_b_t[:, r, 1]
            valid1 = (nb1 != -3).unsqueeze(1)
            if valid1.any():
                ds1 = p_delta_s_t[:, r, 1]
                s_idx1 = torch.clamp(s_grid.unsqueeze(0) - cost + ds1.unsqueeze(1), 0, S - 1)
                nb1_c = torch.clamp(nb1, min=0)
                val1 = target[nb1_c.unsqueeze(1), s_idx1]
                val1 = torch.where((nb1 == -1).unsqueeze(1), R[s_idx1], val1)
                Q[:, :, r] = torch.where(valid1, torch.maximum(val0, val1), val0)
            else:
                Q[:, :, r] = val0

        return Q

    def _pc_step(
        self,
        c_next_b_t: torch.Tensor,
        c_delta_s_t: torch.Tensor,
        s_grid: torch.Tensor,
        V_c_extra_t: torch.Tensor,
        V_p_norm_t: torch.Tensor,
        pc_probs_t: torch.Tensor,
    ) -> torch.Tensor:
        """Compute V_c[B, S] for PC given V_c_extra(t) and V_p_norm(t)."""
        B = self.num_b
        S = NUM_SCORE_BUCKETS
        Q_c = torch.empty((B, S, NUM_ROLLS), device=self.device, dtype=torch.float32)

        for r in range(NUM_ROLLS):
            target = V_c_extra_t if r in EXTRA_ROLLS else V_p_norm_t
            nb = c_next_b_t[:, r]
            ds = c_delta_s_t[:, r]
            s_idx = torch.clamp(s_grid.unsqueeze(0) + ds.unsqueeze(1), 0, S - 1)
            nb_c = torch.clamp(nb, min=0)
            val = target[nb_c.unsqueeze(1), s_idx]
            val = torch.where((nb == -2).unsqueeze(1), 0.0, val)
            Q_c[:, :, r] = val

        return torch.matmul(Q_c, pc_probs_t)

    def solve(self, objective: str = "gold", force: bool = False) -> dict:
        """Solve exact layered Bellman MDP for the given objective and cache to disk."""
        if not force and objective in self._tables:
            return self._tables[objective]

        ckpt_path = self.artifacts_dir / f"mdp_{objective}.pt"
        if not force and ckpt_path.exists():
            data = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            self._tables[objective] = data
            return data

        t_start = time.perf_counter()
        B = self.num_b
        S = NUM_SCORE_BUCKETS

        p_next_b_t = torch.from_numpy(self.p_next_b).to(device=self.device, dtype=torch.int64)
        p_delta_s_t = torch.from_numpy(self.p_delta_s).to(device=self.device, dtype=torch.int64)
        c_next_b_t = torch.from_numpy(self.c_next_b).to(device=self.device, dtype=torch.int64)
        c_delta_s_t = torch.from_numpy(self.c_delta_s).to(device=self.device, dtype=torch.int64)

        s_grid = torch.arange(S, device=self.device, dtype=torch.int64)
        R = _reward_vector(objective, self.device)

        P_norm_t = torch.from_numpy(self.P_norm_np).to(self.device).t()   # (6, 6)
        P_extra_t = torch.from_numpy(self.P_extra_np).to(self.device).t() # (6, 6)
        pc_norm_t = torch.from_numpy(self.pc_norm_np).to(self.device)      # (6,)
        pc_extra_t = torch.from_numpy(self.pc_extra_np).to(self.device)    # (6,)

        V_p_extra_all = torch.zeros((MAX_THROWS + 1, B, S), dtype=torch.float32, device="cpu")
        V_c_norm_all = torch.zeros((MAX_THROWS + 1, B, S), dtype=torch.float32, device="cpu")

        # t = 0: V_p_norm(0) = 0, V_c_norm(0) = 0, V_c_extra(0) = 0.
        # Solve V_p_extra(0) via fixed-point iteration.
        V_c_norm_0 = torch.zeros((B, S), device=self.device, dtype=torch.float32)
        V_p_extra = torch.zeros((B, S), device=self.device, dtype=torch.float32)
        for _ in range(200):
            Q = self._player_q_values(
                p_next_b_t, p_delta_s_t, s_grid, R, V_p_extra, V_c_norm_0, cost=0
            )
            V_new = torch.matmul(Q, P_extra_t).max(dim=-1).values
            diff = (V_new - V_p_extra).abs().max().item()
            V_p_extra = V_new
            if diff < FIXED_POINT_TOL:
                break

        V_p_extra_all[0] = V_p_extra.cpu()
        V_p_extra_prev = V_p_extra
        V_c_norm_prev = V_c_norm_0
        V_p_norm_20 = None

        # t = 1 .. 20
        for t in range(1, MAX_THROWS + 1):
            # 1. V_p_norm(t): 1 direct pass over V_p_extra(t-1) and V_c_norm(t-1)
            Q_norm = self._player_q_values(
                p_next_b_t, p_delta_s_t, s_grid, R, V_p_extra_prev, V_c_norm_prev, cost=1
            )
            V_p_norm_t = torch.matmul(Q_norm, P_norm_t).max(dim=-1).values

            # 2. V_c_extra(t) via fixed-point iteration, then V_c_norm(t) in 1 pass
            V_c_extra_t = torch.zeros((B, S), device=self.device, dtype=torch.float32)
            for _ in range(200):
                V_new = self._pc_step(
                    c_next_b_t, c_delta_s_t, s_grid, V_c_extra_t, V_p_norm_t, pc_extra_t
                )
                diff = (V_new - V_c_extra_t).abs().max().item()
                V_c_extra_t = V_new
                if diff < FIXED_POINT_TOL:
                    break

            V_c_norm_t = self._pc_step(
                c_next_b_t, c_delta_s_t, s_grid, V_c_extra_t, V_p_norm_t, pc_norm_t
            )

            # 3. V_p_extra(t) via fixed-point iteration
            V_p_extra_t = V_p_extra_prev.clone()
            for _ in range(200):
                Q_ext = self._player_q_values(
                    p_next_b_t, p_delta_s_t, s_grid, R, V_p_extra_t, V_c_norm_t, cost=0
                )
                V_new = torch.matmul(Q_ext, P_extra_t).max(dim=-1).values
                diff = (V_new - V_p_extra_t).abs().max().item()
                V_p_extra_t = V_new
                if diff < FIXED_POINT_TOL:
                    break

            V_p_extra_all[t] = V_p_extra_t.cpu()
            V_c_norm_all[t] = V_c_norm_t.cpu()
            V_p_extra_prev = V_p_extra_t
            V_c_norm_prev = V_c_norm_t

            if t == MAX_THROWS:
                V_p_norm_20 = V_p_norm_t.cpu()

        solve_sec = time.perf_counter() - t_start

        result = {
            "objective": objective,
            "num_b": B,
            "device": str(self.device),
            "solve_seconds": solve_sec,
            "V_p_extra": V_p_extra_all,
            "V_c_norm": V_c_norm_all,
            "V_p_norm_20": V_p_norm_20,
            "v_p_root": float(V_p_norm_20[self.b_init, INIT_SCORE_BUCKET].item()),
            "v_c_root": float(V_c_norm_all[MAX_THROWS, self.b_init, INIT_SCORE_BUCKET].item()),
        }
        torch.save(result, ckpt_path)
        self._tables[objective] = result
        return result

    def _q_single_state(
        self,
        t: int,
        s: int,
        b: int,
        is_extra: bool,
        objective: str,
    ) -> Tuple[np.ndarray, Dict[int, np.ndarray]]:
        """Compute exact per-roll Q[6] and per-action values for a single (t, s, b) state."""
        tbl = self.solve(objective)
        if is_extra:
            V_extra_target = tbl["V_p_extra"][t]
            V_norm_target = tbl["V_c_norm"][t]
            cost = 0
        else:
            if t <= 0:
                raise ValueError("Cannot take normal throw with t <= 0")
            V_extra_target = tbl["V_p_extra"][t - 1]
            V_norm_target = tbl["V_c_norm"][t - 1]
            cost = 1

        S = NUM_SCORE_BUCKETS
        R_np = (
            (np.arange(S) >= 22).astype(np.float64)
            if objective == "gold"
            else (np.arange(S) >= 15).astype(np.float64)
            if objective == "silver"
            else 10.0 * np.arange(S, dtype=np.float64)
        )

        q_rolls = np.zeros(NUM_ROLLS, dtype=np.float64)
        act_vals_by_roll: Dict[int, np.ndarray] = {}

        for r in range(NUM_ROLLS):
            target = V_extra_target if r in EXTRA_ROLLS else V_norm_target
            nb0 = int(self.p_next_b[b, r, 0])
            ds0 = int(self.p_delta_s[b, r, 0])
            s0 = max(0, min(S - 1, s - cost + ds0))
            v0 = float(R_np[s0]) if nb0 == -1 else float(target[nb0, s0].item())

            nb1 = int(self.p_next_b[b, r, 1])
            if nb1 != -3:
                ds1 = int(self.p_delta_s[b, r, 1])
                s1 = max(0, min(S - 1, s - cost + ds1))
                v1 = float(R_np[s1]) if nb1 == -1 else float(target[nb1, s1].item())
                q_rolls[r] = max(v0, v1)
                act_vals_by_roll[r] = np.array([v0, v1], dtype=np.float64)
            else:
                q_rolls[r] = v0
                act_vals_by_roll[r] = np.array([v0], dtype=np.float64)

        return q_rolls, act_vals_by_roll

    def best_menu(
        self,
        t: int,
        s: int,
        b: int,
        is_extra: bool,
        objective: str = "gold",
    ) -> Tuple[int, np.ndarray]:
        """Return (best_menu_idx, expected_values_for_all_6_menus)."""
        q_rolls, _ = self._q_single_state(t, s, b, is_extra, objective)
        P_mat = self.P_extra_np if is_extra else self.P_norm_np
        menu_vals = P_mat.astype(np.float64) @ q_rolls
        best_m = int(np.argmax(menu_vals))
        return best_m, menu_vals

    def best_piece_action(
        self,
        t: int,
        s: int,
        b: int,
        roll: int,
        is_extra: bool,
        objective: str = "gold",
    ) -> Tuple[int, Dict[int, float]]:
        """Return (best_action_idx, {legal_action_idx: expected_value})."""
        _, act_vals_by_roll = self._q_single_state(t, s, b, is_extra, objective)
        vals = act_vals_by_roll[roll]
        act_dict = {i: float(vals[i]) for i in range(len(vals))}
        best_a = int(np.argmax(vals))
        return best_a, act_dict

    def best_opening_menu(
        self,
        objective: str = "gold",
    ) -> Tuple[int, np.ndarray, float, float, float]:
        """Return (best_menu, menu_evs, v_p_start, v_c_start, best_expected_val)."""
        tbl = self.solve(objective)
        v_p = tbl["v_p_root"]
        v_c = tbl["v_c_root"]
        menu_evs = np.zeros(NUM_ROLLS, dtype=np.float64)
        for m in range(NUM_ROLLS):
            p_start = opening_start_prob(self.cfg, m)
            menu_evs[m] = p_start * v_p + (1.0 - p_start) * v_c
        best_m = int(np.argmax(menu_evs))
        return best_m, menu_evs, v_p, v_c, float(menu_evs[best_m])
