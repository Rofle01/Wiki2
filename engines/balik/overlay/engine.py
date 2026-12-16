import os
import sys
import json
import numpy as np
import onnxruntime as ort

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))
from engines.balik.shapes import (
    ALL_SHAPES_DEFS, SHAPE_NAMES, rot180_bitmask_np,
    BOARD_ROWS, BOARD_COLS, BOARD_SIZE, NUM_SHAPES, DELUXE_SHAPE_ID
)
from engines.balik.dp_solver.solve_dp import QUANT_RANGES, dequantize_u16

FULL_BOARD = (1 << BOARD_SIZE) - 1
DEFAULT_RHO_STAR = 0.135081


class BalikStockfishEngine:
    """
    v3 Unified Stockfish Engine:
      - Exact DP v3 uint16 tablebase (including d=1 Deluxe timing layer)
      - 2D Conv ResNet ONNX v3 (~660 KB) with 180-deg TTA
      - Two-pass true tolerance tie-break (no round(..., 4) discretization bugs)
    """
    def __init__(self, prefer_exact_dp=True, objective="renewal", use_tta=True):
        balik_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        project_root = os.path.abspath(os.path.join(balik_dir, "..", ".."))
        self.tb_dir = os.path.join(balik_dir, "dp_solver", "tablebase")
        web_onnx = os.path.join(project_root, "web", "events", "balik", "yabby.onnx")
        art_onnx = os.path.join(project_root, "artifacts", "balik", "stockfish_v3_conv.onnx")
        self.onnx_path = web_onnx if os.path.exists(web_onnx) else art_onnx

        self.objective = objective  # "renewal" | "ev"
        self.use_tta = use_tta
        self.rho_star = DEFAULT_RHO_STAR
        self._bit_shifts = np.arange(BOARD_SIZE, dtype=np.uint32)[None, :]

        self.shape_masks = [[] for _ in range(len(ALL_SHAPES_DEFS))]
        self.shape_anchors = [[] for _ in range(len(ALL_SHAPES_DEFS))]
        self.anchor_to_mask = [{} for _ in range(len(ALL_SHAPES_DEFS))]
        for s_id, shape in enumerate(ALL_SHAPES_DEFS):
            for r in range(BOARD_ROWS):
                for c in range(BOARD_COLS):
                    valid, mask = True, 0
                    for dr, dc in shape:
                        nr, nc = r + dr, c + dc
                        if 0 <= nr < BOARD_ROWS and 0 <= nc < BOARD_COLS:
                            mask |= (1 << (nr * BOARD_COLS + nc))
                        else:
                            valid = False
                            break
                    if valid:
                        anchor = r * BOARD_COLS + c
                        self.shape_masks[s_id].append(mask)
                        self.shape_anchors[s_id].append(anchor)
                        self.anchor_to_mask[s_id][anchor] = mask

        summary_path = os.path.join(self.tb_dir, "dp_summary.json")
        if os.path.exists(summary_path):
            with open(summary_path, "r", encoding="utf-8") as f:
                sdata = json.load(f)
            if "renewal_policy" in sdata:
                self.rho_star = float(sdata["renewal_policy"]["rho_star"])
            elif "renewal_max_openings_per_chest" in sdata:
                self.rho_star = float(sdata["renewal_max_openings_per_chest"])

        self.use_exact = False
        self.E_u16 = self.P_u16 = self.V_ev_u16 = self.V_ren_u16 = None
        self.E_del_u16 = self.V_ren_del_u16 = None

        if prefer_exact_dp and os.path.exists(os.path.join(self.tb_dir, "V_renewal_t0_23_u16.npy")):
            self.E_u16 = np.load(os.path.join(self.tb_dir, "E_min_moves_u16.npy"), mmap_mode="r")
            self.P_u16 = np.load(os.path.join(self.tb_dir, "P_gold_L_k1_10_u16.npy"), mmap_mode="r")
            self.V_ev_u16 = np.load(os.path.join(self.tb_dir, "V_metin2_ev_t0_23_u16.npy"), mmap_mode="r")
            self.V_ren_u16 = np.load(os.path.join(self.tb_dir, "V_renewal_t0_23_u16.npy"), mmap_mode="r")
            self.use_exact = True

        if os.path.exists(os.path.join(self.tb_dir, "V_renewal_deluxe_t0_23_u16.npy")):
            self.E_del_u16 = np.load(os.path.join(self.tb_dir, "E_deluxe_u16.npy"), mmap_mode="r")
            self.V_ren_del_u16 = np.load(os.path.join(self.tb_dir, "V_renewal_deluxe_t0_23_u16.npy"), mmap_mode="r")

        self.sess = None
        if os.path.exists(self.onnx_path):
            self.sess = ort.InferenceSession(self.onnx_path, providers=["CPUExecutionProvider"])

        if not self.use_exact and self.sess is None:
            raise FileNotFoundError(
                f"Neither Exact DP tablebase ({self.tb_dir}) nor ONNX model ({self.onnx_path}) was found."
            )

        self.backend_name = (
            "Exact DP v3 (uint16)"
            if self.use_exact
            else f"ONNX v3 ConvResNet ({'TTA' if self.use_tta else 'Fast'})"
        )

    def _eval_states_batch_onnx(self, boards_list, step_next, use_tta=None):
        tta = self.use_tta if use_tta is None else use_tta
        arr = np.array(boards_list, dtype=np.uint32)
        n = len(arr)
        arr_in = np.concatenate([arr, rot180_bitmask_np(arr)], axis=0) if tta else arr
        x = np.empty((len(arr_in), 25), dtype=np.float32)
        x[:, :24] = ((arr_in[:, None] >> self._bit_shifts) & 1).astype(np.float32)
        x[:, 24] = min(step_next, 25) / 25.0
        vals = self.sess.run(None, {"state": x})[0]
        if tta:
            vals = 0.5 * (vals[:n] + vals[n:])
        return vals  # (N, 4): [ev, ren, gold, em]

    def evaluate_position(self, board: int, shape_id: int, step_t: int):
        """Evaluate every legal action (trash + placements) for ANY shape including Deluxe 2x3."""
        win_val = 3.0 if (step_t + 1) <= 10 else (2.0 if (step_t + 1) <= 24 else 1.0)
        legal_actions = [24]
        next_boards = [board]
        for m, a in zip(self.shape_masks[shape_id], self.shape_anchors[shape_id]):
            if (board & m) == 0:
                legal_actions.append(a)
                next_boards.append(board | m)

        action_evals = {}
        if self.use_exact:
            for a, nb in zip(legal_actions, next_boards):
                if nb == FULL_BOARD:
                    ev, ren, gold, em = win_val, win_val - self.rho_star, (1.0 if step_t < 10 else 0.0), 1.0
                else:
                    em_after = float(dequantize_u16(self.E_u16[nb], *QUANT_RANGES["E_min_moves"]))
                    em = em_after + 1.0
                    if step_t >= 23:
                        ev = 1.0
                        ren = 1.0 - self.rho_star * em
                    else:
                        ev = float(dequantize_u16(self.V_ev_u16[step_t + 1, nb], *QUANT_RANGES["V_metin2_ev"]))
                        ren = float(dequantize_u16(self.V_ren_u16[step_t + 1, nb], *QUANT_RANGES["V_renewal"])) - self.rho_star
                    gold = float(dequantize_u16(self.P_u16[9 - (step_t + 1), nb], *QUANT_RANGES["P_gold_L"])) if (step_t + 1) < 10 else 0.0
                action_evals[a] = {"ev": ev, "ren": ren, "gold_L": gold, "exp_moves": em, "next_board": nb}
        else:
            vals = self._eval_states_batch_onnx(next_boards, step_t + 1)
            for idx, (a, nb) in enumerate(zip(legal_actions, next_boards)):
                if nb == FULL_BOARD:
                    ev, ren, gold, em = win_val, win_val - self.rho_star, (1.0 if step_t < 10 else 0.0), 1.0
                else:
                    em_after = float(vals[idx, 3])
                    em = em_after + 1.0
                    if step_t >= 23:
                        ev = 1.0
                        ren = 1.0 - self.rho_star * em
                    else:
                        ev = float(vals[idx, 0])
                        ren = float(vals[idx, 1]) - self.rho_star
                    gold = float(vals[idx, 2]) if (step_t + 1) < 10 else 0.0
                action_evals[a] = {"ev": ev, "ren": ren, "gold_L": gold, "exp_moves": em, "next_board": nb}

        # Two-pass true tolerance tie-break (no round(..., 4) boundary bugs)
        key_metric = "ren" if self.objective == "renewal" else "ev"
        tol = 1e-4 if (self.use_exact or self.objective == "renewal") else 0.005
        max_score = max(action_evals[a][key_metric] for a in legal_actions)
        near_best = [a for a in legal_actions if action_evals[a][key_metric] >= max_score - tol]
        best_act = min(near_best, key=lambda a: action_evals[a]["exp_moves"])
        best_info = action_evals[best_act]

        return {
            "best_action": best_act,
            "best_mask": self.anchor_to_mask[shape_id].get(best_act, 0) if best_act < 24 else 0,
            "best_ev": best_info["ev"],
            "best_ren": best_info["ren"],
            "gold_L_prob": best_info["gold_L"],
            "exp_moves": best_info["exp_moves"],
            "action_evals": action_evals,
        }

    def evaluate_deluxe_timing(self, board: int, step_t: int):
        """
        Exact d=1 Deluxe stock timing advisor: compares using Deluxe 2x3 NOW vs SAVING it
        and drawing a normal piece. Requires V_renewal_deluxe_t0_23_u16.npy.
        """
        if self.V_ren_del_u16 is None or self.E_del_u16 is None or self.V_ren_u16 is None:
            raise FileNotFoundError("d=1 Deluxe timing tablebase not found. Run dp_solver/solve_dp.py first.")

        win_val = 3.0 if (step_t + 1) <= 10 else (2.0 if (step_t + 1) <= 24 else 1.0)

        # 1. Best "use Deluxe now" value & action
        use_now_val = -1e9
        best_act = None
        best_em = 1e9
        for m, a in zip(self.shape_masks[DELUXE_SHAPE_ID], self.shape_anchors[DELUXE_SHAPE_ID]):
            if (board & m) == 0:
                nb = board | m
                if nb == FULL_BOARD:
                    val, em = win_val - self.rho_star, 1.0
                else:
                    em = float(dequantize_u16(self.E_u16[nb], *QUANT_RANGES["E_min_moves"])) + 1.0
                    if step_t >= 23:
                        val = 1.0 - self.rho_star * em
                    else:
                        val = float(dequantize_u16(self.V_ren_u16[step_t + 1, nb], *QUANT_RANGES["V_renewal"])) - self.rho_star
                if val > use_now_val + 1e-4 or (abs(val - use_now_val) <= 1e-4 and em < best_em):
                    use_now_val, best_em, best_act = val, em, a

        # 2. Exact "save Deluxe & draw normal piece" value (average over 6 shapes on V_ren_d1[t+1])
        save_sum = 0.0
        for s_id in range(NUM_SHAPES):
            # Trash
            if step_t >= 23:
                best_s = 1.0 - self.rho_star * (float(dequantize_u16(self.E_del_u16[board], *QUANT_RANGES["E_deluxe"])) + 1.0)
            else:
                best_s = float(dequantize_u16(self.V_ren_del_u16[step_t + 1, board], *QUANT_RANGES["V_renewal_deluxe"])) - self.rho_star
            for m in self.shape_masks[s_id]:
                if (board & m) == 0:
                    nb = board | m
                    if nb == FULL_BOARD:
                        val = win_val - self.rho_star
                    elif step_t >= 23:
                        val = 1.0 - self.rho_star * (float(dequantize_u16(self.E_del_u16[nb], *QUANT_RANGES["E_deluxe"])) + 1.0)
                    else:
                        val = float(dequantize_u16(self.V_ren_del_u16[step_t + 1, nb], *QUANT_RANGES["V_renewal_deluxe"])) - self.rho_star
                    if val > best_s:
                        best_s = val
            save_sum += best_s
        save_val = save_sum / NUM_SHAPES

        can_fit = best_act is not None
        marginal_gain = (use_now_val - save_val) if can_fit else -1.0
        decision = "SIMDI BAS" if (can_fit and marginal_gain >= -1e-4) else "SAKLA"

        return {
            "can_fit": can_fit,
            "best_action": best_act,
            "use_now_val": round(float(use_now_val), 5) if can_fit else None,
            "save_val": round(float(save_val), 5),
            "marginal_gain": round(float(marginal_gain), 5),
            "decision": decision,
        }

    @staticmethod
    def grade_move(ev_loss: float):
        if ev_loss <= 0.005:
            return "Mukemmel", "#22c55e"
        elif ev_loss <= 0.03:
            return "Iyi", "#84cc16"
        elif ev_loss <= 0.08:
            return "Hata", "#facc15"
        elif ev_loss <= 0.18:
            return "Buyuk Hata", "#f97316"
        else:
            return "Facia (Blunder)", "#ef4444"


class GameReviewTracker:
    """Tracks a player's live game and generates a Chess.com-style post-game report."""
    def __init__(self, engine: BalikStockfishEngine):
        self.engine = engine
        self.reset()

    def reset(self):
        self.history = []

    def record_move(self, board_before: int, shape_id: int, step_t: int, player_action: int):
        eval_info = self.engine.evaluate_position(board_before, shape_id, step_t)
        best_act = eval_info["best_action"]
        best_e = eval_info["action_evals"][best_act]
        player_e = eval_info["action_evals"].get(player_action, eval_info["action_evals"][24])

        if self.engine.objective == "renewal":
            ev_loss = max(0.0, best_e["ren"] - player_e["ren"])
        else:
            if step_t >= 23 and best_e["ev"] <= 1.0 + 1e-6 and player_e["ev"] <= 1.0 + 1e-6:
                # Both stay at S=1.0 -> measure real loss via extra expected moves * rho_star
                ev_loss = self.engine.rho_star * max(0.0, player_e["exp_moves"] - best_e["exp_moves"])
            else:
                ev_loss = max(0.0, best_e["ev"] - player_e["ev"])

        grade, color = self.engine.grade_move(ev_loss)
        entry = {
            "move_num": step_t + 1,
            "shape_id": shape_id,
            "shape_name": SHAPE_NAMES[shape_id],
            "player_action": player_action,
            "best_action": best_act,
            "best_ev": round(best_e["ev"], 4),
            "player_ev": round(player_e["ev"], 4),
            "ev_loss": round(ev_loss, 4),
            "gold_L_prob": round(eval_info["gold_L_prob"] * 100, 1),
            "grade": grade,
            "color": color,
        }
        self.history.append(entry)
        return entry

    def summary(self):
        if not self.history:
            return {"accuracy": 100.0, "total_moves": 0, "total_ev_loss": 0.0, "grades": {}}
        total_loss = sum(h["ev_loss"] for h in self.history)
        avg_loss = total_loss / len(self.history)
        accuracy = max(0.0, min(100.0, 100.0 * np.exp(-4.5 * avg_loss)))
        grades = {}
        for h in self.history:
            grades[h["grade"]] = grades.get(h["grade"], 0) + 1
        return {
            "accuracy": round(float(accuracy), 1),
            "total_moves": len(self.history),
            "total_ev_loss": round(float(total_loss), 3),
            "grades": grades,
            "moves": self.history,
        }
