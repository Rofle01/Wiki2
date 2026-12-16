import os
import sys
import json
import numpy as np
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))
from engines.balik.shapes import SHAPE_NAMES, BOARD_ROWS, BOARD_COLS, BOARD_SIZE, NUM_SHAPES
from engines.balik.dp_solver.solve_dp import FULL_BOARD, QUANT_RANGES, dequantize_u16, build_placement_masks
from engines.balik.overlay.engine import BalikStockfishEngine

TABLEBASE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tablebase")


def main():
    e_dp = BalikStockfishEngine(prefer_exact_dp=True, objective="renewal")
    E_u16 = e_dp.E_u16
    V_ren = e_dp.V_ren_u16
    P_gold = e_dp.P_u16

    print("=" * 72)
    print("ANALIZ 1: ILK HAMLEDE EN SANSLI VE EN LANETLI TAS + EN BUYUK HATA")
    print("=" * 72)
    for s_id in range(NUM_SHAPES):
        res = e_dp.evaluate_position(0, s_id, 0)
        best_a = res["best_action"]
        best_r, best_c = divmod(best_a, 6) if best_a < 24 else (-1, -1)
        # Find worst valid placement on empty board
        worst_a = min(res["action_evals"].keys(), key=lambda a: res["action_evals"][a]["ren"])
        worst_loss = res["best_ren"] - res["action_evals"][worst_a]["ren"]
        wr, wc = divmod(worst_a, 6) if worst_a < 24 else (-1, -1)
        w_str = "COPE AT" if worst_a == 24 else f"({wr+1},{wc+1})"
        print(
            f"  {SHAPE_NAMES[s_id]:18s} | En Iyi: ({best_r+1},{best_c+1}) | Altin B: %{res['gold_L_prob']*100:5.2f} "
            f"| Beklenen Hamle: {res['exp_moves']:5.2f} | En Kotu: {w_str:7s} (Kayip: -{worst_loss:.3f})"
        )

    print("\n" + "=" * 72)
    print("ANALIZ 2: DELUXE (2x3) KEHANETI — BOS TAHTADA SIMDI MI BAS, SAKLA MI?")
    print("=" * 72)
    for t in (0, 2, 5, 8, 12, 20):
        d_res = e_dp.evaluate_deluxe_timing(0, t)
        print(
            f"  Bos Tahta (Hamle {t:2d}): Karar = {d_res['decision']:9s} | "
            f"Simdi={d_res['use_now_val']:+.4f} vs Sakla={d_res['save_val']:+.4f} (Fark: {d_res['marginal_gain']:+.4f})"
        )

    print("\n" + "=" * 72)
    print("ANALIZ 3: 50,000 OPTIMAL OYUNDA KUTSAL KOSELER vs LANETLI MERKEZ (DOLULUK HARITASI)")
    print("=" * 72)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    E_gpu = torch.from_numpy(dequantize_u16(np.array(E_u16), *QUANT_RANGES["E_min_moves"])).to(device)
    V_ren_gpu = torch.from_numpy(dequantize_u16(np.array(V_ren), *QUANT_RANGES["V_renewal"])).to(device)
    _, _, masks_gpu = build_placement_masks(device, include_deluxe=False)
    rho_star = e_dp.rho_star

    N = 50_000
    boards = torch.zeros(N, dtype=torch.int32, device=device)
    first_fill_step = torch.full((N, 24), 99, dtype=torch.int16, device=device)
    trash_counts = np.zeros(NUM_SHAPES, dtype=np.int64)
    seen_counts = np.zeros(NUM_SHAPES, dtype=np.int64)
    bit_shifts = torch.arange(24, dtype=torch.int32, device=device).unsqueeze(0)

    for step_t in range(25):
        alive = boards != FULL_BOARD
        if not alive.any():
            break
        idx = torch.nonzero(alive, as_tuple=True)[0]
        B = boards[idx]
        S = torch.randint(0, NUM_SHAPES, (B.shape[0],), device=device)
        win_val = 3.0 if (step_t + 1) <= 10 else 2.0
        next_B = B.clone()

        for s_id in range(NUM_SHAPES):
            sel = (S == s_id)
            cnt = int(sel.sum().item())
            if cnt == 0:
                continue
            seen_counts[s_id] += cnt
            b_s = B[sel]
            bl = b_s.long()
            best_e = E_gpu[bl]
            best_v = (1.0 - rho_star * best_e) if step_t >= 23 else V_ren_gpu[step_t + 1, bl]
            best_nb = b_s.clone()
            for m in masks_gpu[s_id]:
                valid = (b_s & m) == 0
                nb = b_s | m
                nbl = nb.long()
                is_full = (nb == FULL_BOARD)
                e_val = torch.where(is_full, torch.tensor(0.0, device=device), E_gpu[nbl])
                v_val = torch.where(is_full, torch.tensor(win_val, device=device),
                                    (1.0 - rho_star * e_val) if step_t >= 23 else V_ren_gpu[step_t + 1, nbl])
                better = valid & ((v_val > best_v + 1e-4) | ((torch.abs(v_val - best_v) <= 1e-4) & (e_val < best_e)))
                best_v = torch.where(better, v_val, best_v)
                best_e = torch.where(better, e_val, best_e)
                best_nb = torch.where(better, nb, best_nb)
            trash_counts[s_id] += int((best_nb == b_s).sum().item())
            next_B[sel] = best_nb

        newly_filled = ((next_B ^ B).unsqueeze(1) >> bit_shifts) & 1
        cur_ff = first_fill_step[idx]
        first_fill_step[idx] = torch.where(newly_filled.bool() & (cur_ff == 99), torch.tensor(step_t + 1, dtype=torch.int16, device=device), cur_ff)
        boards[idx] = next_B

    ff_np = first_fill_step.cpu().numpy()
    avg_fill_step = np.where(ff_np == 99, 26, ff_np).mean(axis=0).reshape(4, 6)
    print("  Her karenin ortalama kacinci hamlede doldugu (Dusuk = Ilk dolan kutsal kareler):")
    for r in range(4):
        row_s = "  ".join(f"{avg_fill_step[r, c]:5.2f}" for c in range(6))
        print(f"    Satir {r+1}: {row_s}")

    print("\n  Kahin'in Cope Atma (Kurban Etme) Oranlari:")
    for s_id in range(NUM_SHAPES):
        pct = trash_counts[s_id] / max(1, seen_counts[s_id]) * 100
        print(f"    {SHAPE_NAMES[s_id]:18s}: %{pct:5.2f} kurban ediliyor")


if __name__ == "__main__":
    main()
