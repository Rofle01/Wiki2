import os
import sys
import time
import numpy as np
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))
from engines.balik.shapes import NUM_SHAPES
from engines.balik.dp_solver.solve_dp import FULL_BOARD, QUANT_RANGES, dequantize_u16, build_placement_masks

TABLEBASE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tablebase")


def simulate_gpu(total_games=1_000_000, batch_size=100_000):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"GPU Oto-Oynatici Baslatiliyor: {total_games:,} oyun | Device: {device}")
    t0 = time.perf_counter()

    # Load exact uint16 tables onto GPU (~1.6 GB VRAM total)
    E_gpu = torch.from_numpy(
        dequantize_u16(np.load(os.path.join(TABLEBASE_DIR, "E_min_moves_u16.npy")), *QUANT_RANGES["E_min_moves"])
    ).to(device)
    V_ren_gpu = torch.from_numpy(
        dequantize_u16(np.load(os.path.join(TABLEBASE_DIR, "V_renewal_t0_23_u16.npy")), *QUANT_RANGES["V_renewal"])
    ).to(device)

    import json
    with open(os.path.join(TABLEBASE_DIR, "dp_summary.json"), "r", encoding="utf-8") as f:
        rho_star = float(json.load(f)["renewal_policy"]["rho_star"])

    _, _, masks_gpu = build_placement_masks(device, include_deluxe=False)

    all_moves = []
    total_trash = torch.zeros((), dtype=torch.int64, device=device)
    num_batches = total_games // batch_size

    for b_idx in range(num_batches):
        t_b = time.perf_counter()
        boards = torch.zeros(batch_size, dtype=torch.int32, device=device)
        moves_done = torch.zeros(batch_size, dtype=torch.int32, device=device)
        alive = torch.ones(batch_size, dtype=torch.bool, device=device)
        zero_t = torch.tensor(0.0, device=device)

        for step_t in range(120):
            active_idx = torch.nonzero(alive, as_tuple=True)[0]
            n_a = active_idx.shape[0]
            if n_a == 0:
                break
            B = boards[active_idx]
            S = torch.randint(0, NUM_SHAPES, (n_a,), dtype=torch.int64, device=device)
            win_val = 3.0 if (step_t + 1) <= 10 else (2.0 if (step_t + 1) <= 24 else 1.0)
            win_t = torch.tensor(win_val, device=device)

            next_B = B.clone()
            for s_id in range(NUM_SHAPES):
                sel = (S == s_id)
                b_s = B[sel]
                if b_s.shape[0] == 0:
                    continue
                bl = b_s.long()

                best_e = E_gpu[bl]
                best_v = (1.0 - rho_star * best_e) if step_t >= 23 else V_ren_gpu[step_t + 1, bl]
                best_nb = b_s.clone()

                for m in masks_gpu[s_id]:
                    valid = (b_s & m) == 0
                    nb = b_s | m
                    nbl = nb.long()
                    is_full = (nb == FULL_BOARD)
                    e_val = torch.where(is_full, zero_t, E_gpu[nbl])
                    if step_t >= 23:
                        v_val = torch.where(is_full, win_t, 1.0 - rho_star * e_val)
                    else:
                        v_val = torch.where(is_full, win_t, V_ren_gpu[step_t + 1, nbl])

                    better = valid & ((v_val > best_v + 1e-4) | ((torch.abs(v_val - best_v) <= 1e-4) & (e_val < best_e)))
                    best_v = torch.where(better, v_val, best_v)
                    best_e = torch.where(better, e_val, best_e)
                    best_nb = torch.where(better, nb, best_nb)

                next_B[sel] = best_nb

            total_trash += (next_B == B).sum()
            boards[active_idx] = next_B
            finished = (next_B == FULL_BOARD)
            fin_idx = active_idx[finished]
            if fin_idx.shape[0] > 0:
                moves_done[fin_idx] = step_t + 1
                alive[fin_idx] = False

        if alive.any():
            moves_done[alive] = 120
        all_moves.append(moves_done.cpu().numpy())
        print(f"  Batch {b_idx+1}/{num_batches} ({(b_idx+1)*batch_size:,} oyun) tamamlandi ({time.perf_counter()-t_b:.1f}s)")

    torch.cuda.synchronize()
    total_trash = int(total_trash.item())
    elapsed = time.perf_counter() - t0
    moves = np.concatenate(all_moves)

    n = len(moves)
    gold_L = int((moves <= 10).sum())
    gold_M = int(((moves >= 11) & (moves <= 24)).sum())
    gold_S = int((moves >= 25).sum())
    win_25 = int((moves <= 25).sum())
    total_openings = gold_L * 3 + gold_M * 2 + gold_S * 1
    total_chests = int(moves.sum())

    print("\n" + "=" * 72)
    print(f"1,000,000 OYUN OTO-OYNATICI SONUCLARI ({elapsed:.2f} saniyede tamamlandi!)")
    print("=" * 72)
    print(f"  Toplam Oynanan Oyun         : {n:,}")
    print(f"  Toplam Harcanan Sandik      : {total_chests:,}")
    print(f"  Ortalama Hamle (E[T])       : {moves.mean():.4f} hamle  (Medyan: {np.median(moves):.1f})")
    print(f"  En Hizli / En Yavas Oyun    : {moves.min()} hamle / {moves.max()} hamle")
    print(f"  Ortalama Cop / Oyun         : {total_trash / n:.2f} tas")
    print("-" * 72)
    print(f"  Altin Sandik (B) [<=10]     : {gold_L:>9,} oyun  (%{gold_L/n*100:6.3f})")
    print(f"  Altin Sandik (O) [11-24]    : {gold_M:>9,} oyun  (%{gold_M/n*100:6.3f})")
    print(f"  Altin Sandik (K) [>=25]     : {gold_S:>9,} oyun  (%{gold_S/n*100:6.3f})")
    print(f"  <=25 Hamlede Bitirme        : {win_25:>9,} oyun  (%{win_25/n*100:6.3f})")
    print("-" * 72)
    print(f"  Tahta Basina Acilis (E[R])  : {total_openings / n:.5f}")
    print(f"  1.000 Sandik Basina Acilis  : {total_openings / total_chests * 1000:.3f} acilis")
    print("=" * 72)

    print("\n--- Hamle Dagilimi (6 .. 25+) ---")
    for m in range(6, 26):
        cnt = int((moves == m).sum())
        bar = "#" * int(cnt / n * 250)
        tag = " <-- Altin B siniri" if m == 10 else (" <-- Altin O siniri" if m == 24 else "")
        print(f"  {m:2d} hamle: {cnt:>8,} (%{cnt/n*100:5.2f}) {bar}{tag}")
    cnt_26p = int((moves >= 26).sum())
    print(f"  26+ hamle: {cnt_26p:>7,} (%{cnt_26p/n*100:5.2f})")


if __name__ == "__main__":
    simulate_gpu(total_games=1_000_000, batch_size=500_000)
