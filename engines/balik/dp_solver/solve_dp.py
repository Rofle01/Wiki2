import os
import sys
import time
import json
import numpy as np
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))
from engines.balik.shapes import (
    SHAPES_DEFS, ALL_SHAPES_DEFS, SHAPE_NAMES,
    BOARD_ROWS, BOARD_COLS, BOARD_SIZE, NUM_SHAPES, DELUXE_SHAPE_ID
)

N_STATES = 1 << BOARD_SIZE          # 16,777,216
FULL_BOARD = N_STATES - 1           # 16,777,215

# Linear uint16 quantization ranges (64x more precise than fp16 in same 2 bytes)
QUANT_RANGES = {
    "E_min_moves": (0.0, 150.0),
    "E_deluxe": (0.0, 150.0),
    "P_gold_L": (0.0, 1.0),
    "V_metin2_ev": (1.0, 3.0),
    "V_renewal": (-20.0, 3.0),
    "V_renewal_deluxe": (-20.0, 3.0),
}


def quantize_u16(arr_f32: np.ndarray, vmin: float, vmax: float, name: str = "") -> np.ndarray:
    arr_min = float(arr_f32.min())
    arr_max = float(arr_f32.max())
    if arr_min < vmin - 1e-3 or arr_max > vmax + 1e-3:
        raise ValueError(
            f"uint16 quantize overflow for '{name}': data=[{arr_min:.5f}, {arr_max:.5f}] "
            f"outside [{vmin}, {vmax}]"
        )
    scaled = np.clip((arr_f32 - vmin) / (vmax - vmin), 0.0, 1.0)
    return np.rint(scaled * 65535.0).astype(np.uint16)


def dequantize_u16(arr_u16, vmin: float, vmax: float):
    return vmin + (arr_u16.astype(np.float32) * ((vmax - vmin) / 65535.0))


def build_placement_masks(device, include_deluxe=False):
    defs = ALL_SHAPES_DEFS if include_deluxe else SHAPES_DEFS
    n_s = len(defs)
    shape_masks = [[] for _ in range(n_s)]
    shape_anchors = [[] for _ in range(n_s)]
    for s_id, shape in enumerate(defs):
        for r in range(BOARD_ROWS):
            for c in range(BOARD_COLS):
                valid = True
                mask = 0
                for dr, dc in shape:
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < BOARD_ROWS and 0 <= nc < BOARD_COLS:
                        mask |= (1 << (nr * BOARD_COLS + nc))
                    else:
                        valid = False
                        break
                if valid:
                    shape_masks[s_id].append(mask)
                    shape_anchors[s_id].append(r * BOARD_COLS + c)

    masks_tensors = [torch.tensor(m, dtype=torch.int32, device=device) for m in shape_masks]
    return shape_masks, shape_anchors, masks_tensors


def compute_popcounts_cpu():
    lut = np.array([bin(i).count("1") for i in range(1 << 12)], dtype=np.uint8)
    idx = np.arange(N_STATES, dtype=np.uint32)
    return lut[idx & 0xFFF] + lut[idx >> 12]


def solve_min_expected_moves(masks_tensors, device, popcounts):
    """Exact closed-form DAG solver for minimum expected moves E(b)."""
    print("\n" + "=" * 70)
    print("1. EXACT MINIMUM EXPECTED MOVES (Closed-Form DAG DP)")
    print("=" * 70)
    t0 = time.perf_counter()
    E = torch.zeros(N_STATES, dtype=torch.float32, device=device)
    INF = 1e6

    for pc in range(BOARD_SIZE - 1, -1, -1):
        states_np = np.flatnonzero(popcounts == pc).astype(np.int32)
        num_s = len(states_np)
        if num_s == 0:
            continue
        chunk_size = 1024 * 1024
        for start in range(0, num_s, chunk_size):
            end = min(start + chunk_size, num_s)
            B = torch.from_numpy(states_np[start:end]).to(device=device, dtype=torch.int32)
            n_b = B.shape[0]
            costs = torch.full((n_b, NUM_SHAPES), INF, dtype=torch.float32, device=device)
            for s_idx in range(NUM_SHAPES):
                best_c = torch.full((n_b,), INF, dtype=torch.float32, device=device)
                for m in masks_tensors[s_idx]:
                    valid = (B & m) == 0
                    val = E[(B | m).long()]
                    best_c = torch.where(valid & (val < best_c), val, best_c)
                costs[:, s_idx] = best_c

            sorted_c, _ = torch.sort(costs, dim=1)
            cumsum_c = torch.cumsum(sorted_c, dim=1)
            r_vals = torch.arange(1, NUM_SHAPES + 1, dtype=torch.float32, device=device).view(1, NUM_SHAPES)
            best_E, _ = torch.min((float(NUM_SHAPES) + cumsum_c) / r_vals, dim=1)
            E[B.long()] = best_E

    if device.type == "cuda":
        torch.cuda.synchronize()
    print(f"Tamamlandi: {time.perf_counter() - t0:.2f}s | E(0) = {E[0].item():.5f} | max E = {E.max().item():.2f}")
    return E


def solve_deluxe_min_moves(E_d0_gpu, masks_all_tensors, device, popcounts):
    """Exact closed-form DAG solver for E_deluxe(b) when player holds 1 Deluxe 2x3 piece."""
    print("\n" + "=" * 70)
    print("2. EXACT DELUXE (d=1) MINIMUM EXPECTED MOVES")
    print("=" * 70)
    t0 = time.perf_counter()
    E_d1 = torch.zeros(N_STATES, dtype=torch.float32, device=device)
    INF = 1e6
    deluxe_masks = masks_all_tensors[DELUXE_SHAPE_ID]

    for pc in range(BOARD_SIZE - 1, -1, -1):
        states_np = np.flatnonzero(popcounts == pc).astype(np.int32)
        num_s = len(states_np)
        if num_s == 0:
            continue
        chunk_size = 1024 * 1024
        for start in range(0, num_s, chunk_size):
            end = min(start + chunk_size, num_s)
            B = torch.from_numpy(states_np[start:end]).to(device=device, dtype=torch.int32)
            n_b = B.shape[0]

            # Option A: Use Deluxe 2x3 now -> 1 + E_d0[b | m]
            use_now = torch.full((n_b,), INF, dtype=torch.float32, device=device)
            for m in deluxe_masks:
                valid = (B & m) == 0
                val = 1.0 + E_d0_gpu[(B | m).long()]
                use_now = torch.where(valid & (val < use_now), val, use_now)

            # Option B: Save Deluxe and draw normal piece -> closed-form DAG on E_d1
            costs = torch.full((n_b, NUM_SHAPES), INF, dtype=torch.float32, device=device)
            for s_idx in range(NUM_SHAPES):
                best_c = torch.full((n_b,), INF, dtype=torch.float32, device=device)
                for m in masks_all_tensors[s_idx]:
                    valid = (B & m) == 0
                    val = E_d1[(B | m).long()]
                    best_c = torch.where(valid & (val < best_c), val, best_c)
                costs[:, s_idx] = best_c

            sorted_c, _ = torch.sort(costs, dim=1)
            cumsum_c = torch.cumsum(sorted_c, dim=1)
            r_vals = torch.arange(1, NUM_SHAPES + 1, dtype=torch.float32, device=device).view(1, NUM_SHAPES)
            save_normal, _ = torch.min((float(NUM_SHAPES) + cumsum_c) / r_vals, dim=1)

            E_d1[B.long()] = torch.minimum(use_now, save_normal)

    if device.type == "cuda":
        torch.cuda.synchronize()
    print(f"Tamamlandi: {time.perf_counter() - t0:.2f}s | E_deluxe(0) = {E_d1[0].item():.5f} hamle (Kazanc: -{E_d0_gpu[0].item() - E_d1[0].item():.3f} hamle)")
    return E_d1


def solve_gold_L_probs(masks_tensors, device, max_k=10):
    """Exact backward induction for P(k, b) = max prob of finishing within k moves (k=1..10)."""
    print("\n" + "=" * 70)
    print(f"3. EXACT GOLD CHEST L PROBABILITIES (k = 1..{max_k})")
    print("=" * 70)
    t0 = time.perf_counter()
    chunk_size = 1024 * 1024
    num_chunks = N_STATES // chunk_size

    P_prev = torch.zeros(N_STATES, dtype=torch.float32, device=device)
    P_prev[FULL_BOARD] = 1.0
    tables_u16 = []
    vmin, vmax = QUANT_RANGES["P_gold_L"]

    for k in range(1, max_k + 1):
        P_curr = torch.zeros(N_STATES, dtype=torch.float32, device=device)
        for c_idx in range(num_chunks):
            start = c_idx * chunk_size
            end = start + chunk_size
            B = torch.arange(start, end, dtype=torch.int32, device=device)
            P_step = torch.zeros(chunk_size, dtype=torch.float32, device=device)
            val_trash = P_prev[B.long()]
            for s_idx in range(NUM_SHAPES):
                best_s = val_trash.clone()
                for m in masks_tensors[s_idx]:
                    valid = (B & m) == 0
                    val = P_prev[(B | m).long()]
                    best_s = torch.where(valid & (val > best_s), val, best_s)
                P_step += best_s * (1.0 / NUM_SHAPES)
            P_curr[start:end] = P_step
        P_curr[FULL_BOARD] = 1.0
        if device.type == "cuda":
            torch.cuda.synchronize()
        tables_u16.append(quantize_u16(P_curr.cpu().numpy(), vmin, vmax, f"P_gold_L_k{k}"))
        P_prev = P_curr

    print(f"Tamamlandi: {time.perf_counter() - t0:.2f}s | P_gold_L(10, 0) = {P_prev[0].item()*100:.3f}%")
    return float(P_prev[0].item()), np.stack(tables_u16, axis=0)


def _backward_policy_and_analytics(rho, E_gpu, masks_tensors, device, is_ev_mode=False, save_u16=False, quant_name="V_renewal"):
    """
    Single backward induction pass (t = 23 -> 0) that computes:
      - Optimal value function V(t, b) (either V_ev when is_ev_mode=True or V_rho when False)
      - Exact analytical E[R] and E[T] of the induced greedy policy (with E_min tie-breaking)!
    """
    chunk_size = 1024 * 1024
    num_chunks = N_STATES // chunk_size

    if is_ev_mode:
        V_next = torch.ones(N_STATES, dtype=torch.float32, device=device)
        step_cost = 0.0
    else:
        V_next = 1.0 - rho * E_gpu
        step_cost = rho

    R_next = torch.ones(N_STATES, dtype=torch.float32, device=device)
    T_next = E_gpu.clone()

    tables_u16 = [None] * 24 if save_u16 else None
    vmin, vmax = QUANT_RANGES[quant_name]

    for t in range(23, -1, -1):
        win_reward = 3.0 if (t + 1) <= 10 else 2.0
        V_next_win = V_next.clone()
        V_next_win[FULL_BOARD] = win_reward
        R_next_win = R_next.clone()
        R_next_win[FULL_BOARD] = win_reward
        T_next_win = T_next.clone()
        T_next_win[FULL_BOARD] = 0.0

        V_curr = torch.zeros(N_STATES, dtype=torch.float32, device=device)
        R_curr = torch.zeros(N_STATES, dtype=torch.float32, device=device)
        T_curr = torch.zeros(N_STATES, dtype=torch.float32, device=device)

        for c_idx in range(num_chunks):
            start = c_idx * chunk_size
            end = start + chunk_size
            B = torch.arange(start, end, dtype=torch.int32, device=device)
            Bl = B.long()

            V_step = torch.zeros(chunk_size, dtype=torch.float32, device=device)
            R_step = torch.zeros(chunk_size, dtype=torch.float32, device=device)
            T_step = torch.zeros(chunk_size, dtype=torch.float32, device=device)

            v_trash = V_next_win[Bl]
            r_trash = R_next_win[Bl]
            t_trash = T_next_win[Bl]
            e_trash = E_gpu[Bl]

            for s_idx in range(NUM_SHAPES):
                best_v = v_trash.clone()
                best_r = r_trash.clone()
                best_t = t_trash.clone()
                best_e = e_trash.clone()

                for m in masks_tensors[s_idx]:
                    valid = (B & m) == 0
                    nb = (B | m).long()
                    val = V_next_win[nb]
                    em = E_gpu[nb]
                    # Exact float32 tie-break with E_min
                    better = valid & ((val > best_v + 1e-6) | ((torch.abs(val - best_v) <= 1e-6) & (em < best_e)))
                    best_v = torch.where(better, val, best_v)
                    best_r = torch.where(better, R_next_win[nb], best_r)
                    best_t = torch.where(better, T_next_win[nb], best_t)
                    best_e = torch.where(better, em, best_e)

                V_step += best_v * (1.0 / NUM_SHAPES)
                R_step += best_r * (1.0 / NUM_SHAPES)
                T_step += (1.0 + best_t) * (1.0 / NUM_SHAPES)

            V_curr[start:end] = V_step - step_cost
            R_curr[start:end] = R_step
            T_curr[start:end] = T_step

        if device.type == "cuda":
            torch.cuda.synchronize()
        if save_u16:
            tables_u16[t] = quantize_u16(V_curr.cpu().numpy(), vmin, vmax, f"{quant_name}_t{t}")
        V_next, R_next, T_next = V_curr, R_curr, T_curr

    return (
        float(V_next[0].item()),
        float(R_next[0].item()),
        float(T_next[0].item()),
        np.stack(tables_u16, axis=0) if save_u16 else None,
    )


def solve_true_dinkelbach(E_gpu, ev0, masks_tensors, device):
    """
    True Dinkelbach iteration (no hardcoded bracket):
      rho_0 = V_EV(0,0) / E_min(0)
      rho_{k+1} = E[R(pi_k)] / E[T(pi_k)]  until |rho_{k+1} - rho_k| < 1e-7
    """
    print("\n" + "=" * 70)
    print("5. TRUE DINKELBACH RENEWAL-REWARD SOLVER (Exact Analytical E[R]/E[T])")
    print("=" * 70)
    t0 = time.perf_counter()
    rho = ev0 / float(E_gpu[0].item())
    print(f"  Baslangic tahmini rho_0 = {rho:.6f}")

    for it in range(1, 8):
        v0, er, et, _ = _backward_policy_and_analytics(rho, E_gpu, masks_tensors, device, is_ev_mode=False, save_u16=False)
        rho_next = er / et
        diff = abs(rho_next - rho)
        print(f"  Iter {it}: rho={rho:.7f} -> V(0,0)={v0:+.7f} | E[R]={er:.5f}, E[T]={et:.5f} -> rho_next={rho_next:.7f} (|d|={diff:.2e})")
        rho = rho_next
        if diff < 1e-7:
            break

    # Final pass saving uint16 V_renewal tables
    v0, er, et, ren_u16 = _backward_policy_and_analytics(rho, E_gpu, masks_tensors, device, is_ev_mode=False, save_u16=True, quant_name="V_renewal")
    print(f"Tamamlandi: {time.perf_counter() - t0:.2f}s | rho* = {rho:.7f} | E[R]={er:.5f}, E[T]={et:.5f} -> {rho*1000:.2f} acilis/1000 sandik")
    return rho, er, et, ren_u16


def solve_deluxe_renewal_timing(V_ren_d0_u16, E_deluxe_gpu, rho_star, masks_all_tensors, device, v_d0_t24_gpu=None):
    """
    Exact d=1 Deluxe stock timing layer:
      V_ren_d1[t, b] = max(use_now(t, b), save_normal(t, b))
    Boundary at t=24: V_ren_d1[24, b] = 1.0 - rho* * E_deluxe[b].
    """
    print("\n" + "=" * 70)
    print("6. EXACT d=1 DELUXE TIMING LAYER (SIMDI BAS vs SAKLA)")
    print("=" * 70)
    t0 = time.perf_counter()
    chunk_size = 1024 * 1024
    num_chunks = N_STATES // chunk_size
    deluxe_masks = masks_all_tensors[DELUXE_SHAPE_ID]
    boundary_d0 = v_d0_t24_gpu if v_d0_t24_gpu is not None else V_d0_t24_gpu
    if boundary_d0 is None:
        raise ValueError("v_d0_t24_gpu must be provided (1.0 - rho_star * E_d0_gpu).")

    V_d1_next = 1.0 - rho_star * E_deluxe_gpu
    tables_u16 = [None] * 24
    vmin_d0, vmax_d0 = QUANT_RANGES["V_renewal"]
    vmin_d1, vmax_d1 = QUANT_RANGES["V_renewal_deluxe"]

    for t in range(23, -1, -1):
        win_reward = 3.0 if (t + 1) <= 10 else 2.0

        # Load V_ren_d0[t+1] on GPU (at t=23, t+1=24 is boundary 1 - rho* * E_d0, wait: pass E_d0? Better: load d0!)
        if t == 23:
            # At t=23, using Deluxe on non-full board lands at t=24 with d=0
            V_d0_next_win = boundary_d0.clone()
        else:
            V_d0_next_win = torch.from_numpy(dequantize_u16(V_ren_d0_u16[t + 1], vmin_d0, vmax_d0)).to(device)
        V_d0_next_win[FULL_BOARD] = win_reward

        V_d1_next_win = V_d1_next.clone()
        V_d1_next_win[FULL_BOARD] = win_reward

        V_d1_curr = torch.zeros(N_STATES, dtype=torch.float32, device=device)

        for c_idx in range(num_chunks):
            start = c_idx * chunk_size
            end = start + chunk_size
            B = torch.arange(start, end, dtype=torch.int32, device=device)
            Bl = B.long()

            # Option A: Use Deluxe now
            use_now = torch.full((chunk_size,), -1e9, dtype=torch.float32, device=device)
            for m in deluxe_masks:
                valid = (B & m) == 0
                val = V_d0_next_win[(B | m).long()]
                use_now = torch.where(valid & (val > use_now), val, use_now)
            use_now = use_now - rho_star

            # Option B: Save Deluxe & draw normal shape
            save_step = torch.zeros(chunk_size, dtype=torch.float32, device=device)
            v_trash = V_d1_next_win[Bl]
            for s_idx in range(NUM_SHAPES):
                best_s = v_trash.clone()
                for m in masks_all_tensors[s_idx]:
                    valid = (B & m) == 0
                    val = V_d1_next_win[(B | m).long()]
                    best_s = torch.where(valid & (val > best_s), val, best_s)
                save_step += best_s * (1.0 / NUM_SHAPES)
            save_normal = save_step - rho_star

            V_d1_curr[start:end] = torch.maximum(use_now, save_normal)

        if device.type == "cuda":
            torch.cuda.synchronize()
        tables_u16[t] = quantize_u16(V_d1_curr.cpu().numpy(), vmin_d1, vmax_d1, f"V_ren_d1_t{t}")
        V_d1_next = V_d1_curr

    d1_val0 = float(V_d1_next[0].item())
    print(f"Tamamlandi: {time.perf_counter() - t0:.2f}s | Bos tahtada 1 Deluxe'un net degeri V_d1(0,0) = {d1_val0:+.5f} acilis")
    return d1_val0, np.stack(tables_u16, axis=0)


V_d0_t24_gpu = None


def main():
    global V_d0_t24_gpu
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Exact GPU DP v3 (True Dinkelbach + d=1 Deluxe + uint16) | Device: {device}")
    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tablebase")
    os.makedirs(out_dir, exist_ok=True)

    _, _, masks_all_tensors = build_placement_masks(device, include_deluxe=True)
    masks_std_tensors = masks_all_tensors[:NUM_SHAPES]
    popcounts = compute_popcounts_cpu()

    # 1. Min Expected Moves (d=0)
    E_gpu = solve_min_expected_moves(masks_std_tensors, device, popcounts)
    e0 = float(E_gpu[0].item())
    np.save(os.path.join(out_dir, "E_min_moves_u16.npy"), quantize_u16(E_gpu.cpu().numpy(), *QUANT_RANGES["E_min_moves"], "E_min_moves"))

    # 2. Min Expected Moves (d=1 Deluxe)
    E_deluxe_gpu = solve_deluxe_min_moves(E_gpu, masks_all_tensors, device, popcounts)
    e_del0 = float(E_deluxe_gpu[0].item())
    np.save(os.path.join(out_dir, "E_deluxe_u16.npy"), quantize_u16(E_deluxe_gpu.cpu().numpy(), *QUANT_RANGES["E_deluxe"], "E_deluxe"))

    # 3. Gold Chest L probs (k=1..10)
    gold10, gold_u16 = solve_gold_L_probs(masks_std_tensors, device, max_k=10)
    np.save(os.path.join(out_dir, "P_gold_L_k1_10_u16.npy"), gold_u16)
    del gold_u16

    # 4. Per-Board EV + exact analytical E[R] and E[T]
    print("\n" + "=" * 70)
    print("4. EXACT METIN2 PER-BOARD EV SOLVER + ANALYTICAL E[R], E[T]")
    print("=" * 70)
    t_ev = time.perf_counter()
    ev0, ev_er, ev_et, ev_u16 = _backward_policy_and_analytics(0.0, E_gpu, masks_std_tensors, device, is_ev_mode=True, save_u16=True, quant_name="V_metin2_ev")
    print(f"Tamamlandi: {time.perf_counter() - t_ev:.2f}s | V_EV(0,0)={ev0:.5f} | E[R]={ev_er:.5f}, E[T]={ev_et:.5f} -> {ev_er/ev_et*1000:.2f} acilis/1000 sandik")
    np.save(os.path.join(out_dir, "V_metin2_ev_t0_23_u16.npy"), ev_u16)
    del ev_u16

    # 5. True Dinkelbach Renewal-Reward
    rho_star, ren_er, ren_et, ren_u16 = solve_true_dinkelbach(E_gpu, ev0, masks_std_tensors, device)
    np.save(os.path.join(out_dir, "V_renewal_t0_23_u16.npy"), ren_u16)

    # 6. Exact d=1 Deluxe Timing Layer
    V_d0_t24_gpu = 1.0 - rho_star * E_gpu
    d1_val0, d1_u16 = solve_deluxe_renewal_timing(
        ren_u16, E_deluxe_gpu, rho_star, masks_all_tensors, device, v_d0_t24_gpu=V_d0_t24_gpu
    )
    np.save(os.path.join(out_dir, "V_renewal_deluxe_t0_23_u16.npy"), d1_u16)
    del ren_u16, d1_u16, E_gpu, E_deluxe_gpu, V_d0_t24_gpu
    if device.type == "cuda":
        torch.cuda.empty_cache()

    summary = {
        "version": "v3_dinkelbach_deluxe",
        "min_expected_moves_empty": round(e0, 5),
        "deluxe_d1_min_expected_moves_empty": round(e_del0, 5),
        "gold_L_max_prob_pct": round(gold10 * 100, 4),
        "renewal_policy": {
            "rho_star": round(rho_star, 7),
            "exact_E_R": round(ren_er, 5),
            "exact_E_T": round(ren_et, 5),
            "exact_openings_per_1000_chests": round(rho_star * 1000, 3),
        },
        "ev_policy": {
            "exact_E_R": round(ev_er, 5),
            "exact_E_T": round(ev_et, 5),
            "exact_openings_per_1000_chests": round((ev_er / ev_et) * 1000, 3),
        },
        "deluxe_d1_value_empty": round(d1_val0, 5),
        "quant_ranges": QUANT_RANGES,
    }
    with open(os.path.join(out_dir, "dp_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 70)
    print(f"v3 TABLEBASE TAMAMLANDI: {out_dir}")
    print("=" * 70)


if __name__ == "__main__":
    main()
