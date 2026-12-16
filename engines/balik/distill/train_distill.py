import os
import sys
import time
import json
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))
from engines.balik.shapes import BOARD_SIZE, NUM_SHAPES, rot180_bitmask_np
from engines.balik.dp_solver.solve_dp import (
    FULL_BOARD, QUANT_RANGES, dequantize_u16, build_placement_masks
)

DISTILL_DIR = os.path.dirname(os.path.abspath(__file__))
TABLEBASE_DIR = os.path.join(os.path.dirname(DISTILL_DIR), "dp_solver", "tablebase")


class ConvResBlock(nn.Module):
    def __init__(self, channels=44, groups=4):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.gn1 = nn.GroupNorm(groups, channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.gn2 = nn.GroupNorm(groups, channels)

    def forward(self, x):
        h = F.gelu(self.gn1(self.conv1(x)))
        h = self.gn2(self.conv2(h))
        return F.gelu(x + h)


class BalikValueNet(nn.Module):
    """
    v3 2D Conv ResNet (~655 KB FP32 ONNX) preserving exact v2 I/O contract:
      Input:  state (B, 25) = [24 board bits, min(step_t, 25) / 25.0]
      Output: values (B, 4) = [V_ev (1..3), V_ren, P_gold_L (0..1), E_min (0..inf)]
    """
    def __init__(self, channels=44, groups=4, num_blocks=4):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(groups, channels),
            nn.GELU(),
        )
        self.blocks = nn.ModuleList([ConvResBlock(channels, groups) for _ in range(num_blocks)])
        self.head_conv = nn.Conv2d(channels, 16, kernel_size=1)
        self.head_fc = nn.Sequential(
            nn.Linear(16 * 4 * 6, 64),
            nn.GELU(),
            nn.Linear(64, 4),
        )

    def forward(self, x):
        b = x.shape[0]
        board_2d = x[:, :24].reshape(b, 1, 4, 6)
        t_norm = x[:, 24:25].reshape(b, 1, 1, 1).expand(b, 1, 4, 6)
        gold_phase = torch.clamp((10.0 - t_norm * 25.0) / 10.0, 0.0, 1.0)
        inp = torch.cat([board_2d, t_norm, gold_phase], dim=1)

        h = self.stem(inp)
        for blk in self.blocks:
            h = blk(h)
        h = F.gelu(self.head_conv(h)).reshape(b, 384)
        raw = self.head_fc(h)

        ev = 1.0 + 2.0 * torch.sigmoid(raw[:, 0:1])
        ren = raw[:, 1:2]
        gold = torch.sigmoid(raw[:, 2:3])
        em = F.softplus(raw[:, 3:4]) * 10.0
        return torch.cat([ev, ren, gold, em], dim=1)


def load_v3_tablebase():
    E_u16 = np.load(os.path.join(TABLEBASE_DIR, "E_min_moves_u16.npy"), mmap_mode="r")
    P_u16 = np.load(os.path.join(TABLEBASE_DIR, "P_gold_L_k1_10_u16.npy"), mmap_mode="r")
    V_ev_u16 = np.load(os.path.join(TABLEBASE_DIR, "V_metin2_ev_t0_23_u16.npy"), mmap_mode="r")
    V_ren_u16 = np.load(os.path.join(TABLEBASE_DIR, "V_renewal_t0_23_u16.npy"), mmap_mode="r")
    with open(os.path.join(TABLEBASE_DIR, "dp_summary.json"), "r", encoding="utf-8") as f:
        summary = json.load(f)
    return E_u16, P_u16, V_ev_u16, V_ren_u16, summary


def sample_reachable_dataset(E_gpu, V_ren_gpu, rho_star, shape_masks, device="cuda", num_games=80000):
    """
    100% reachable trajectories from empty board (80,000 games, t = 0..26):
      - 50% optimal DP (V_renewal)
      - 30% human-mistake softmax (softmax(V_ren / 0.08))
      - 20% uniform random legal move
    Zero impossible random bitmasks!
    """
    print(f"GPU uzerinde {num_games:,} %100 ulasilabilir oyun simule ediliyor...")
    t0 = time.perf_counter()
    masks_gpu = [torch.tensor(m, dtype=torch.int32, device=device) for m in shape_masks]

    traj_boards = []
    traj_steps = []

    batch_size = 10000
    num_batches = num_games // batch_size

    for _ in range(num_batches):
        boards = torch.zeros(batch_size, dtype=torch.int32, device=device)
        alive = torch.ones(batch_size, dtype=torch.bool, device=device)

        for step_t in range(27):
            if not alive.any():
                break
            active_idx = torch.nonzero(alive, as_tuple=True)[0]
            B = boards[active_idx]
            n_a = B.shape[0]

            traj_boards.append(B.cpu().numpy().astype(np.uint32))
            traj_steps.append(np.full(n_a, min(step_t, 25), dtype=np.uint8))

            S = torch.randint(0, NUM_SHAPES, (n_a,), dtype=torch.int64, device=device)
            win_val = 3.0 if (step_t + 1) <= 10 else (2.0 if (step_t + 1) <= 24 else 1.0)
            next_B = B.clone()

            for s_id in range(NUM_SHAPES):
                sel = (S == s_id)
                if not sel.any():
                    continue
                b_s = B[sel]
                n_s = b_s.shape[0]
                masks_s = masks_gpu[s_id]
                n_m = len(masks_s)

                cand_boards = torch.empty((n_s, n_m + 1), dtype=torch.int32, device=device)
                cand_valid = torch.zeros((n_s, n_m + 1), dtype=torch.bool, device=device)
                cand_vals = torch.full((n_s, n_m + 1), -1e9, dtype=torch.float32, device=device)

                # Trash (index 0)
                cand_boards[:, 0] = b_s
                cand_valid[:, 0] = True
                if step_t >= 23:
                    cand_vals[:, 0] = 1.0 - rho_star * E_gpu[b_s.long()]
                else:
                    cand_vals[:, 0] = V_ren_gpu[step_t + 1, b_s.long()]

                for m_i in range(n_m):
                    m = masks_s[m_i]
                    valid = (b_s & m) == 0
                    nb = b_s | m
                    cand_boards[:, m_i + 1] = nb
                    cand_valid[:, m_i + 1] = valid
                    is_full = (nb == FULL_BOARD)
                    if step_t >= 23:
                        v = torch.where(is_full, torch.tensor(win_val, device=device), 1.0 - rho_star * E_gpu[nb.long()])
                    else:
                        v = torch.where(is_full, torch.tensor(win_val, device=device), V_ren_gpu[step_t + 1, nb.long()])
                    cand_vals[:, m_i + 1] = torch.where(valid, v, torch.tensor(-1e9, device=device))

                ar = torch.arange(n_s, device=device)
                # 50% optimal
                best_idx = cand_vals.argmax(dim=1)
                best_nb = cand_boards[ar, best_idx]

                # 30% softmax human-mistake (tau = 0.08)
                logits = (cand_vals - cand_vals.max(dim=1, keepdim=True)[0]) / 0.08
                logits = torch.where(cand_valid, logits, torch.tensor(-1e9, device=device))
                probs = F.softmax(logits, dim=1)
                soft_idx = torch.multinomial(probs, 1).squeeze(1)
                soft_nb = cand_boards[ar, soft_idx]

                # 20% uniform random legal
                rand_scores = torch.where(cand_valid, torch.rand((n_s, n_m + 1), device=device), torch.tensor(-1.0, device=device))
                rand_idx = rand_scores.argmax(dim=1)
                rand_nb = cand_boards[ar, rand_idx]

                u = torch.rand(n_s, device=device)
                chosen = torch.where(u < 0.50, best_nb, torch.where(u < 0.80, soft_nb, rand_nb))
                next_B[sel] = chosen

            boards[active_idx] = next_B
            alive[active_idx] = (next_B != FULL_BOARD)

    all_boards = np.concatenate(traj_boards)
    all_steps = np.concatenate(traj_steps)
    print(f"Dataset hazir (%100 ulasilabilir): {len(all_boards):,} ornek ({time.perf_counter() - t0:.2f}s)")
    return all_boards, all_steps


def encode_25_gpu(boards_i32, steps_u8, bit_shifts):
    bits = ((boards_i32.unsqueeze(1) >> bit_shifts) & 1).float()
    step_f = (steps_u8.float().unsqueeze(1) / 25.0).clamp(0.0, 1.0)
    return torch.cat([bits, step_f], dim=1)


def compute_listwise_kl_batch(model, b_in, s_in, masks_padded, masks_count, E_gpu, V_ren_gpu, V_ev_gpu, rho_star, bit_shifts, device, tau=0.02):
    """
    1-Ply Listwise KL-Divergence on a random shape per state in batch:
      - Evaluates all legal non-FULL_BOARD successor boards nb_a in one flat forward pass.
      - Computes KL(softmax(Z_exact / tau) || softmax(Z_pred / tau)) for V_ren (all) and V_ev (t < 23).
    """
    B = b_in.shape[0]
    shapes = torch.randint(0, NUM_SHAPES, (B,), device=device)
    max_m = masks_padded.shape[1]  # 24

    # Gather shape masks: (B, max_m)
    m_mat = masks_padded[shapes]  # (B, 24)
    m_cnt = masks_count[shapes].unsqueeze(1)  # (B, 1)
    idx_range = torch.arange(max_m, device=device).unsqueeze(0)
    in_shape = idx_range < m_cnt

    # Successor boards: col 0 = trash (b_in), cols 1..24 = b_in | m
    nb_place = b_in.unsqueeze(1) | m_mat  # (B, 24)
    valid_place = in_shape & ((b_in.unsqueeze(1) & m_mat) == 0) & (nb_place != FULL_BOARD)

    nb_all = torch.cat([b_in.unsqueeze(1), nb_place], dim=1)  # (B, 25)
    valid_all = torch.cat([torch.ones((B, 1), dtype=torch.bool, device=device), valid_place], dim=1)  # (B, 25)

    # Keep only states with >= 2 valid non-full candidates
    has_multi = valid_all.sum(dim=1) >= 2
    if not has_multi.any():
        z = torch.tensor(0.0, device=device)
        return z, z

    nb_all = nb_all[has_multi]
    valid_all = valid_all[has_multi]
    t_next = torch.clamp(s_in[has_multi].long() + 1, max=25)  # (Bm,)
    Bm = nb_all.shape[0]

    # Flatten valid candidates for 1 single forward pass
    flat_row, flat_col = torch.nonzero(valid_all, as_tuple=True)
    flat_b = nb_all[flat_row, flat_col]
    flat_t = t_next[flat_row]

    x_flat = encode_25_gpu(flat_b, flat_t.to(torch.uint8), bit_shifts)
    pred_flat = model(x_flat)  # (K, 4): [ev, ren, gold, em]

    # Build pred & exact score tensors (Bm, 25)
    is_late = flat_t >= 24
    pred_ren_flat = torch.where(is_late, 1.0 - rho_star * pred_flat[:, 3], pred_flat[:, 1])
    pred_ev_flat = pred_flat[:, 0]

    with torch.no_grad():
        t_clamped = torch.clamp(flat_t, max=23)
        em_exact = E_gpu[flat_b.long()]
        ren_exact_flat = torch.where(is_late, 1.0 - rho_star * em_exact, V_ren_gpu[t_clamped, flat_b.long()])
        ev_exact_flat = V_ev_gpu[t_clamped, flat_b.long()]

    NEG_INF = -1e4
    z_ren_pred = torch.full((Bm, 25), NEG_INF, dtype=pred_ren_flat.dtype, device=device)
    z_ren_exact = torch.full((Bm, 25), NEG_INF, dtype=torch.float32, device=device)
    z_ren_pred[flat_row, flat_col] = pred_ren_flat
    z_ren_exact[flat_row, flat_col] = ren_exact_flat

    p_ren = F.softmax(z_ren_exact / tau, dim=1)
    log_q_ren = F.log_softmax(z_ren_pred.float() / tau, dim=1)
    loss_kl_ren = F.kl_div(log_q_ren, p_ren, reduction="batchmean")

    # EV KL masked to t < 23 (i.e. t_next <= 23)
    early_mask = t_next <= 23
    if early_mask.any():
        z_ev_pred = torch.full((Bm, 25), NEG_INF, dtype=pred_ev_flat.dtype, device=device)
        z_ev_exact = torch.full((Bm, 25), NEG_INF, dtype=torch.float32, device=device)
        z_ev_pred[flat_row, flat_col] = pred_ev_flat
        z_ev_exact[flat_row, flat_col] = ev_exact_flat

        p_ev = F.softmax(z_ev_exact[early_mask] / tau, dim=1)
        log_q_ev = F.log_softmax(z_ev_pred[early_mask].float() / tau, dim=1)
        loss_kl_ev = F.kl_div(log_q_ev, p_ev, reduction="batchmean")
    else:
        loss_kl_ev = torch.tensor(0.0, device=device)

    return loss_kl_ren, loss_kl_ev


def run_benchmark_v3(onnx_path, E_u16, V_ev_u16, V_ren_u16, rho_star, shape_masks):
    import onnxruntime as ort
    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    bit_shifts_np = np.arange(BOARD_SIZE, dtype=np.uint32)[None, :]

    def eval_policy(name, choose_fn, sequences):
        moves_list, gold_L, win_25, total_openings = [], 0, 0, 0.0
        t0 = time.perf_counter()
        for seq in sequences:
            b = 0
            for t in range(60):
                b = choose_fn(b, int(seq[t]), t)
                if b == FULL_BOARD:
                    m = t + 1
                    moves_list.append(m)
                    if m <= 10:
                        gold_L += 1; total_openings += 3.0
                    elif m <= 24:
                        total_openings += 2.0
                    else:
                        total_openings += 1.0
                    if m <= 25:
                        win_25 += 1
                    break
            else:
                moves_list.append(60); total_openings += 1.0
        elapsed = time.perf_counter() - t0
        n = len(sequences)
        avg_m = float(np.mean(moves_list))
        avg_op = total_openings / n
        return {
            "name": name,
            "avg_moves": round(avg_m, 2),
            "gold_L_pct": round(gold_L / n * 100, 2),
            "win_25_pct": round(win_25 / n * 100, 2),
            "openings_per_board": round(avg_op, 4),
            "openings_per_1000_chests": round((avg_op / avg_m) * 1000.0, 2),
            "ms_per_move": round(elapsed / (n * avg_m) * 1000.0, 3),
        }

    def onnx_1ply_choose(b, s_id, t, mode="renewal", use_tta=True):
        cands = [b]
        for m in shape_masks[s_id]:
            if (b & m) == 0:
                nb = b | m
                if nb == FULL_BOARD:
                    return FULL_BOARD
                cands.append(nb)

        arr = np.array(cands, dtype=np.uint32)
        n_c = len(cands)
        if use_tta:
            arr_rot = rot180_bitmask_np(arr)
            arr_in = np.concatenate([arr, arr_rot], axis=0)
        else:
            arr_in = arr

        x = np.empty((len(arr_in), 25), dtype=np.float32)
        x[:, :24] = ((arr_in[:, None] >> bit_shifts_np) & 1).astype(np.float32)
        x[:, 24] = min(t + 1, 25) / 25.0
        vals = sess.run(None, {"state": x})[0]
        if use_tta:
            vals = 0.5 * (vals[:n_c] + vals[n_c:])

        if mode == "renewal":
            scores = (1.0 - rho_star * vals[:, 3]) if t >= 23 else vals[:, 1]
            tol = 1e-4
        else:
            scores = (-vals[:, 3]) if t >= 23 else vals[:, 0]
            tol = 0.005

        max_s = float(scores.max())
        near = np.flatnonzero(scores >= max_s - tol)
        best_i = int(near[np.argmin(vals[near, 3])])
        return cands[best_i]

    def dp_choose(b, s_id, t, mode="renewal"):
        cands = [b]
        for m in shape_masks[s_id]:
            if (b & m) == 0:
                nb = b | m
                if nb == FULL_BOARD:
                    return FULL_BOARD
                cands.append(nb)
        arr = np.array(cands, dtype=np.uint32)
        ems = dequantize_u16(E_u16[arr], *QUANT_RANGES["E_min_moves"])
        if mode == "renewal":
            scores = (1.0 - rho_star * ems) if t >= 23 else dequantize_u16(V_ren_u16[t + 1, arr], *QUANT_RANGES["V_renewal"])
        else:
            scores = (-ems) if t >= 23 else dequantize_u16(V_ev_u16[t + 1, arr], *QUANT_RANGES["V_metin2_ev"])
        max_s = float(scores.max())
        near = np.flatnonzero(scores >= max_s - 1e-4)
        best_i = int(near[np.argmin(ems[near])])
        return cands[best_i]

    rng = np.random.default_rng(42)
    sequences = rng.integers(0, NUM_SHAPES, size=(2000, 60), dtype=np.int32)

    results = [
        eval_policy("Exact DP v3 (uint16) — Farm (R-rho*t)", lambda b, s, t: dp_choose(b, s, t, "renewal"), sequences),
        eval_policy("ONNX v3 ConvResNet (TTA=True) — Farm", lambda b, s, t: onnx_1ply_choose(b, s, t, "renewal", True), sequences),
        eval_policy("ONNX v3 ConvResNet (TTA=False) — Farm", lambda b, s, t: onnx_1ply_choose(b, s, t, "renewal", False), sequences),
        eval_policy("ONNX v3 ConvResNet (TTA=True) — EV", lambda b, s, t: onnx_1ply_choose(b, s, t, "ev", True), sequences),
    ]

    print(f"\n{'Strateji (2000 Oyun, Seed=42)':42s} | {'Hamle':>6s} | {'AltinB':>7s} | {'<=25%':>6s} | {'Ac/1000S':>8s} | {'ms/hamle':>8s}")
    print("-" * 94)
    for r in results:
        print(f"{r['name']:42s} | {r['avg_moves']:6.2f} | {r['gold_L_pct']:6.2f}% | {r['win_25_pct']:5.2f}% | {r['openings_per_1000_chests']:8.2f} | {r['ms_per_move']:8.3f}")

    artifacts_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(DISTILL_DIR))), "artifacts", "balik")
    os.makedirs(artifacts_dir, exist_ok=True)
    with open(os.path.join(artifacts_dir, "distill_v3_report.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    return results


def main(seed: int = 42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Distillation v3 (2D Conv ResNet + 1-Ply Listwise KL + 180-deg) | Device: {device} | Seed: {seed}")

    E_u16, P_u16, V_ev_u16, V_ren_u16, summary = load_v3_tablebase()
    rho_star = summary["renewal_policy"]["rho_star"]
    shape_masks, _, _ = build_placement_masks("cpu", include_deluxe=False)

    # Keep tables on GPU (E: 64MB, V_ren: 1.5GB, V_ev: 1.5GB = ~3.1GB VRAM on 8GB RTX 4060)
    E_gpu = torch.from_numpy(dequantize_u16(np.array(E_u16), *QUANT_RANGES["E_min_moves"])).to(device)
    V_ren_gpu = torch.from_numpy(dequantize_u16(np.array(V_ren_u16), *QUANT_RANGES["V_renewal"])).to(device)
    V_ev_gpu = torch.from_numpy(dequantize_u16(np.array(V_ev_u16), *QUANT_RANGES["V_metin2_ev"])).to(device)

    boards_np, steps_np = sample_reachable_dataset(E_gpu, V_ren_gpu, rho_star, shape_masks, device=device, num_games=80000)

    # Exact targets for pointwise loss
    E_vals = dequantize_u16(E_u16[boards_np], *QUANT_RANGES["E_min_moves"])
    ev_vals = np.ones(len(boards_np), dtype=np.float32)
    ren_vals = 1.0 - rho_star * E_vals
    gold_vals = np.zeros(len(boards_np), dtype=np.float32)
    for t in range(24):
        m = (steps_np == t)
        if m.any():
            b_t = boards_np[m]
            ev_vals[m] = dequantize_u16(V_ev_u16[t, b_t], *QUANT_RANGES["V_metin2_ev"])
            ren_vals[m] = dequantize_u16(V_ren_u16[t, b_t], *QUANT_RANGES["V_renewal"])
            if t < 10:
                gold_vals[m] = dequantize_u16(P_u16[9 - t, b_t], *QUANT_RANGES["P_gold_L"])

    boards_rot_np = rot180_bitmask_np(boards_np)
    N = len(boards_np)
    perm = torch.randperm(N)
    split = int(N * 0.97)
    tr_idx, va_idx = perm[:split].to(device), perm[split:].to(device)

    boards_g = torch.from_numpy(boards_np.astype(np.int32)).to(device)
    boards_rot_g = torch.from_numpy(boards_rot_np.astype(np.int32)).to(device)
    steps_g = torch.from_numpy(steps_np).to(device)
    targets_g = torch.from_numpy(np.stack([ev_vals, ren_vals, gold_vals, E_vals], axis=1)).to(device)

    # Padded shape masks for fast vectorized GPU Listwise KL
    max_m = max(len(m) for m in shape_masks)
    masks_padded = torch.zeros((NUM_SHAPES, max_m), dtype=torch.int32, device=device)
    masks_count = torch.zeros((NUM_SHAPES,), dtype=torch.int32, device=device)
    for s_id, m_list in enumerate(shape_masks):
        masks_padded[s_id, :len(m_list)] = torch.tensor(m_list, dtype=torch.int32, device=device)
        masks_count[s_id] = len(m_list)

    model = BalikValueNet(channels=44, groups=4, num_blocks=4).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model: BalikValueNet v3 (2D Conv ResNet) | Parametre: {n_params:,} (~{n_params * 4 / 1024:.1f} KB FP32)")

    optimizer = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-4)
    epochs = 22
    batch_size = 512
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    bit_shifts = torch.arange(BOARD_SIZE, dtype=torch.int32, device=device).unsqueeze(0)
    use_amp = torch.cuda.is_available()
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    t_tr = time.perf_counter()
    for ep in range(1, epochs + 1):
        model.train()
        # Subsample 250K states per epoch (fresh random shuffle of full 1.3M+ reachable dataset) for fast convergence
        shuf = tr_idx[torch.randperm(len(tr_idx), device=device)[:250_000]]
        tot_loss = tot_kl = 0.0
        nb = 0

        for start in range(0, len(shuf), batch_size):
            idx = shuf[start:start + batch_size]
            flip = torch.rand(len(idx), device=device) < 0.5
            b_in = torch.where(flip, boards_rot_g[idx], boards_g[idx])
            s_in = steps_g[idx]
            y = targets_g[idx]

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
                x = encode_25_gpu(b_in, s_in, bit_shifts)
                pred = model(x)
                loss_pt = (
                    2.0 * F.smooth_l1_loss(pred[:, 0], y[:, 0], beta=0.02) +
                    2.5 * F.smooth_l1_loss(pred[:, 1], y[:, 1], beta=0.02) +
                    1.5 * F.smooth_l1_loss(pred[:, 2], y[:, 2], beta=0.02) +
                    0.10 * F.smooth_l1_loss(pred[:, 3], y[:, 3], beta=0.02)
                )
                # 1-Ply Listwise KL on 128 states per batch for speed + strong ranking supervision
                kl_ren, kl_ev = compute_listwise_kl_batch(
                    model, b_in[:128], s_in[:128], masks_padded, masks_count,
                    E_gpu, V_ren_gpu, V_ev_gpu, rho_star, bit_shifts, device, tau=0.02
                )
                loss = loss_pt + 0.5 * kl_ren + 0.3 * kl_ev

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(optimizer)
            scaler.update()

            tot_loss += loss.item()
            tot_kl += kl_ren.item()
            nb += 1

        scheduler.step()

        if ep in (1, 5, 10, 15, epochs):
            model.eval()
            with torch.no_grad():
                ev_mae = ren_mae = gold_mae = em_mae = 0.0
                for start in range(0, len(va_idx), 2048):
                    idx = va_idx[start:start + 2048]
                    x = encode_25_gpu(boards_g[idx], steps_g[idx], bit_shifts)
                    pred = model(x)
                    y = targets_g[idx]
                    ev_mae += (pred[:, 0] - y[:, 0]).abs().sum().item()
                    ren_mae += (pred[:, 1] - y[:, 1]).abs().sum().item()
                    gold_mae += (pred[:, 2] - y[:, 2]).abs().sum().item()
                    em_mae += (pred[:, 3] - y[:, 3]).abs().sum().item()
                nv = len(va_idx)
            print(f"  Epoch {ep:2d}/{epochs} | Loss: {tot_loss/nb:.4f} (KL_ren: {tot_kl/nb:.4f}) | EV MAE: {ev_mae/nv:.4f} | Ren MAE: {ren_mae/nv:.4f} | Gold MAE: {gold_mae/nv*100:.2f}% | EM MAE: {em_mae/nv:.2f}")

    print(f"Egitim tamamlandi: {time.perf_counter() - t_tr:.1f} saniye!")

    artifacts_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(DISTILL_DIR))), "artifacts", "balik")
    os.makedirs(artifacts_dir, exist_ok=True)
    pt_path = os.path.join(artifacts_dir, "stockfish_v3_conv.pth")
    torch.save(model.state_dict(), pt_path)

    model.eval().cpu()
    onnx_path = os.path.join(artifacts_dir, "stockfish_v3_conv.onnx")
    dummy_x = torch.zeros(1, 25, dtype=torch.float32)
    torch.onnx.export(
        model, dummy_x, onnx_path,
        input_names=["state"], output_names=["values"],
        dynamic_axes={"state": {0: "batch"}, "values": {0: "batch"}},
        opset_version=17,
    )
    kb = os.path.getsize(onnx_path) / 1024
    print(f"ONNX v3 kaydedildi: {onnx_path} ({kb:.1f} KB)")

    del E_gpu, V_ren_gpu, V_ev_gpu
    torch.cuda.empty_cache()

    run_benchmark_v3(onnx_path, E_u16, V_ev_u16, V_ren_u16, rho_star, shape_masks)


if __name__ == "__main__":
    main()
