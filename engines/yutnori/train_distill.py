"""Distill Exact Bellman MDP value tables into a compact FP32 ONNX Value Network."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Tuple

import numpy as np
import onnx
import torch
import torch.nn as nn
import torch.nn.functional as F

from .benchmark import (
    _backdo_ambush_menu,
    _extract_policy_tables,
    _furthest_piece_action,
    _heuristic_basic_menu,
    _sample_from_cdf,
)
from .model import FEATURE_DIM, YutnoriValueNet, encode_states_batch
from .pc_ai import choose_pc_action
from .rules import (
    EXTRA_ROLLS,
    NUM_ROLLS,
    ROLL_MO,
    ROLL_NAMES,
    get_legal_actions,
    get_pc_probs,
    get_player_probs,
    player_starts_opening,
)
from .solver import INIT_SCORE_BUCKET, MAX_THROWS, NUM_SCORE_BUCKETS, YutnoriSolver

DISTILL_GAMES = 150_000
TRAIN_SEED = 777777


def collect_reachable_dataset(
    solver: YutnoriSolver,
    num_games: int = DISTILL_GAMES,
    seed: int = TRAIN_SEED,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Collect deduplicated reachable (t, s, b) states with sqrt(visit_count) weights."""
    t0 = time.perf_counter()
    gold_tbl = solver.solve("gold")
    silver_tbl = solver.solve("silver")
    gold_pol = _extract_policy_tables(solver, "gold")
    silver_pol = _extract_policy_tables(solver, "silver")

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

    B = solver.num_b
    counts = np.zeros((MAX_THROWS + 1, NUM_SCORE_BUCKETS, B), dtype=np.int32)
    rng = np.random.default_rng(seed)

    n_gold = int(num_games * 0.45)
    n_silver = int(num_games * 0.30)
    n_noisy = int(num_games * 0.125)
    n_heur = int(num_games * 0.0625)
    # Remainder is mo_spam

    for g in range(num_games):
        if g < n_gold:
            mode = "gold"
            eps = 0.0
            pol = gold_pol
        elif g < n_gold + n_silver:
            mode = "silver"
            eps = 0.0
            pol = silver_pol
        elif g < n_gold + n_silver + n_noisy:
            mode = "noisy"
            eps = 0.25
            pol = gold_pol if (g % 2 == 0) else silver_pol
        elif g < n_gold + n_silver + n_noisy + n_heur:
            mode = "heur"
            eps = 0.0
            pol = None
        else:
            mode = "mo"
            eps = 0.0
            pol = None

        if pol is not None:
            open_m = pol["open_menu"] if (eps == 0.0 or rng.random() >= eps) else int(rng.integers(0, NUM_ROLLS))
        elif mode == "heur":
            open_m = 5
        else:
            open_m = ROLL_MO

        p_open = _sample_from_cdf(p_norm_cdfs[open_m], rng.random())
        c_open = _sample_from_cdf(pc_norm_cdf, rng.random())
        player_turn = player_starts_opening(p_open, c_open)

        b = b_init
        s = INIT_SCORE_BUCKET
        t = MAX_THROWS
        is_extra = False

        # Record initial post-opening state
        counts[t, s, b] += 1

        while True:
            if player_turn:
                if not is_extra and t == 0:
                    break

                pa, pb, ca, cb = idx_to_state[b]
                p_pair = (pa, pb)
                c_pair = (ca, cb)

                if pol is not None:
                    if eps > 0.0 and rng.random() < eps:
                        m = int(rng.integers(0, NUM_ROLLS))
                    else:
                        m = int(pol["menu_extra"][t, b, s] if is_extra else pol["menu_norm"][t, b, s])
                elif mode == "heur":
                    m = _heuristic_basic_menu(p_pair, c_pair)
                else:
                    m = ROLL_MO

                roll = _sample_from_cdf(p_extra_cdfs[m] if is_extra else p_norm_cdfs[m], rng.random())

                if pol is not None:
                    if eps > 0.0 and rng.random() < eps:
                        legal = get_legal_actions(p_pair, roll)
                        act = int(legal[rng.integers(0, len(legal))])
                    else:
                        act = int(pol["act_extra"][t, b, s, roll] if is_extra else pol["act_norm"][t, b, s, roll])
                elif mode == "heur":
                    act = choose_pc_action(p_pair, c_pair, roll)
                else:
                    act = _furthest_piece_action(p_pair, roll)

                cost = 0 if is_extra else 1
                if not is_extra:
                    t -= 1

                nb = int(p_next_b[b, roll, act])
                ds = int(p_delta_s[b, roll, act])
                s = max(0, min(NUM_SCORE_BUCKETS - 1, s - cost + ds))

                if nb == -1:
                    break

                b = nb
                counts[t, s, b] += 1

                if roll in EXTRA_ROLLS:
                    is_extra = True
                else:
                    is_extra = False
                    if t == 0:
                        break
                    player_turn = False
            else:
                roll = _sample_from_cdf(pc_extra_cdf if is_extra else pc_norm_cdf, rng.random())
                nb = int(c_next_b[b, roll])
                ds = int(c_delta_s[b, roll])
                s = max(0, min(NUM_SCORE_BUCKETS - 1, s + ds))

                if nb == -2:
                    break

                b = nb
                counts[t, s, b] += 1

                if roll in EXTRA_ROLLS:
                    is_extra = True
                else:
                    is_extra = False
                    player_turn = True

    nz_t, nz_s, nz_b = np.nonzero(counts)
    visit_counts = counts[nz_t, nz_s, nz_b]
    weights = np.sqrt(visit_counts.astype(np.float32))
    weights = weights / weights.mean()

    pieces_all = np.array(idx_to_state, dtype=np.int64)[nz_b]
    X = encode_states_batch(nz_t, nz_s, pieces_all)

    vc_g = gold_tbl["V_c_norm"].numpy()[nz_t, nz_b, nz_s]
    vp_g = gold_tbl["V_p_extra"].numpy()[nz_t, nz_b, nz_s]
    vc_s = silver_tbl["V_c_norm"].numpy()[nz_t, nz_b, nz_s]
    vp_s = silver_tbl["V_p_extra"].numpy()[nz_t, nz_b, nz_s]
    y = np.stack([vc_g, vp_g, vc_s, vp_s], axis=1).astype(np.float32)

    stats = {
        "num_games": num_games,
        "unique_states": int(len(nz_t)),
        "total_visits": int(visit_counts.sum()),
        "collect_seconds": time.perf_counter() - t0,
    }
    return X, y, weights, stats


def save_opening_meta(solver: YutnoriSolver) -> Path:
    """Save exact analytical opening throw metadata to artifacts/yutnori/opening_meta.json."""
    meta = {}
    for obj in ("gold", "silver"):
        open_m, open_evs, vp, vc, tot = solver.best_opening_menu(obj)
        meta[obj] = {
            "V_p_norm_20_25_b_init": vp,
            "V_c_norm_20_25_b_init": vc,
            "optimal_opening_menu_idx": open_m,
            "optimal_opening_menu_name": ROLL_NAMES[open_m],
            "opening_menu_evs": {ROLL_NAMES[i]: float(open_evs[i]) for i in range(NUM_ROLLS)},
            "theoretical_rate": tot,
        }
    out_path = solver.artifacts_dir / "opening_meta.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    return out_path


def train_and_export(
    hidden: int = 256,
    num_blocks: int = 3,
    epochs: int = 25,
    batch_size: int = 4096,
    lr: float = 2e-3,
    num_games: int = DISTILL_GAMES,
) -> dict:
    """Train YutnoriValueNet on reachable MDP states and export single-file FP32 ONNX."""
    solver = YutnoriSolver()
    save_opening_meta(solver)

    print(f"Collecting reachable states from {num_games:,} games...")
    X, y, w, ds_stats = collect_reachable_dataset(solver, num_games=num_games)
    print(
        f"Collected {ds_stats['unique_states']:,} unique states "
        f"({ds_stats['total_visits']:,} visits) in {ds_stats['collect_seconds']:.2f}s"
    )

    n = len(X)
    rng = np.random.default_rng(TRAIN_SEED)
    perm = rng.permutation(n)
    split = int(0.95 * n)
    tr_idx, va_idx = perm[:split], perm[split:]

    device = solver.device
    X_tr = torch.from_numpy(X[tr_idx]).to(device)
    y_tr = torch.from_numpy(y[tr_idx]).to(device)
    w_tr = torch.from_numpy(w[tr_idx]).to(device).unsqueeze(1)

    X_va = torch.from_numpy(X[va_idx]).to(device)
    y_va = torch.from_numpy(y[va_idx]).to(device)

    model = YutnoriValueNet(in_dim=FEATURE_DIM, hidden=hidden, num_blocks=num_blocks).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"YutnoriValueNet(hidden={hidden}, blocks={num_blocks}): {n_params:,} params on {device}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    best_val_mae = float("inf")
    pth_path = solver.artifacts_dir / "yabby_yutnori.pth"

    t_train = time.perf_counter()
    n_tr = len(X_tr)

    for epoch in range(1, epochs + 1):
        model.train()
        ep_perm = torch.randperm(n_tr, device=device)
        total_loss = 0.0
        steps = 0

        for start in range(0, n_tr, batch_size):
            idx = ep_perm[start : start + batch_size]
            xb = X_tr[idx]
            yb = y_tr[idx]
            wb = w_tr[idx]

            logits = model.forward_logits(xb)
            bce = F.binary_cross_entropy_with_logits(logits, yb, reduction="none")
            probs = torch.sigmoid(logits)
            mse = (probs - yb) ** 2
            loss = ((bce + 0.25 * mse) * wb).mean()

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            total_loss += float(loss.item())
            steps += 1

        scheduler.step()

        model.eval()
        with torch.no_grad():
            va_preds = []
            for start in range(0, len(X_va), batch_size * 2):
                va_preds.append(model(X_va[start : start + batch_size * 2]))
            va_pred = torch.cat(va_preds, dim=0)
            val_mae = float((va_pred - y_va).abs().mean().item())

        if val_mae < best_val_mae:
            best_val_mae = val_mae
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "hidden": hidden,
                    "num_blocks": num_blocks,
                    "val_mae": best_val_mae,
                },
                pth_path,
            )

        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            print(
                f"Epoch {epoch:2d}/{epochs} | train_loss={total_loss/steps:.5f} | "
                f"val_mae={val_mae:.5f} (best={best_val_mae:.5f})"
            )

    train_sec = time.perf_counter() - t_train

    # Load best checkpoint and export single-file FP32 ONNX
    ckpt = torch.load(pth_path, map_location="cpu", weights_only=False)
    export_model = YutnoriValueNet(in_dim=FEATURE_DIM, hidden=hidden, num_blocks=num_blocks)
    export_model.load_state_dict(ckpt["state_dict"])
    export_model.eval()

    onnx_path = solver.artifacts_dir / "yabby_yutnori.onnx"
    dummy = torch.randn(1, FEATURE_DIM, dtype=torch.float32)
    torch.onnx.export(
        export_model,
        dummy,
        str(onnx_path),
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["features"],
        output_names=["values"],
        dynamic_axes={"features": {0: "batch"}, "values": {0: "batch"}},
        dynamo=False,
    )

    onnx_model = onnx.load(str(onnx_path))
    onnx.checker.check_model(onnx_model)
    size_bytes = onnx_path.stat().st_size

    print(
        f"Exported {onnx_path.name} ({size_bytes / 1024:.1f} KB, "
        f"{size_bytes / (1024 * 1024):.2f} MB) | best_val_mae={best_val_mae:.5f} | "
        f"train_time={train_sec:.2f}s"
    )
    return {
        "n_params": n_params,
        "best_val_mae": best_val_mae,
        "train_seconds": train_sec,
        "onnx_bytes": size_bytes,
        "dataset": ds_stats,
    }


if __name__ == "__main__":
    train_and_export()
