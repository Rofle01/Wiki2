"""
Metin2 Okey — Reproducible 3-Tier Hybrid Engine Benchmark (Fixed Seed).

Evaluates 3 inference tiers on identical random decks across 4 objectives
(p_gold, p_silver, e_rem, p_500) and saves JSON results under artifacts/okey/:
  1. pure_0ply   : Pure 0-Ply neural value network
  2. hybrid_fast : 0-Ply network (u > 6) + Exact Endgame DP (u <= 6)
  3. hybrid_deep : 1-Ply Expectimax (u > 6) + Exact Endgame DP (u <= 6)
     (exact u-expansion for 1-card discards; exact C(u,3) for u<=8, M=32 sampling for u>8)

Also measures single-move CPU ONNXRuntime latency (ms/move).
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import onnxruntime as ort
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from engines.okey.endgame_dp import (
    ExactEndgameSolver,
    MAX_EXACT_UNSEEN,
    select_best_index_hierarchical,
)
from engines.okey.model import build_model, encode_afterstate_v2_np
from engines.okey.rules import (
    DECK_SIZE,
    HAND_LIMIT,
    Action,
    OkeyGame,
    legal_actions,
    mask_to_cards,
    popcount,
)

OBJECTIVE_SEED_OFFSETS: Dict[str, int] = {
    "p_gold": 101,
    "p_silver": 202,
    "e_rem": 303,
    "p_500": 404,
}


def generate_fixed_decks(num_games: int = 2000, seed: int = 42) -> List[List[int]]:
    rng = random.Random(seed)
    decks: List[List[int]] = []
    for _ in range(num_games):
        d = list(range(DECK_SIZE))
        rng.shuffle(d)
        decks.append(d)
    return decks


def _lookup_p56(p56: np.ndarray, rem: int) -> float:
    if rem <= 0:
        return 1.0
    if rem > 560:
        return 0.0
    return float(p56[(rem + 9) // 10 - 1])


def _pick_exact_endgame_action(
    solver: ExactEndgameSolver,
    hand_mask: int,
    unseen_mask: int,
    score: int,
    objective: str,
) -> Action:
    """
    Hiyerarsik sandik fallback (1e-3 tolerans) ile %100 kesin en iyi hamleyi secer.
    """
    acts = legal_actions(hand_mask, unseen_mask)
    cands: List[Dict[str, float]] = []
    for act in acts:
        kept = hand_mask ^ act.mask
        ns = score + act.points
        p_gold = solver._solve_t_after(kept, unseen_mask, max(0, 400 - ns))
        p_silver = solver._solve_t_after(kept, unseen_mask, max(0, 300 - ns))
        p_500 = solver._solve_t_after(kept, unseen_mask, max(0, 500 - ns)) if objective == "p_500" else 0.0
        e_rem = act.points + solver._solve_e_after(kept, unseen_mask)
        cands.append({
            "p_gold": p_gold,
            "p_silver": p_silver,
            "p_500": p_500,
            "p_custom": p_gold,
            "e_rem": e_rem,
        })
    best_i = select_best_index_hierarchical(cands, objective)
    return acts[best_i]


def _finish_endgame_worker(args: Tuple[List[Tuple[int, int, int, List[int]]], str]) -> List[int]:
    """u <= 6 noktasina ulasmis oyunlari %100 Exact DP ile bitirip final skorlari doner."""
    items, objective = args
    out_scores: List[int] = []
    for hand_mask, unseen_mask, score, rem_deck in items:
        solver = ExactEndgameSolver(max_unseen=MAX_EXACT_UNSEEN)
        hm, um, sc = hand_mask, unseen_mask, score
        deck = list(rem_deck)
        while True:
            acts = legal_actions(hm, um)
            if not acts:
                break
            act = _pick_exact_endgame_action(solver, hm, um, sc, objective)
            hm ^= act.mask
            sc += act.points
            need = HAND_LIMIT - popcount(hm)
            for _ in range(min(need, len(deck))):
                cid = deck.pop()
                bit = 1 << cid
                um ^= bit
                hm |= bit
        out_scores.append(sc)
    return out_scores


def _iter_draw_masks_fast(u_cards: List[int], k: int, rng: random.Random) -> List[int]:
    u = len(u_cards)
    if k <= 0:
        return [0]
    if k >= u:
        m = 0
        for c in u_cards:
            m |= 1 << c
        return [m]
    if k == 1:
        return [1 << c for c in u_cards]
    if k == 2:
        out = []
        for i in range(u - 1):
            bi = 1 << u_cards[i]
            for j in range(i + 1, u):
                out.append(bi | (1 << u_cards[j]))
        return out
    # k == 3
    if u <= 8:
        out = []
        for i in range(u - 2):
            bi = 1 << u_cards[i]
            for j in range(i + 1, u - 1):
                bij = bi | (1 << u_cards[j])
                for m_i in range(j + 1, u):
                    out.append(bij | (1 << u_cards[m_i]))
        return out
    # u > 8: M = 32 rastgele 3-kart orneklemesi
    out = []
    for _ in range(32):
        c0, c1, c2 = rng.sample(u_cards, 3)
        out.append((1 << c0) | (1 << c1) | (1 << c2))
    return out


@torch.no_grad()
def _gpu_eval_pairs(
    model: torch.nn.Module,
    device: torch.device,
    pairs: List[Tuple[int, int]],
) -> np.ndarray:
    """(kept_mask, unseen_mask) listesini GPU'da BF16 ile degerlendirip (N, 57) FP32 numpy doner."""
    n = len(pairs)
    if n == 0:
        return np.zeros((0, 57), dtype=np.float32)

    km = torch.tensor([p[0] for p in pairs], dtype=torch.int32, device=device)
    um = torch.tensor([p[1] for p in pairs], dtype=torch.int32, device=device)
    shifts = torch.arange(24, dtype=torch.int32, device=device)
    x = torch.cat(
        [((km.unsqueeze(1) >> shifts) & 1).float(), ((um.unsqueeze(1) >> shifts) & 1).float()],
        dim=1,
    )

    out_chunks = []
    chunk = 16384
    use_bf16 = device.type == "cuda"
    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
        for s in range(0, n, chunk):
            e = min(s + chunk, n)
            out_chunks.append(model(x[s:e]).float().cpu().numpy())
    return np.concatenate(out_chunks, axis=0)


def run_tier_benchmark(
    tier: str,
    model: torch.nn.Module,
    device: torch.device,
    decks: List[List[int]],
    objective: str,
    workers: int = 8,
    seed: int = 42,
) -> Dict[str, float]:
    """
    tier in {"pure_0ply", "hybrid_fast", "hybrid_deep"}
    """
    games = [OkeyGame(deck_order=d) for d in decks]
    rng = random.Random(seed * 100 + OBJECTIVE_SEED_OFFSETS.get(objective, 0))

    # 1) u > 6 (veya pure_0ply ise u=0'a kadar) GPU toplu cikarimla ilerlet
    stop_u = -1 if tier == "pure_0ply" else MAX_EXACT_UNSEEN
    active_ids = list(range(len(games)))

    while active_ids:
        still_active: List[int] = []
        for gid in active_ids:
            g = games[gid]
            if g.done or g.deck_remaining <= stop_u:
                continue
            still_active.append(gid)
        if not still_active:
            break

        if tier in ("pure_0ply", "hybrid_fast"):
            # 0-Ply: tum aktif oyunlarin legal aksiyonlarini tek batch'te degerlendir
            flat_pairs: List[Tuple[int, int]] = []
            game_acts: List[Tuple[int, List[Action], int]] = []
            for gid in still_active:
                g = games[gid]
                acts = g.get_legal_actions()
                start_idx = len(flat_pairs)
                for act in acts:
                    flat_pairs.append((g.hand_mask ^ act.mask, g.unseen_mask))
                game_acts.append((gid, acts, start_idx))

            vals = _gpu_eval_pairs(model, device, flat_pairs)
            for gid, acts, s_idx in game_acts:
                g = games[gid]
                cands = []
                for i, act in enumerate(acts):
                    v = vals[s_idx + i]
                    ns = g.score + act.points
                    cands.append({
                        "p_gold": _lookup_p56(v[:56], 400 - ns),
                        "p_silver": _lookup_p56(v[:56], 300 - ns),
                        "p_500": _lookup_p56(v[:56], 500 - ns),
                        "p_custom": _lookup_p56(v[:56], 400 - ns),
                        "e_rem": act.points + float(v[56]),
                    })
                best_i = select_best_index_hierarchical(cands, objective)
                g.step(acts[best_i])
        else:
            # hybrid_deep: 1-Ply Expectimax (u > 6)
            # Bellek dostu olmasi icin 250 oyunluk gruplarla isle
            for b_start in range(0, len(still_active), 250):
                batch_gids = still_active[b_start : b_start + 250]
                flat_pairs = []
                # Her oyun -> [(act, [(ns, [(pts, flat_idx), ...]), ...]), ...]
                batch_meta = []

                for gid in batch_gids:
                    g = games[gid]
                    acts = g.get_legal_actions()
                    u_cards = mask_to_cards(g.unseen_mask)
                    u = len(u_cards)
                    g_act_meta = []
                    for act in acts:
                        kept = g.hand_mask ^ act.mask
                        ns = g.score + act.points
                        draw_k = min(HAND_LIMIT - popcount(kept), u)
                        draws = _iter_draw_masks_fast(u_cards, draw_k, rng)

                        branches = []
                        for dm in draws:
                            nh = kept | dm
                            nu = g.unseen_mask ^ dm
                            n_acts = legal_actions(nh, nu)
                            refs = []
                            for na in n_acts:
                                fidx = len(flat_pairs)
                                flat_pairs.append((nh ^ na.mask, nu))
                                refs.append((na.points, fidx))
                            branches.append((ns, refs))
                        g_act_meta.append((act, branches))
                    batch_meta.append((gid, g_act_meta))

                vals = _gpu_eval_pairs(model, device, flat_pairs)
                for gid, g_act_meta in batch_meta:
                    g = games[gid]
                    cands = []
                    acts_only = []
                    for act, branches in g_act_meta:
                        acts_only.append(act)
                        sum_g = 0.0
                        sum_s = 0.0
                        sum_5 = 0.0
                        sum_e = 0.0
                        for ns, refs in branches:
                            if not refs:
                                sum_g += 1.0 if ns >= 400 else 0.0
                                sum_s += 1.0 if ns >= 300 else 0.0
                                sum_5 += 1.0 if ns >= 500 else 0.0
                                continue
                            b_g = 0.0
                            b_s = 0.0
                            b_5 = 0.0
                            b_e = 0.0
                            for pts2, fidx in refs:
                                v = vals[fidx]
                                ns2 = ns + pts2
                                g2 = _lookup_p56(v[:56], 400 - ns2)
                                s2 = _lookup_p56(v[:56], 300 - ns2)
                                f2 = _lookup_p56(v[:56], 500 - ns2)
                                e2 = pts2 + float(v[56])
                                if g2 > b_g:
                                    b_g = g2
                                if s2 > b_s:
                                    b_s = s2
                                if f2 > b_5:
                                    b_5 = f2
                                if e2 > b_e:
                                    b_e = e2
                            sum_g += b_g
                            sum_s += b_s
                            sum_5 += b_5
                            sum_e += b_e
                        nb = len(branches)
                        cands.append({
                            "p_gold": sum_g / nb,
                            "p_silver": sum_s / nb,
                            "p_500": sum_5 / nb,
                            "p_custom": sum_g / nb,
                            "e_rem": act.points + sum_e / nb,
                        })
                    best_i = select_best_index_hierarchical(cands, objective)
                    g.step(acts_only[best_i])

        active_ids = still_active

    # 2) hybrid_fast / hybrid_deep icin kalan u <= 6 son oyunlari paralel Exact DP ile bitir
    if tier != "pure_0ply":
        unfinished_ids = [i for i, g in enumerate(games) if not g.done]
        if unfinished_ids:
            items = [
                (games[i].hand_mask, games[i].unseen_mask, games[i].score, list(games[i]._deck))
                for i in unfinished_ids
            ]
            chunk_sz = max(1, (len(items) + workers - 1) // workers)
            chunks = [(items[i : i + chunk_sz], objective) for i in range(0, len(items), chunk_sz)]
            with ProcessPoolExecutor(max_workers=workers) as ex:
                parts = list(ex.map(_finish_endgame_worker, chunks))
            final_sub_scores = [sc for p in parts for sc in p]
            for gid, sc in zip(unfinished_ids, final_sub_scores):
                games[gid].score = sc

    scores = np.array([g.score for g in games], dtype=np.float32)
    return {
        "avg_score": round(float(np.mean(scores)), 2),
        "gold_pct": round(float(np.mean(scores >= 400.0) * 100.0), 2),
        "silver_plus_pct": round(float(np.mean(scores >= 300.0) * 100.0), 2),
        "p500_pct": round(float(np.mean(scores >= 500.0) * 100.0), 2),
    }


def measure_cpu_onnx_latency(onnx_path: str, decks: List[List[int]], num_sample_games: int = 40) -> Dict[str, float]:
    """Gercek tekil hamle CPU ONNXRuntime gecikmesini (ms/hamle) 3 katman icin olcer."""
    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    rng = random.Random(999)
    sample_decks = decks[:num_sample_games]

    latencies: Dict[str, float] = {}
    for tier in ("pure_0ply", "hybrid_fast", "hybrid_deep"):
        total_ms = 0.0
        total_moves = 0
        for d in sample_decks:
            g = OkeyGame(deck_order=d)
            solver = ExactEndgameSolver(max_unseen=MAX_EXACT_UNSEEN)
            while not g.done:
                t0 = time.perf_counter()
                acts = g.get_legal_actions()
                if tier != "pure_0ply" and g.deck_remaining <= MAX_EXACT_UNSEEN:
                    act = _pick_exact_endgame_action(solver, g.hand_mask, g.unseen_mask, g.score, "p_gold")
                elif tier != "hybrid_deep":
                    x = np.stack([encode_afterstate_v2_np(g.hand_mask ^ a.mask, g.unseen_mask) for a in acts], axis=0)
                    out = sess.run(None, {"state": x})[0]
                    best_i = int(np.argmax([_lookup_p56(out[i, :56], 400 - (g.score + acts[i].points)) for i in range(len(acts))]))
                    act = acts[best_i]
                else:
                    u_cards = mask_to_cards(g.unseen_mask)
                    u = len(u_cards)
                    flat_x = []
                    meta = []
                    for a in acts:
                        kept = g.hand_mask ^ a.mask
                        ns = g.score + a.points
                        draw_k = min(HAND_LIMIT - popcount(kept), u)
                        draws = _iter_draw_masks_fast(u_cards, draw_k, rng)
                        br = []
                        for dm in draws:
                            nh, nu = kept | dm, g.unseen_mask ^ dm
                            na_list = legal_actions(nh, nu)
                            refs = []
                            for na in na_list:
                                refs.append((na.points, len(flat_x)))
                                flat_x.append(encode_afterstate_v2_np(nh ^ na.mask, nu))
                            br.append((ns, refs))
                        meta.append((a, br))
                    out = sess.run(None, {"state": np.stack(flat_x, axis=0)})[0] if flat_x else np.zeros((0, 57))
                    best_act = acts[0]
                    best_p = -1.0
                    for a, br in meta:
                        sp = 0.0
                        for ns, refs in br:
                            if not refs:
                                sp += 1.0 if ns >= 400 else 0.0
                            else:
                                sp += max(_lookup_p56(out[idx, :56], 400 - (ns + p2)) for p2, idx in refs)
                        avg_p = sp / len(br)
                        if avg_p > best_p:
                            best_p = avg_p
                            best_act = a
                    act = best_act
                total_ms += (time.perf_counter() - t0) * 1000.0
                total_moves += 1
                g.step(act)
        latencies[tier] = round(total_ms / max(1, total_moves), 2)
    return latencies


def main() -> None:
    parser = argparse.ArgumentParser(description="Metin2 Okey 3-Tier Hybrid Benchmark")
    parser.add_argument("--tag", type=str, default="v3")
    parser.add_argument("--num-games", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--pth", type=str, default=None, help="Optional PyTorch checkpoint path")
    parser.add_argument("--onnx", type=str, default=None, help="Optional ONNX model path")
    parser.add_argument("--out", type=str, default=None, help="Optional output JSON path")
    args = parser.parse_args()
    tag = args.tag

    artifacts_dir = PROJECT_ROOT / "artifacts" / "okey"
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    pth_path = Path(args.pth) if args.pth else artifacts_dir / f"okey_{tag}_best.pth"
    default_onnx = PROJECT_ROOT / "web" / "events" / "okey" / "yabby_okey.onnx"
    onnx_path = Path(args.onnx) if args.onnx else (default_onnx if default_onnx.is_file() else artifacts_dir / f"okey_{tag}.onnx")
    out_json = Path(args.out) if args.out else artifacts_dir / f"benchmark_{tag}_hybrid.json"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(str(pth_path), map_location="cpu", weights_only=False)
    model = build_model(
        ckpt.get("arch", "v2"),
        channels=ckpt["channels"],
        num_blocks=ckpt["blocks"],
        embed_dim=ckpt["embed_dim"],
    ).to(device).eval()
    model.load_state_dict(ckpt["online_state"])

    decks = generate_fixed_decks(num_games=args.num_games, seed=args.seed)
    workers = min(8, os.cpu_count() or 4)

    print(
        f"[Hybrid Benchmark ({tag})] {args.num_games:,} fixed games (seed={args.seed}) | "
        f"ONNX={os.path.getsize(onnx_path)/1024:.1f} KB | Device={device} | CPU Workers={workers}",
        flush=True,
    )
    t_all = time.perf_counter()

    lat_ms = measure_cpu_onnx_latency(str(onnx_path), decks, num_sample_games=min(40, args.num_games))
    print(f"[Latency CPU ONNXRuntime ({tag})] {lat_ms}", flush=True)

    results: Dict[str, Dict[str, Dict[str, float]]] = {}
    for tier in ("pure_0ply", "hybrid_fast", "hybrid_deep"):
        results[tier] = {}
        for obj in ("p_gold", "p_silver", "e_rem", "p_500"):
            t0 = time.perf_counter()
            res = run_tier_benchmark(tier, model, device, decks, obj, workers=workers, seed=args.seed)
            res["ms_per_move_cpu_onnx"] = lat_ms[tier]
            results[tier][obj] = res
            print(
                f"  [{tier:11s} | {obj:8s}] Altin={res['gold_pct']:5.2f}% | "
                f"Gumus+={res['silver_plus_pct']:5.2f}% | Ort={res['avg_score']:5.1f} | "
                f"500+={res['p500_pct']:4.2f}% | {res['ms_per_move_cpu_onnx']:5.2f} ms/hamle "
                f"({time.perf_counter()-t0:.1f}s)",
                flush=True,
            )

    payload = {
        "tag": tag,
        "model": onnx_path.name,
        "onnx_kb": round(os.path.getsize(onnx_path) / 1024.0, 1),
        "num_games": args.num_games,
        "seed": args.seed,
        "elapsed_sec": round(time.perf_counter() - t_all, 1),
        "cpu_onnx_ms_per_move": lat_ms,
        "tiers": results,
    }
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    print(f"\n[KAYDEDILDI] {out_json} (toplam {time.perf_counter()-t_all:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
