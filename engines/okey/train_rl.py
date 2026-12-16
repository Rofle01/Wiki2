"""
Metin2 Okey v2 — GPU Turbo Off-Policy 56-Esikli Vektor Bellman + Double-Q Egitimi.

Mimari Kurallar (v2):
  1. Skordan Bagimsiz Girdi (48) + 57 Cikti [P*(10..560), E_rem]:
     - 56 monoton esik (FP32 softmax + MatMul survival) + ayri skaler E_rem.
  2. Tam Off-Policy Vektor Bellman + Double-Q:
     - r_a = 10*m_a puanli aksiyon icin P_after vektoru m_a birim sola kaydirilir
       ve soldan 1.0 doldurulur.
     - Her k in {10..560} ve E_rem icin online_net argmax_a secer, target_net (EMA) degerler.
     - Saf Double-Q Bellman + kesin terminal (davranis MC karistirmasi YOK).
     - P_thresh: maskeli FP32 BCE; E_rem: SmoothL1(beta=0.05).
  3. GPU Hizlandirma + Replay Buffer:
     - 170 gecerli 3'lu set (170,) bitmask ile tek bitwise islemde tespit edilir.
     - 4.096 paralel oyun + BF16 Tensor Core autocast + 500K GPU Replay Buffer.
     - Karisik davranis politikasi (%35 k=400, %25 k=300, %20 E_rem, %10 k=500, %10 rand k in [250..450]).
     - --resume checkpoint destegi.
  4. Sifir Gurultulu Dogrulama:
     - Periyodik olarak 1.000 sabit u=6 Exact DP durumunda MAE (P>=300, P>=400, E_rem)
       + 2.000 oyunluk canli benchmark raporlanir.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import shutil
import time
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from engines.okey.calibration import build_or_load_u6_calibration, evaluate_u6_calibration
from engines.okey.model import (
    INPUT_DIM,
    NUM_THRESHOLDS,
    OUTPUT_DIM,
    OkeyS3ValueNetV2,
    OkeyS3ValueNetV3,
    build_model,
    export_onnx_v2,
)
from engines.okey.rules import ALL_VALID_COMBOS, DECK_SIZE, HAND_LIMIT

MAX_CANDIDATES = 15  # 5 discard + en fazla 10 uclu kombo (C(5,3)=10)


class VectorOkeyEnvV2:
    """
    B adet Metin2 Okey oyununu GPU'da 170-bitmask ile tamamen vektorize kosan ortam.
    """

    def __init__(self, batch_size: int, device: torch.device, seed: int | None = None):
        self.B = batch_size
        self.device = device
        self.rng = torch.Generator(device=device)
        if seed is not None:
            self.rng.manual_seed(seed)
        else:
            self.rng.manual_seed(int(time.time() * 1000) % (2**31 - 1))

        # 170 gecerli 3'lu set icin sabit bitmask ve puan tensorleri
        c_masks = [m for m, _, _ in ALL_VALID_COMBOS]
        c_pts = [float(p) for _, p, _ in ALL_VALID_COMBOS]
        c_cards = [list(cs) for _, _, cs in ALL_VALID_COMBOS]

        self.combo_masks = torch.tensor(c_masks, dtype=torch.int32, device=device)      # (170,)
        self.combo_pts = torch.tensor(c_pts, dtype=torch.float32, device=device)        # (170,)
        self.combo_cards = torch.tensor(c_cards, dtype=torch.long, device=device)       # (170, 3)
        self.bit_shifts = torch.arange(DECK_SIZE, dtype=torch.int32, device=device)     # (24,)
        self.arange_B = torch.arange(batch_size, dtype=torch.long, device=device)

        # Oyun durum tensorleri
        self.decks = torch.zeros((batch_size, DECK_SIZE), dtype=torch.long, device=device)
        self.deck_ptr = torch.zeros((batch_size,), dtype=torch.long, device=device)
        self.hand_cards = torch.full((batch_size, HAND_LIMIT), -1, dtype=torch.long, device=device)
        self.hand_mask = torch.zeros((batch_size,), dtype=torch.int32, device=device)
        self.unseen_mask = torch.zeros((batch_size,), dtype=torch.int32, device=device)
        self.scores = torch.zeros((batch_size,), dtype=torch.float32, device=device)

        self.reset_all()

    def reset_all(self) -> None:
        self.reset_masked(torch.ones((self.B,), dtype=torch.bool, device=self.device))

    def reset_masked(self, mask: torch.Tensor) -> None:
        idx = torch.nonzero(mask, as_tuple=False).squeeze(1)
        n = idx.numel()
        if n == 0:
            return
        rand_keys = torch.rand((n, DECK_SIZE), generator=self.rng, device=self.device)
        new_decks = rand_keys.argsort(dim=1)
        self.decks[idx] = new_decks
        h5 = new_decks[:, :HAND_LIMIT]
        self.hand_cards[idx] = h5
        self.deck_ptr[idx] = HAND_LIMIT
        self.scores[idx] = 0.0

        # 5 kartin bitmaskini hesapla
        hm = torch.zeros((n,), dtype=torch.int32, device=self.device)
        one = torch.ones((n,), dtype=torch.int32, device=self.device)
        for k in range(HAND_LIMIT):
            hm = hm | (one << h5[:, k].to(torch.int32))
        self.hand_mask[idx] = hm
        self.unseen_mask[idx] = ((1 << DECK_SIZE) - 1) ^ hm

    def build_candidates(
        self,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        170-bitmask tek bitwise islem ile her oyun icin en fazla 15 aday (5 discard + 10 kombo) uretir.
        Donus:
          cand_states  : (B, 15, 48) float32
          all_legal    : (B, 15) bool
          all_pts      : (B, 15) float32
          is_terminal  : (B,) bool
          top_combo_id : (B, 10) long (step() icin hangi 170-kombonun secildigi)
        """
        B = self.B
        hc = self.hand_cards  # (B, 5), -1 bos slot
        hc_safe = torch.where(hc >= 0, hc, 0).to(torch.int32)

        # 1) Discard yasalligi (0..4)
        has_deck = self.deck_ptr < DECK_SIZE
        discard_legal = has_deck.unsqueeze(1) & (hc >= 0)  # (B, 5)
        discard_bit = torch.where(
            hc >= 0,
            torch.ones_like(hc_safe) << hc_safe,
            torch.zeros_like(hc_safe),
        )
        kept_mask_discards = self.hand_mask.unsqueeze(1) ^ discard_bit  # (B, 5)

        # 2) 170 gecerli set icin tek bitwise islem!
        # (B, 1) & (1, 170) == (1, 170)
        cm = self.combo_masks.unsqueeze(0)
        combo_legal_170 = (self.hand_mask.unsqueeze(1) & cm) == cm  # (B, 170) bool

        # 5 kartlik elde en fazla C(5,3)=10 gecerli kombo olabilir -> topk(10) %100 eksiksiz!
        top_flags, top_cid = combo_legal_170.to(torch.int8).topk(10, dim=1)  # (B, 10)
        combo_legal = top_flags > 0
        combo_pts = torch.where(combo_legal, self.combo_pts[top_cid], 0.0)
        kept_mask_combos = self.hand_mask.unsqueeze(1) ^ self.combo_masks[top_cid]  # (B, 10)

        all_legal = torch.cat([discard_legal, combo_legal], dim=1)  # (B, 15)
        all_pts = torch.cat(
            [torch.zeros((B, 5), dtype=torch.float32, device=self.device), combo_pts],
            dim=1,
        )
        is_terminal = ~all_legal.any(dim=1)

        # 3) (B, 15) kept_mask + (B,) unseen_mask -> (B, 15, 48) float32
        kept_masks = torch.cat([kept_mask_discards, kept_mask_combos], dim=1)  # (B, 15)
        kept_bits = ((kept_masks.unsqueeze(2) >> self.bit_shifts) & 1).to(torch.float32)  # (B, 15, 24)
        unseen_bits = (
            ((self.unseen_mask.unsqueeze(1) >> self.bit_shifts) & 1)
            .to(torch.float32)
            .unsqueeze(1)
            .expand(B, MAX_CANDIDATES, DECK_SIZE)
        )
        cand_states = torch.cat([kept_bits, unseen_bits], dim=2)  # (B, 15, 48)
        return cand_states, all_legal, all_pts, is_terminal, top_cid

    def step(
        self,
        action_idx: torch.Tensor,
        all_pts: torch.Tensor,
        top_cid: torch.Tensor,
        active_mask: torch.Tensor,
    ) -> None:
        idx = torch.nonzero(active_mask, as_tuple=False).squeeze(1)
        if idx.numel() == 0:
            return

        act = action_idx[idx]
        self.scores[idx] += all_pts[idx, act]
        one = torch.ones((1,), dtype=torch.int32, device=self.device)

        is_discard = act < 5

        # 1) Discard oyunlari
        d_sel = torch.nonzero(is_discard, as_tuple=False).squeeze(1)
        if d_sel.numel() > 0:
            g = idx[d_sel]
            slot = act[d_sel]
            old_card = self.hand_cards[g, slot].to(torch.int32)
            ptr = self.deck_ptr[g]
            new_card = self.decks[g, ptr]
            new_bit = one << new_card.to(torch.int32)

            self.hand_cards[g, slot] = new_card
            self.hand_mask[g] = (self.hand_mask[g] ^ (one << old_card)) | new_bit
            self.unseen_mask[g] = self.unseen_mask[g] ^ new_bit
            self.deck_ptr[g] = ptr + 1

        # 2) Kombo oyunlari (act in 5..14)
        c_sel = torch.nonzero(~is_discard, as_tuple=False).squeeze(1)
        if c_sel.numel() > 0:
            g = idx[c_sel]
            cid = top_cid[g, act[c_sel] - 5]  # (Nc,) in 0..169
            cmask = self.combo_masks[cid]     # (Nc,)
            self.hand_mask[g] = self.hand_mask[g] ^ cmask

            # Kombo kartlarini hand_cards'tan bulup -1 yap, sonra desteden kalan kadar (max 3) cek
            c3 = self.combo_cards[cid]  # (Nc, 3)
            hc_g = self.hand_cards[g]   # (Nc, 5)
            # Her kombo kartinin eslestigi slotu -1 yap
            for k in range(3):
                match = hc_g == c3[:, k : k + 1]  # (Nc, 5)
                hc_g = torch.where(match, torch.full_like(hc_g, -1), hc_g)

            # Bos slotlara (-1) desteden sirayla kart cek (en fazla 3 kart)
            for _ in range(3):
                empty_mask = hc_g < 0
                has_empty = empty_mask.any(dim=1)
                ptr = self.deck_ptr[g]
                can_draw = has_empty & (ptr < DECK_SIZE)
                if not can_draw.any():
                    break
                slot = empty_mask.to(torch.int8).argmax(dim=1)
                safe_ptr = torch.clamp(ptr, max=DECK_SIZE - 1)
                drawn = self.decks[g, safe_ptr]

                d_idx = torch.nonzero(can_draw, as_tuple=False).squeeze(1)
                g_d = g[d_idx]
                s_d = slot[d_idx]
                c_d = drawn[d_idx]
                b_d = one << c_d.to(torch.int32)

                hc_g[d_idx, s_d] = c_d
                self.hand_mask[g_d] = self.hand_mask[g_d] | b_d
                self.unseen_mask[g_d] = self.unseen_mask[g_d] ^ b_d
                self.deck_ptr[g_d] += 1

            self.hand_cards[g] = hc_g


class GPUReplayBufferV2:
    """500K-1M gecislik dairesel GPU deneyim tamponu (float16 depolama -> dusuk VRAM)."""

    def __init__(self, capacity: int, device: torch.device):
        self.capacity = capacity
        self.device = device
        self.states = torch.zeros((capacity, INPUT_DIM), dtype=torch.float16, device=device)
        self.targets = torch.zeros((capacity, OUTPUT_DIM), dtype=torch.float16, device=device)
        self.ptr = 0
        self.size = 0

    def push(self, states: torch.Tensor, targets: torch.Tensor) -> None:
        n = states.shape[0]
        if n == 0:
            return
        s16 = states.to(torch.float16)
        t16 = targets.to(torch.float16)
        if n >= self.capacity:
            self.states.copy_(s16[-self.capacity :])
            self.targets.copy_(t16[-self.capacity :])
            self.ptr = 0
            self.size = self.capacity
            return
        end = self.ptr + n
        if end <= self.capacity:
            self.states[self.ptr : end] = s16
            self.targets[self.ptr : end] = t16
        else:
            first = self.capacity - self.ptr
            self.states[self.ptr :] = s16[:first]
            self.targets[self.ptr :] = t16[:first]
            rem = n - first
            self.states[:rem] = s16[first:]
            self.targets[:rem] = t16[first:]
        self.ptr = end % self.capacity
        self.size = min(self.size + n, self.capacity)

    def sample(self, batch_size: int) -> Tuple[torch.Tensor, torch.Tensor]:
        idx = torch.randint(0, self.size, (batch_size,), device=self.device)
        return self.states[idx].float(), self.targets[idx].float()


def shift_survival_vector(
    p_after: torch.Tensor, m_a: torch.Tensor, base_arange: torch.Tensor
) -> torch.Tensor:
    """
    r_a = 10 * m_a (m_a in 0..10) puan veren aksiyon icin P_after (B, A, 56) vektorunu
    m_a birim sola kaydirir ve soldan 1.0 ile doldurur.
      Q_P[b, a, j] = 1.0                if j < m_a
                   = P_after[b, a, j-m] if j >= m_a
    """
    B, A, K = p_after.shape
    ones_pad = torch.ones((B, A, 10), dtype=p_after.dtype, device=p_after.device)
    p_pad = torch.cat([ones_pad, p_after], dim=2)  # (B, A, 66)
    # idx in [0..65]
    idx = 10 + base_arange.view(1, 1, K) - m_a.unsqueeze(2)
    return torch.gather(p_pad, dim=2, index=idx)


@torch.no_grad()
def forward_legal_candidates(
    net: OkeyS3ValueNetV2,
    cand_states: torch.Tensor,
    all_legal: torch.Tensor,
    use_bf16: bool = True,
) -> torch.Tensor:
    """Sadece yasal adaylari net'ten gecirip (B, 15, 57) FP32 doner."""
    B, A, D = cand_states.shape
    device = cand_states.device
    flat_legal = all_legal.view(-1)
    valid_idx = torch.nonzero(flat_legal, as_tuple=False).squeeze(1)

    out_flat = torch.zeros((B * A, OUTPUT_DIM), dtype=torch.float32, device=device)
    if valid_idx.numel() > 0:
        valid_x = cand_states.view(B * A, D)[valid_idx]
        chunk = 16384
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16 and device.type == "cuda"):
            if valid_x.shape[0] <= chunk:
                out_flat[valid_idx] = net(valid_x).float()
            else:
                for s in range(0, valid_x.shape[0], chunk):
                    e = min(s + chunk, valid_x.shape[0])
                    out_flat[valid_idx[s:e]] = net(valid_x[s:e]).float()
    return out_flat.view(B, A, OUTPUT_DIM)


@torch.no_grad()
def compute_double_q_targets(
    online_net: torch.nn.Module,
    target_net: torch.nn.Module,
    cand_states: torch.Tensor,
    all_legal: torch.Tensor,
    all_pts: torch.Tensor,
    is_term: torch.Tensor,
    base_arange: torch.Tensor,
    use_bf16: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Izole Double-Q 56-esikli Vektor Bellman:
      - 56 esigin her biri kendi argmax_a aksiyonunu online_net ile secer,
      - E_rem kesinlikle kendi argmax_a aksiyonunu online_net ile secer,
      - target_net sadece bu secilen benzersiz (b, a) aksiyonlarini degerler.
    Donus: (tgt_p (B,56), tgt_e (B,), vals_on (B,15,57), q_p_on (B,15,56), q_e_on (B,15))
    """
    vals_on = forward_legal_candidates(online_net, cand_states, all_legal, use_bf16=use_bf16)

    m_a = torch.round(all_pts / 10.0).long().clamp(0, 10)
    q_p_on = shift_survival_vector(vals_on[:, :, :NUM_THRESHOLDS], m_a, base_arange)
    q_p_on_masked = torch.where(
        all_legal.unsqueeze(2), q_p_on, torch.full_like(q_p_on, -1.0)
    )
    best_a_p = q_p_on_masked.argmax(dim=1)  # (B, 56)

    q_e_on = torch.where(
        all_legal, all_pts + vals_on[:, :, NUM_THRESHOLDS], torch.full_like(all_pts, -1e9)
    )
    best_a_e = q_e_on.argmax(dim=1)  # (B,)

    chosen_mask = torch.zeros_like(all_legal)
    chosen_mask.scatter_(1, best_a_p, True)
    chosen_mask.scatter_(1, best_a_e.unsqueeze(1), True)
    chosen_mask = chosen_mask & all_legal & (~is_term.unsqueeze(1))

    vals_tgt = forward_legal_candidates(target_net, cand_states, chosen_mask, use_bf16=use_bf16)
    q_p_tgt = shift_survival_vector(vals_tgt[:, :, :NUM_THRESHOLDS], m_a, base_arange)

    tgt_p = q_p_tgt.gather(1, best_a_p.unsqueeze(1)).squeeze(1)  # (B, 56)
    tgt_e = (all_pts + vals_tgt[:, :, NUM_THRESHOLDS]).gather(
        1, best_a_e.unsqueeze(1)
    ).squeeze(1)  # (B,)

    tgt_p = torch.where(is_term.unsqueeze(1), torch.zeros_like(tgt_p), tgt_p)
    tgt_e = torch.where(is_term, torch.zeros_like(tgt_e), tgt_e)
    return tgt_p, tgt_e, vals_on, q_p_on, q_e_on


def _select_hierarchical_gpu(
    q_p: torch.Tensor,
    q_e: torch.Tensor,
    all_legal: torch.Tensor,
    scores: torch.Tensor,
    arange_B: torch.Tensor,
    obj_name: str,
) -> torch.Tensor:
    """
    1e-3 toleransli hiyerarsik sandik fallback (GPU vektorize):
      - p_gold   : P(>=400) -> P(>=300) -> E_rem
      - p_silver : P(>=300) -> P(>=400) -> E_rem
      - p_500    : P(>=500) -> P(>=400) -> P(>=300) -> E_rem
      - e_rem    : E_rem -> P(>=400) -> P(>=300)
    """
    def _get_p(target: float) -> torch.Tensor:
        rem = target - scores
        already = rem <= 0.0
        idx_k = torch.clamp(((rem + 9.0) // 10.0).long() - 1, 0, NUM_THRESHOLDS - 1)
        p_raw = q_p[arange_B, :, idx_k]
        return torch.where(already.unsqueeze(1), torch.ones_like(p_raw), p_raw)

    p400 = _get_p(400.0)
    p300 = _get_p(300.0)
    p500 = _get_p(500.0)

    if obj_name == "p_gold":
        steps = [(p400, 1e-3), (p300, 1e-3), (q_e, 0.0)]
    elif obj_name == "p_silver":
        steps = [(p300, 1e-3), (p400, 1e-3), (q_e, 0.0)]
    elif obj_name == "p_500":
        steps = [(p500, 1e-3), (p400, 1e-3), (p300, 1e-3), (q_e, 0.0)]
    else:
        steps = [(q_e, 0.05), (p400, 1e-3), (p300, 1e-3)]

    alive = all_legal.clone()
    last_metric = q_e
    for metric, tol in steps:
        masked = torch.where(alive, metric, torch.full_like(metric, -1e12))
        best_v = masked.max(dim=1, keepdim=True).values
        if tol > 0.0:
            alive = alive & (metric >= best_v - tol)
        else:
            last_metric = masked
            break
        last_metric = masked

    final_q = torch.where(alive, last_metric, torch.full_like(last_metric, -1e12))
    return final_q.argmax(dim=1)


@torch.no_grad()
def benchmark_v2(
    net: torch.nn.Module,
    device: torch.device,
    num_games: int = 2000,
    seed: int = 42,
    use_bf16: bool = True,
) -> Dict[str, Dict[str, float]]:
    """Ayni 2.000 rastgele deste uzerinde 4 hedefin her biri icin performans olcer (hiyerarsik fallbackli)."""
    was_training = net.training
    net.eval()
    base_arange = torch.arange(NUM_THRESHOLDS, dtype=torch.long, device=device)
    results: Dict[str, Dict[str, float]] = {}

    for obj_name in ("p_gold", "p_silver", "e_rem", "p_500"):
        env = VectorOkeyEnvV2(num_games, device=device, seed=seed)
        finished = torch.zeros((num_games,), dtype=torch.bool, device=device)

        while not finished.all():
            cand_states, all_legal, all_pts, is_term, top_cid = env.build_candidates()
            finished = finished | is_term
            active = ~finished
            if not active.any():
                break

            vals = forward_legal_candidates(net, cand_states, all_legal, use_bf16=use_bf16)
            m_a = torch.round(all_pts / 10.0).long().clamp(0, 10)
            q_p = shift_survival_vector(vals[:, :, :NUM_THRESHOLDS], m_a, base_arange)
            q_e = all_pts + vals[:, :, NUM_THRESHOLDS]

            best_act = _select_hierarchical_gpu(q_p, q_e, all_legal, env.scores, env.arange_B, obj_name)
            env.step(best_act, all_pts, top_cid, active)

        sc = env.scores.cpu().numpy()
        results[obj_name] = {
            "avg_score": float(np.mean(sc)),
            "gold_pct": float(np.mean(sc >= 400.0) * 100.0),
            "silver_plus_pct": float(np.mean(sc >= 300.0) * 100.0),
            "p500_pct": float(np.mean(sc >= 500.0) * 100.0),
        }

    if was_training:
        net.train()
    return results


def _sample_behavior_targets(n: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    v3 Karisik davranis politikasi hedefleri:
      %35 k=400, %20 k=300, %20 E_rem, %15 k=500, %10 rastgele k in [320..480]
    Donus: (is_erem (n,) bool, target_score (n,) float32)
    """
    u = torch.rand((n,), device=device)
    is_erem = (u >= 0.55) & (u < 0.75)
    rand_k = (torch.randint(32, 49, (n,), device=device).float()) * 10.0
    target = torch.where(
        u < 0.35,
        torch.full((n,), 400.0, device=device),
        torch.where(
            u < 0.55,
            torch.full((n,), 300.0, device=device),
            torch.where(
                u < 0.90,
                torch.full((n,), 500.0, device=device),
                rand_k,
            ),
        ),
    )
    return is_erem, target


def train(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    use_bf16 = (device.type == "cuda") and (not args.no_bf16)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    # 1.000 sabit u=6 Exact DP kalibrasyon setini yukle
    cal_data = build_or_load_u6_calibration()

    root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    okey_dir = os.path.join(root_dir, "okey")
    tag = args.tag
    pth_path = os.path.join(okey_dir, f"okey_{tag}.pth")
    best_pth_path = os.path.join(okey_dir, f"okey_{tag}_best.pth")
    onnx_path = os.path.join(okey_dir, f"okey_{tag}.onnx")
    report_path = os.path.join(okey_dir, f"train_{tag}_report.json")

    online_net = build_model(
        args.arch, channels=args.channels, num_blocks=args.blocks, embed_dim=args.embed_dim
    ).to(device)
    target_net = copy.deepcopy(online_net).to(device).eval()

    num_params = sum(p.numel() for p in online_net.parameters())
    optimizer = torch.optim.AdamW(online_net.parameters(), lr=args.lr, weight_decay=1e-4)

    start_step = 0
    games_completed = 0
    best_gold_pct = -1.0

    if args.resume and os.path.exists(pth_path):
        ckpt = torch.load(pth_path, map_location=device, weights_only=False)
        online_net.load_state_dict(ckpt["online_state"])
        target_net.load_state_dict(ckpt["target_state"])
        optimizer.load_state_dict(ckpt["optimizer_state"])
        start_step = int(ckpt["step"])
        games_completed = int(ckpt["games_completed"])
        best_gold_pct = float(ckpt.get("best_gold_pct", -1.0))
        print(
            f"[Okey {tag}] Checkpoint'ten devam ediliyor: step={start_step}, games={games_completed:,}, best_gold={best_gold_pct:.2f}%",
            flush=True,
        )

    print(
        f"[Okey {tag}] Arch={args.arch} | Cihaz: {device} (bf16={use_bf16}) | Envs: {args.envs} | "
        f"Hedef Oyun: {args.target_games:,} | Param: {num_params:,} (~{num_params*4/1024:.1f} KB FP32)",
        flush=True,
    )

    env = VectorOkeyEnvV2(args.envs, device=device, seed=args.seed + start_step)
    buf = GPUReplayBufferV2(args.buffer_size, device=device)

    beh_is_erem, beh_target = _sample_behavior_targets(args.envs, device)
    has_prev = torch.zeros((args.envs,), dtype=torch.bool, device=device)
    prev_afterstate = torch.zeros((args.envs, INPUT_DIM), dtype=torch.float32, device=device)

    base_arange = torch.arange(NUM_THRESHOLDS, dtype=torch.long, device=device)
    thresh_pts = torch.arange(10, (NUM_THRESHOLDS + 1) * 10, 10, dtype=torch.float32, device=device).view(1, -1)
    # Kuyruk agirlikli BCE: k <= 350 -> 1.0, 360..560 -> lineer 1.0 -> 5.0
    tail_weights = torch.where(
        thresh_pts <= 350.0,
        torch.ones_like(thresh_pts),
        1.0 + 4.0 * (thresh_pts - 350.0) / 210.0,
    )

    t_start = time.perf_counter()
    start_games = games_completed
    step = start_step
    next_eval_games = games_completed + args.eval_every_games

    while games_completed < args.target_games:
        step += 1
        prog = min(1.0, games_completed / max(1.0, float(args.target_games)))
        eps = args.eps_start + (args.eps_end - args.eps_start) * min(1.0, prog * 1.15)
        # Cosine LR schedule (lr -> lr * 0.05)
        lr_min = args.lr * 0.05
        cur_lr = lr_min + 0.5 * (args.lr - lr_min) * (1.0 + math.cos(math.pi * prog))
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr

        # 1) Vektorize Self-Play + Izole Double-Q 56-Esikli Off-Policy Bellman Backup
        online_net.eval()
        with torch.no_grad():
            cand_states, all_legal, all_pts, is_term, top_cid = env.build_candidates()
            tgt_p, tgt_e, vals_on, q_p_on, q_e_on = compute_double_q_targets(
                online_net, target_net, cand_states, all_legal, all_pts, is_term, base_arange, use_bf16=use_bf16
            )

            if has_prev.any():
                p_idx = torch.nonzero(has_prev, as_tuple=False).squeeze(1)
                targets_pack = torch.cat([tgt_p[p_idx], tgt_e[p_idx].unsqueeze(1)], dim=1)  # (N, 57)
                buf.push(prev_afterstate[p_idx], targets_pack)

            # Biten oyunlari sifirla (bir sonraki adimda temiz baslarlar -> ekstra forward PASS YOK!)
            if is_term.any():
                n_done = int(is_term.sum().item())
                games_completed += n_done
                env.reset_masked(is_term)
                has_prev[is_term] = False
                new_is_e, new_tgt = _sample_behavior_targets(n_done, device)
                beh_is_erem[is_term] = new_is_e
                beh_target[is_term] = new_tgt

            # Karisik davranis politikasi secimi (sadece aktif oyunlar icin)
            active = ~is_term
            rem = beh_target - env.scores
            use_e_now = beh_is_erem | (rem <= 0.0)
            idx_k = torch.clamp(((rem + 9.0) // 10.0).long() - 1, 0, NUM_THRESHOLDS - 1)
            q_beh_p = q_p_on[env.arange_B, :, idx_k] + 1e-5 * (all_pts + vals_on[:, :, NUM_THRESHOLDS])
            q_beh = torch.where(use_e_now.unsqueeze(1), q_e_on, q_beh_p)
            q_beh = torch.where(all_legal, q_beh, torch.full_like(q_beh, -1e12))
            greedy_act = q_beh.argmax(dim=1)

            rand_scores = torch.where(
                all_legal,
                torch.rand((args.envs, MAX_CANDIDATES), device=device),
                torch.full((args.envs, MAX_CANDIDATES), -1.0, device=device),
            )
            rand_act = rand_scores.argmax(dim=1)
            chosen_act = torch.where(torch.rand((args.envs,), device=device) < eps, rand_act, greedy_act)

            prev_afterstate = cand_states[env.arange_B, chosen_act].clone()
            has_prev = active.clone()
            env.step(chosen_act, all_pts, top_cid, active)

        # 2) Replay Buffer'dan FP32 maskeli BCE + SmoothL1(beta=0.05) guncellemesi
        if buf.size >= args.batch_size * 8:
            online_net.train()
            for _ in range(args.updates_per_step):
                s_b, t_b = buf.sample(args.batch_size)
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                    pred = online_net(s_b)

                # Kayip hesabi kesin FP32!
                pred_p = pred[:, :NUM_THRESHOLDS].float().clamp(1e-6, 1.0 - 1e-6)
                tgt_p_b = t_b[:, :NUM_THRESHOLDS].float().clamp(0.0, 1.0)
                pred_e = pred[:, NUM_THRESHOLDS].float()
                tgt_e_b = t_b[:, NUM_THRESHOLDS].float()

                # Fiziksel olarak imkansiz olmayan esikler uzerinde kuyruk agirlikli FP32 BCE
                alive_cnt = s_b[:, 0:24].sum(dim=1, keepdim=True) + s_b[:, 24:48].sum(dim=1, keepdim=True)
                max_pts = torch.clamp(torch.floor(alive_cnt / 3.0) * 100.0, 0.0, 560.0)
                valid_w = (thresh_pts <= (max_pts + 1e-4)).float() * tail_weights

                bce_mat = F.binary_cross_entropy(pred_p, tgt_p_b, reduction="none")
                loss_p = (bce_mat * valid_w).sum() / valid_w.sum().clamp(min=1.0)
                loss_e = F.smooth_l1_loss(pred_e / 560.0, tgt_e_b / 560.0, beta=0.02)
                loss = loss_p + 3.0 * loss_e

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(online_net.parameters(), 2.0)
                optimizer.step()

            # Polyak EMA target ag guncellemesi
            with torch.no_grad():
                tau = args.tau
                for p_t, p_o in zip(target_net.parameters(), online_net.parameters()):
                    p_t.mul_(1.0 - tau).add_(p_o, alpha=tau)

        # 3) Periyodik u=6 Exact DP Kalibrasyon + 2.000 Oyun Benchmark + Checkpoint
        if games_completed >= next_eval_games or games_completed >= args.target_games:
            next_eval_games = games_completed + args.eval_every_games
            dt = time.perf_counter() - t_start
            gps = (games_completed - start_games) / max(1e-3, dt)

            cal = evaluate_u6_calibration(online_net, device, cal_data)
            bench = benchmark_v2(
                online_net, device=device, num_games=args.eval_games, seed=42, use_bf16=use_bf16
            )
            g_r = bench["p_gold"]
            s_r = bench["p_silver"]
            e_r = bench["e_rem"]
            p5_r = bench["p_500"]

            print(
                f"[Games {games_completed:8,d}/{args.target_games:,d} | {dt:5.1f}s ({gps:6.0f} g/s) | eps={eps:.2f}] "
                f"Gold={g_r['gold_pct']:5.2f}% | Silv={s_r['silver_plus_pct']:5.2f}% | "
                f"Erem={e_r['avg_score']:5.1f} | 500+={p5_r['p500_pct']:4.2f}% || "
                f"u=6 MAE: P300={cal['mae_p300']:.4f} P400={cal['mae_p400']:.4f} Erem={cal['mae_erem']:.2f}",
                flush=True,
            )

            ckpt_payload = {
                "arch": args.arch,
                "online_state": online_net.state_dict(),
                "target_state": target_net.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "channels": args.channels,
                "blocks": args.blocks,
                "embed_dim": args.embed_dim,
                "step": step,
                "games_completed": games_completed,
                "best_gold_pct": max(best_gold_pct, g_r["gold_pct"]),
                "u6_calibration": cal,
                "benchmark": bench,
            }
            torch.save(ckpt_payload, pth_path)

            if g_r["gold_pct"] > best_gold_pct:
                best_gold_pct = g_r["gold_pct"]
                torch.save(ckpt_payload, best_pth_path)

    # En iyi modeli ONNX disa aktar (web/events/okey/'e otomatik ezmeyiz, once v2 vs v3 karsilastirilir!)
    best_ckpt = torch.load(best_pth_path, map_location="cpu", weights_only=False)
    best_model = build_model(
        best_ckpt.get("arch", args.arch),
        channels=best_ckpt["channels"],
        num_blocks=best_ckpt["blocks"],
        embed_dim=best_ckpt["embed_dim"],
    )
    best_model.load_state_dict(best_ckpt["online_state"])

    onnx_bytes = export_onnx_v2(best_model, onnx_path)

    best_gpu = best_model.to(device)
    final_cal = evaluate_u6_calibration(best_gpu, device, cal_data)
    final_bench = benchmark_v2(best_gpu, device=device, num_games=2000, seed=42, use_bf16=use_bf16)

    report = {
        "version": tag,
        "arch": args.arch,
        "games_completed": games_completed,
        "best_games_completed": best_ckpt["games_completed"],
        "elapsed_sec": round(time.perf_counter() - t_start, 2),
        "params": num_params,
        "onnx_bytes": onnx_bytes,
        "onnx_kb": round(onnx_bytes / 1024.0, 1),
        "u6_exact_dp_mae_1000": final_cal,
        "benchmark_2000_seed42": final_bench,
    }
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print(
        f"\n[{tag} TAMAMLANDI] ONNX: {onnx_path} ({onnx_bytes/1024:.1f} KB)\n"
        f"u=6 Exact DP Kalibrasyon MAE (1000 durum): "
        f"P(>=300)={final_cal['mae_p300']:.4f}, P(>=400)={final_cal['mae_p400']:.4f}, E_rem={final_cal['mae_erem']:.2f} puan\n"
        f"2000 Oyun (Seed=42) Final Sonuclari (Hiyerarsik Fallback):\n"
        f"  p_gold   : Altin={final_bench['p_gold']['gold_pct']:.2f}%, Gumus+={final_bench['p_gold']['silver_plus_pct']:.2f}%, Ort={final_bench['p_gold']['avg_score']:.1f}\n"
        f"  p_silver : Gumus+={final_bench['p_silver']['silver_plus_pct']:.2f}%, Altin={final_bench['p_silver']['gold_pct']:.2f}%, Ort={final_bench['p_silver']['avg_score']:.1f}\n"
        f"  e_rem    : Ort={final_bench['e_rem']['avg_score']:.1f}, Altin={final_bench['e_rem']['gold_pct']:.2f}%, 500+={final_bench['e_rem']['p500_pct']:.2f}%\n"
        f"  p_500    : 500+={final_bench['p_500']['p500_pct']:.2f}%, Altin={final_bench['p_500']['gold_pct']:.2f}%, Ort={final_bench['p_500']['avg_score']:.1f}",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Metin2 Okey v2/v3 GPU Off-Policy 56-Threshold RL")
    parser.add_argument("--arch", type=str, default="v3", choices=["v2", "v3"])
    parser.add_argument("--tag", type=str, default="v3")
    parser.add_argument("--target-games", type=int, default=2500000)
    parser.add_argument("--envs", type=int, default=4096)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--updates-per-step", type=int, default=2)
    parser.add_argument("--buffer-size", type=int, default=600000)
    parser.add_argument("--lr", type=float, default=1.2e-3)
    parser.add_argument("--tau", type=float, default=0.01)
    parser.add_argument("--eps-start", type=float, default=0.25)
    parser.add_argument("--eps-end", type=float, default=0.01)
    parser.add_argument("--channels", type=int, default=64)
    parser.add_argument("--blocks", type=int, default=4)
    parser.add_argument("--embed-dim", type=int, default=192)
    parser.add_argument("--eval-every-games", type=int, default=250000)
    parser.add_argument("--eval-games", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--no-bf16", action="store_true")
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()
