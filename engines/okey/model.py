"""
Metin2 Okey v2 — Dogustan S3 Renk-Simetrik, Skordan Bagimsiz 57-Ciktili Afterstate ValueNet.

Mimari Ozellikleri:
  1. Girdi: state (B, 48) float32 — SKORDAN TAMAMEN BAGIMSIZ!
     - state[:, 0:24]  : kept_mask   (3 renk x 8 sayi)
     - state[:, 24:48] : unseen_mask (3 renk x 8 sayi)
  2. Dogustan S3 Renk-Equivariant Bloklar (S3CardBlock):
     - Sayi ekseninde 1x3 Conv (renkler arasi komsuluk varsayimi YOK)
     - Her sayi sutununda renk ekseni boyunca sum + max pooling -> her renk satirina geri besleme
     - Govde sonunda renk ekseni boyunca sum + max pooling -> tam S3-degismez h_cards
  3. Cikti: values (B, 57) float32 = [P_thresh (56), E_rem (1)]
     - P_thresh (B, 56): k in {10, 20, ..., 560} icin P*(remaining_score >= k).
       57 logit -> imkansiz esikler (k > floor(n_alive/3)*100) softmax oncesi -1e9 maskelenir
       -> FP32 softmax -> ust ucgen MatMul ile ters kumulatif toplam (survival function).
       Boylece 1 >= P(10) >= P(20) >= ... >= P(560) >= 0 mimari olarak %100 garantilenir!
     - E_rem (B, 1): Ayri skaler kafa (P_thresh'ten turetilmez), [0, max_possible_pts].
"""

from __future__ import annotations

import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

INPUT_DIM = 48
NUM_THRESHOLDS = 56  # k = 10, 20, ..., 560
OUTPUT_DIM = NUM_THRESHOLDS + 1  # 57 = [P(10)..P(560), E_rem]


class S3CardBlock(nn.Module):
    """3x8 kart matrisi uzerinde S3 renk-permutasyon equivariant artik blok."""

    def __init__(self, channels: int):
        super().__init__()
        self.conv_val = nn.Conv2d(
            channels, channels, kernel_size=(1, 3), padding=(0, 1), bias=False
        )
        self.gn1 = nn.GroupNorm(8, channels)
        self.conv_mix = nn.Conv2d(channels * 3, channels, kernel_size=1, bias=False)
        self.gn2 = nn.GroupNorm(8, channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.gn1(self.conv_val(x)))
        c_sum = h.sum(dim=2, keepdim=True).expand_as(h)
        c_max = h.max(dim=2, keepdim=True).values.expand_as(h)
        cat = torch.cat([h, c_sum, c_max], dim=1)
        out = self.gn2(self.conv_mix(cat))
        return F.silu(x + out)


class OkeyS3ValueNetV2(nn.Module):
    """
    Skordan bagimsiz, dogustan S3 renk-simetrik 57-ciktili Afterstate ValueNet.
    Cikti: (B, 57) = [P*(>=10), P*(>=20), ..., P*(>=560), E_rem]
    """

    def __init__(self, channels: int = 48, num_blocks: int = 4, embed_dim: int = 160):
        super().__init__()
        self.channels = channels
        self.num_blocks = num_blocks
        self.embed_dim = embed_dim

        # Giris kanallari: [kept, unseen, used, val_pos] = 4 kanal
        self.stem = nn.Sequential(
            nn.Conv2d(4, channels, kernel_size=(1, 3), padding=(0, 1), bias=False),
            nn.GroupNorm(8, channels),
            nn.SiLU(),
        )
        self.blocks = nn.ModuleList([S3CardBlock(channels) for _ in range(num_blocks)])

        pool_dim = channels * 2 * 8 + 2  # sum + max across 3 colors + (unseen/19, kept/5)
        self.card_proj = nn.Sequential(
            nn.Linear(pool_dim, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.SiLU(),
            nn.Linear(embed_dim, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.SiLU(),
        )

        # 1) 57 logit -> softmax -> survival function (56 monoton esik: 10..560)
        self.thresh_logits_head = nn.Sequential(
            nn.Linear(embed_dim, 128),
            nn.SiLU(),
            nn.Linear(128, NUM_THRESHOLDS + 1),  # 57 kovalar: 0, 10, ..., 560
        )

        # 2) Ayri skaler E_rem kafasi (P_thresh'ten turetilmez!)
        self.e_rem_head = nn.Sequential(
            nn.Linear(embed_dim, 64),
            nn.SiLU(),
            nn.Linear(64, 1),
        )

        # Sabit bufferlar (ONNX'te constant olarak gomulur)
        val_pos = torch.linspace(0.0, 1.0, 8).view(1, 1, 1, 8)
        self.register_buffer("val_pos", val_pos, persistent=False)

        # Kova puanlari: [0, 10, 20, ..., 560] -> (1, 57)
        bucket_pts = torch.arange(0, (NUM_THRESHOLDS + 1) * 10, 10, dtype=torch.float32).view(1, -1)
        self.register_buffer("bucket_pts", bucket_pts, persistent=False)

        # Ust ucgen survival matrisi U_T (56, 56): (probs[:, 1:] @ U_T)[:, i] = sum_{j>=i} probs[:, j+1]
        # Yani U_T[j, i] = 1.0 if j >= i else 0.0 (alt ucgen matris!)
        u_t = torch.tril(torch.ones((NUM_THRESHOLDS, NUM_THRESHOLDS), dtype=torch.float32))
        self.register_buffer("surv_mat", u_t, persistent=False)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        """
        state: (B, 48) float32 = [kept_24, unseen_24]
        Donus: (B, 57) float32 = [P(>=10)..P(>=560), E_rem]
        """
        B = state.shape[0]
        kept = state[:, 0:24].view(B, 1, 3, 8)
        unseen = state[:, 24:48].view(B, 1, 3, 8)
        used = torch.clamp(1.0 - kept - unseen, 0.0, 1.0)
        vpos = self.val_pos.to(state.dtype).expand(B, 1, 3, 8)

        x = torch.cat([kept, unseen, used, vpos], dim=1)  # (B, 4, 3, 8)
        x = self.stem(x)
        for blk in self.blocks:
            x = blk(x)

        p_sum = x.sum(dim=2)          # (B, C, 8)
        p_max = x.max(dim=2).values   # (B, C, 8)
        flat = torch.cat([p_sum, p_max], dim=1).reshape(B, -1)

        kept_cnt = state[:, 0:24].sum(dim=1, keepdim=True)
        unseen_cnt = state[:, 24:48].sum(dim=1, keepdim=True)
        scalars = torch.cat([unseen_cnt / 19.0, kept_cnt / 5.0], dim=1)

        h_cards = self.card_proj(torch.cat([flat, scalars], dim=1))

        # Fiziksel ust sinir: floor(n_alive / 3) * 100 (max 560)
        alive_cnt = kept_cnt + unseen_cnt
        max_possible_pts = torch.clamp(torch.floor(alive_cnt / 3.0) * 100.0, 0.0, 560.0)

        # 1) 56 monoton esik (her zaman FP32 softmax + MatMul survival)
        logits = self.thresh_logits_head(h_cards).float()  # (B, 57)
        valid_buckets = self.bucket_pts <= (max_possible_pts.float() + 1e-4)  # (B, 57)
        masked_logits = torch.where(
            valid_buckets, logits, torch.full_like(logits, -1e9)
        )
        probs = F.softmax(masked_logits, dim=-1)  # (B, 57), kova 0 her zaman gecerli
        p_thresh = torch.matmul(probs[:, 1:], self.surv_mat)  # (B, 56)
        p_thresh = torch.clamp(p_thresh, 0.0, 1.0)

        # 2) Ayri skaler E_rem kafasi
        e_rem = torch.sigmoid(self.e_rem_head(h_cards).float()) * max_possible_pts.float()

        return torch.cat([p_thresh, e_rem], dim=1)


def encode_afterstate_v2_np(kept_mask: int, unseen_mask: int) -> np.ndarray:
    """Tek bir afterstate'i skordan bagimsiz (48,) float32 numpy vektorune cevirir."""
    vec = np.zeros(INPUT_DIM, dtype=np.float32)
    for i in range(24):
        if (kept_mask >> i) & 1:
            vec[i] = 1.0
        if (unseen_mask >> i) & 1:
            vec[24 + i] = 1.0
    return vec


def export_onnx_v2(model: OkeyS3ValueNetV2, onnx_path: str) -> int:
    """v2 modeli FP32 ONNX olarak disa aktarir ve byte boyutunu doner."""
    model_cpu = model.to("cpu").eval()
    dummy = torch.zeros((4, INPUT_DIM), dtype=torch.float32)
    os.makedirs(os.path.dirname(os.path.abspath(onnx_path)), exist_ok=True)
    torch.onnx.export(
        model_cpu,
        dummy,
        onnx_path,
        input_names=["state"],
        output_names=["values"],
        dynamic_axes={"state": {0: "batch"}, "values": {0: "batch"}},
        opset_version=17,
        do_constant_folding=True,
    )
    return os.path.getsize(onnx_path)


class OkeyS3ValueNetV3(nn.Module):
    """
    Okey v3 — Genisletilmis Dogustan S3 Renk-Simetrik 57-Ciktili Afterstate ValueNet.
      - Varsayilan kapasite: channels=64, num_blocks=4, embed_dim=192 (~1.6 MB FP32 ONNX)
      - I/O sozlesmesi v2 ile birebir ayni: (B, 48) -> (B, 57) = [P*(10..560), E_rem]
      - Ayri 2 katmanli residual MLP E_rem kafasi (192 -> 128 -> 128 -> 1)
      - 56 esikli maskeleme + softmax + survival MatMul kesinlikle autocast(enabled=False) FP32'de!
    """

    def __init__(self, channels: int = 64, num_blocks: int = 4, embed_dim: int = 192):
        super().__init__()
        self.channels = channels
        self.num_blocks = num_blocks
        self.embed_dim = embed_dim

        self.stem = nn.Sequential(
            nn.Conv2d(4, channels, kernel_size=(1, 3), padding=(0, 1), bias=False),
            nn.GroupNorm(8, channels),
            nn.SiLU(),
        )
        self.blocks = nn.ModuleList([S3CardBlock(channels) for _ in range(num_blocks)])

        pool_dim = channels * 2 * 8 + 2
        self.card_proj = nn.Sequential(
            nn.Linear(pool_dim, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.SiLU(),
            nn.Linear(embed_dim, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.SiLU(),
        )

        # 1) 57 logit -> FP32 softmax -> survival function (56 monoton esik: 10..560)
        self.thresh_logits_head = nn.Sequential(
            nn.Linear(embed_dim, 160),
            nn.LayerNorm(160),
            nn.SiLU(),
            nn.Linear(160, NUM_THRESHOLDS + 1),
        )

        # 2) Ayri 2 katmanli residual MLP E_rem kafasi (192 -> 128 -> 128 -> 1)
        self.e_in = nn.Sequential(
            nn.Linear(embed_dim, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
        )
        self.e_res = nn.Sequential(
            nn.Linear(128, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Linear(128, 128),
            nn.LayerNorm(128),
        )
        self.e_out = nn.Linear(128, 1)

        val_pos = torch.linspace(0.0, 1.0, 8).view(1, 1, 1, 8)
        self.register_buffer("val_pos", val_pos, persistent=False)

        bucket_pts = torch.arange(0, (NUM_THRESHOLDS + 1) * 10, 10, dtype=torch.float32).view(1, -1)
        self.register_buffer("bucket_pts", bucket_pts, persistent=False)

        u_t = torch.tril(torch.ones((NUM_THRESHOLDS, NUM_THRESHOLDS), dtype=torch.float32))
        self.register_buffer("surv_mat", u_t, persistent=False)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        B = state.shape[0]
        kept = state[:, 0:24].view(B, 1, 3, 8)
        unseen = state[:, 24:48].view(B, 1, 3, 8)
        used = torch.clamp(1.0 - kept - unseen, 0.0, 1.0)
        vpos = self.val_pos.to(state.dtype).expand(B, 1, 3, 8)

        x = torch.cat([kept, unseen, used, vpos], dim=1)
        x = self.stem(x)
        for blk in self.blocks:
            x = blk(x)

        p_sum = x.sum(dim=2)
        p_max = x.max(dim=2).values
        flat = torch.cat([p_sum, p_max], dim=1).reshape(B, -1)

        kept_cnt = state[:, 0:24].sum(dim=1, keepdim=True)
        unseen_cnt = state[:, 24:48].sum(dim=1, keepdim=True)
        scalars = torch.cat([unseen_cnt / 19.0, kept_cnt / 5.0], dim=1)

        h_cards = self.card_proj(torch.cat([flat, scalars], dim=1))

        # Kesin FP32 survival + ayri residual E_rem kafasi
        dev_type = state.device.type if state.device.type in ("cuda", "cpu") else "cpu"
        with torch.amp.autocast(device_type=dev_type, enabled=False):
            h_f32 = h_cards.float()
            alive_cnt = (kept_cnt + unseen_cnt).float()
            max_possible_pts = torch.clamp(torch.floor(alive_cnt / 3.0) * 100.0, 0.0, 560.0)

            logits = self.thresh_logits_head(h_f32)
            valid_buckets = self.bucket_pts <= (max_possible_pts + 1e-4)
            masked_logits = torch.where(
                valid_buckets, logits, torch.full_like(logits, -1e9)
            )
            probs = F.softmax(masked_logits, dim=-1)
            p_thresh = torch.clamp(torch.matmul(probs[:, 1:], self.surv_mat), 0.0, 1.0)

            e_h = self.e_in(h_f32)
            e_h = F.silu(e_h + self.e_res(e_h))
            e_rem = torch.sigmoid(self.e_out(e_h)) * max_possible_pts

        return torch.cat([p_thresh, e_rem], dim=1)


def build_model(arch: str, channels: int, num_blocks: int, embed_dim: int) -> nn.Module:
    if arch == "v3":
        return OkeyS3ValueNetV3(channels=channels, num_blocks=num_blocks, embed_dim=embed_dim)
    return OkeyS3ValueNetV2(channels=channels, num_blocks=num_blocks, embed_dim=embed_dim)


export_onnx = export_onnx_v2

