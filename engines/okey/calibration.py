"""
Metin2 Okey — Zero-Noise Validation: 1,000 Fixed u=6 Exact DP Calibration Set.

Computes exact P*(>=300), P*(>=400), and E_rem values for 1,000 fixed random
u=6 afterstates using engines/okey/endgame_dp.py and caches them to
engines/okey/u6_calibration_1000.npz. During training, model predictions are
evaluated against these exact ground-truth values via MAE.
"""

from __future__ import annotations

import os
import random
import sys
import time
from pathlib import Path
from typing import Dict

import numpy as np
import torch

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from engines.okey.endgame_dp import ExactEndgameSolver
from engines.okey.model import encode_afterstate_v2_np
from engines.okey.rules import DECK_SIZE, cards_to_mask

DEFAULT_CAL_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "u6_calibration_1000.npz"
)


def build_or_load_u6_calibration(
    npz_path: str = DEFAULT_CAL_PATH,
    num_states: int = 1000,
    seed: int = 202601,
) -> Dict[str, np.ndarray]:
    if os.path.exists(npz_path):
        data = np.load(npz_path)
        if len(data["scores"]) == num_states:
            return {k: data[k] for k in data.files}

    print(f"[Calibration] {num_states} sabit u=6 Exact DP durumu uretiliyor...", flush=True)
    t0 = time.perf_counter()
    rng = random.Random(seed)
    score_choices = [160, 180, 200, 220, 240, 260, 280, 300, 320, 340]

    states = np.zeros((num_states, 48), dtype=np.float32)
    scores = np.zeros((num_states,), dtype=np.int32)
    true_e_rem = np.zeros((num_states,), dtype=np.float32)
    true_p_300 = np.zeros((num_states,), dtype=np.float32)
    true_p_400 = np.zeros((num_states,), dtype=np.float32)

    for i in range(num_states):
        deck = list(range(DECK_SIZE))
        rng.shuffle(deck)
        # %65 post-discard (4 kart elde), %35 post-combo (2 kart elde), 6 kart destede
        k_kept = 4 if (i % 20) < 13 else 2
        kept = cards_to_mask(deck[:k_kept])
        unseen = cards_to_mask(deck[k_kept : k_kept + 6])
        sc = rng.choice(score_choices)

        solver = ExactEndgameSolver(max_unseen=6)
        e_val = solver._solve_e_after(kept, unseen)
        p300 = solver._solve_t_after(kept, unseen, max(0, 300 - sc))
        p400 = solver._solve_t_after(kept, unseen, max(0, 400 - sc))

        states[i] = encode_afterstate_v2_np(kept, unseen)
        scores[i] = sc
        true_e_rem[i] = e_val
        true_p_300[i] = p300
        true_p_400[i] = p400

        if (i + 1) % 250 == 0:
            print(f"  -> {i+1}/{num_states} ({time.perf_counter()-t0:.1f}s)", flush=True)

    os.makedirs(os.path.dirname(os.path.abspath(npz_path)), exist_ok=True)
    np.savez_compressed(
        npz_path,
        states=states,
        scores=scores,
        true_e_rem=true_e_rem,
        true_p_300=true_p_300,
        true_p_400=true_p_400,
    )
    print(f"[Calibration] Kaydedildi: {npz_path} ({time.perf_counter()-t0:.1f}s)", flush=True)
    return {
        "states": states,
        "scores": scores,
        "true_e_rem": true_e_rem,
        "true_p_300": true_p_300,
        "true_p_400": true_p_400,
    }


def _lookup_prob_from_56(p_thresh: np.ndarray, rem_needed: np.ndarray) -> np.ndarray:
    """
    p_thresh: (N, 56) -> index j = (k//10 - 1) for k in 10..560
    rem_needed: (N,) int32 -> max(0, target - score)
    """
    out = np.zeros(len(rem_needed), dtype=np.float32)
    for i, rem in enumerate(rem_needed):
        if rem <= 0:
            out[i] = 1.0
        elif rem > 560:
            out[i] = 0.0
        else:
            idx = (int(rem) + 9) // 10 - 1
            out[i] = p_thresh[i, idx]
    return out


@torch.no_grad()
def evaluate_u6_calibration(
    model: torch.nn.Module,
    device: torch.device,
    cal_data: Dict[str, np.ndarray],
) -> Dict[str, float]:
    """Modelin 1.000 sabit u=6 Exact DP durumundaki MAE hatalarini doner."""
    was_training = model.training
    model.eval()

    x = torch.from_numpy(cal_data["states"]).to(device)
    out = model(x).float().cpu().numpy()  # (N, 57)
    p_thresh = out[:, :56]
    e_pred = out[:, 56]

    scores = cal_data["scores"]
    p300_pred = _lookup_prob_from_56(p_thresh, np.maximum(0, 300 - scores))
    p400_pred = _lookup_prob_from_56(p_thresh, np.maximum(0, 400 - scores))

    # Fiziksel ust sinir: floor((kept + unseen) / 3) * 100
    alive_cnt = cal_data["states"][:, 0:24].sum(axis=1) + cal_data["states"][:, 24:48].sum(axis=1)
    max_possible = np.minimum(560.0, np.floor(alive_cnt / 3.0) * 100.0)

    nt300 = (scores < 300) & ((300 - scores) <= max_possible)
    nt400 = (scores < 400) & ((400 - scores) <= max_possible)

    err300 = np.abs(p300_pred - cal_data["true_p_300"])
    err400 = np.abs(p400_pred - cal_data["true_p_400"])

    res = {
        "mae_p300": float(np.mean(err300)),
        "mae_p400": float(np.mean(err400)),
        "mae_p300_nontrivial": float(np.mean(err300[nt300])) if np.any(nt300) else 0.0,
        "mae_p400_nontrivial": float(np.mean(err400[nt400])) if np.any(nt400) else 0.0,
        "mae_erem": float(np.mean(np.abs(e_pred - cal_data["true_e_rem"]))),
    }
    if was_training:
        model.train()
    return res


if __name__ == "__main__":
    build_or_load_u6_calibration()
