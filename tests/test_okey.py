"""
Metin2 Okey Etkinligi — Regresyon & Matematiksel Dogrulama Test Paketi.
"""

import random
import time
import pytest

from engines.okey.rules import (
    ALL_VALID_COMBOS,
    COLOR_PERMS,
    DECK_SIZE,
    FULL_DECK_MASK,
    GOLD_THRESHOLD,
    HAND_LIMIT,
    SILVER_THRESHOLD,
    THEORETICAL_MAX_SCORE,
    Action,
    OkeyGame,
    canonicalize_pair,
    card_id,
    cards_to_mask,
    chest_tier,
    find_combos_in_hand,
    is_terminal,
    legal_actions,
    mask_to_cards,
    permute_mask_colors,
    popcount,
    score_combo_cards,
)
from engines.okey.endgame_dp import ExactEndgameSolver


# ----------------------------------------------------------------------
# 1. Puan Tablosu & Deste Kurallari
# ----------------------------------------------------------------------
def test_combo_count_and_exact_wiki_scores():
    # 8 ayni sayi + 18 ayni renk seri (3*6) + 144 karisik renk seri (6*(27-3)) = 170
    assert len(ALL_VALID_COMBOS) == 170

    # Ayni sayi (3 farkli renk): 1-1-1=20 .. 8-8-8=90
    for val in range(1, 9):
        c0, c1, c2 = card_id(0, val - 1), card_id(1, val - 1), card_id(2, val - 1)
        assert score_combo_cards(c0, c1, c2) == (val + 1) * 10

    # Ayni renk seri: 1-2-3=50 .. 6-7-8=100
    for col in range(3):
        for start in range(1, 7):
            c0 = card_id(col, start - 1)
            c1 = card_id(col, start)
            c2 = card_id(col, start + 1)
            assert score_combo_cards(c0, c1, c2) == (start + 4) * 10

    # Karisik renk seri: 1-2-3=10 .. 6-7-8=60 (hem 2+1 hem 1+1+1 renk)
    for start in range(1, 7):
        # 3 farkli renk
        assert score_combo_cards(
            card_id(0, start - 1), card_id(1, start), card_id(2, start + 1)
        ) == start * 10
        # 2 ayni + 1 farkli renk
        assert score_combo_cards(
            card_id(0, start - 1), card_id(0, start), card_id(1, start + 1)
        ) == start * 10

    # Gecersiz kombinasyonlar
    assert score_combo_cards(card_id(0, 6), card_id(0, 7), card_id(0, 0)) == 0  # 7-8-1 wrap yok
    assert score_combo_cards(card_id(0, 0), card_id(0, 1), card_id(0, 3)) == 0  # 1-2-4 bosluk
    assert score_combo_cards(card_id(0, 4), card_id(1, 4), card_id(2, 5)) == 0  # 5-5-6
    assert score_combo_cards(card_id(0, 0), card_id(0, 0), card_id(1, 0)) == 0  # duplicate


def test_theoretical_max_560_and_chest_tiers():
    # 3x (6-7-8 ayni renk = 100) + 3x (3-4-5 ayni renk = 70) + (1-1-1 = 20) + (2-2-2 = 30) = 560
    combos = [
        (card_id(0, 5), card_id(0, 6), card_id(0, 7)),
        (card_id(1, 5), card_id(1, 6), card_id(1, 7)),
        (card_id(2, 5), card_id(2, 6), card_id(2, 7)),
        (card_id(0, 2), card_id(0, 3), card_id(0, 4)),
        (card_id(1, 2), card_id(1, 3), card_id(1, 4)),
        (card_id(2, 2), card_id(2, 3), card_id(2, 4)),
        (card_id(0, 0), card_id(1, 0), card_id(2, 0)),
        (card_id(0, 1), card_id(1, 1), card_id(2, 1)),
    ]
    used = 0
    total = 0
    for c0, c1, c2 in combos:
        m = (1 << c0) | (1 << c1) | (1 << c2)
        assert (used & m) == 0
        used |= m
        total += score_combo_cards(c0, c1, c2)
    assert used == FULL_DECK_MASK
    assert total == THEORETICAL_MAX_SCORE == 560

    assert chest_tier(0) == "Bronz"
    assert chest_tier(299) == "Bronz"
    assert chest_tier(300) == "Gumus"
    assert chest_tier(399) == "Gumus"
    assert chest_tier(400) == "Altin"
    assert chest_tier(500) == "Altin"


# ----------------------------------------------------------------------
# 2. Gercek Kural Dogrulugu: Replenishment & Bitis Kurali
# ----------------------------------------------------------------------
def test_game_replenishment_and_termination_rules():
    # Sabit deste sirasi (pop() sondan ceker)
    game = OkeyGame(seed=12345)
    assert popcount(game.hand_mask) == HAND_LIMIT == 5
    assert popcount(game.unseen_mask) == 19
    assert game.used_mask == 0
    assert (game.hand_mask | game.unseen_mask) == FULL_DECK_MASK
    assert (game.hand_mask & game.unseen_mask) == 0

    # Tum oyunu rastgele yasal hamlelerle sonuna kadar oyna
    rng = random.Random(99)
    while not game.done:
        acts = game.get_legal_actions()
        assert len(acts) > 0
        u_before = game.deck_remaining
        act = rng.choice(acts)
        pts, done, drawn = game.step(act)

        if act.kind == "discard":
            assert pts == 0
            assert len(drawn) == min(1, u_before)
        else:
            assert pts > 0
            assert len(drawn) == min(3, u_before)

        # Deste bitmediyse el her zaman 5'e tamamlanir
        if game.deck_remaining > 0:
            assert popcount(game.hand_mask) == HAND_LIMIT
        else:
            assert popcount(game.hand_mask) <= HAND_LIMIT

        # Partition invariant: hand, unseen, used ayrik ve birlesimleri 24 kart
        assert (game.hand_mask & game.unseen_mask) == 0
        assert (game.hand_mask & game.used_mask) == 0
        assert (game.unseen_mask & game.used_mask) == 0
        assert (game.hand_mask | game.unseen_mask | game.used_mask) == FULL_DECK_MASK

    # Oyun bittiginde deste 0 ve elde gecerli 3'lu olmamali
    assert game.unseen_mask == 0
    assert find_combos_in_hand(game.hand_mask) == []


def test_terminal_with_zero_deck_and_combo_in_hand():
    # Deste 0 ama elde R6-R7-R8 var -> oyun henuz bitmemistir, sadece kombo yasaldir
    hand = cards_to_mask([
        card_id(0, 5), card_id(0, 6), card_id(0, 7),
        card_id(1, 0), card_id(2, 0),
    ])
    assert not is_terminal(hand, 0)
    acts = legal_actions(hand, 0)
    assert len(acts) == 1
    assert acts[0].kind == "combo" and acts[0].points == 100

    # Kombo oynandiktan sonra elde 2 kart kalir -> terminal
    next_hand = hand ^ acts[0].mask
    assert is_terminal(next_hand, 0)
    assert legal_actions(next_hand, 0) == []


# ----------------------------------------------------------------------
# 3. S3 Renk Simetrisi Invariance
# ----------------------------------------------------------------------
def test_s3_color_canonicalization_and_dp_invariance():
    rng = random.Random(2026)
    solver = ExactEndgameSolver(max_unseen=6)

    for _ in range(15):
        deck = list(range(DECK_SIZE))
        rng.shuffle(deck)
        hand = cards_to_mask(deck[:5])
        u = rng.randint(0, 4)
        unseen = cards_to_mask(deck[5 : 5 + u])
        score = rng.choice([260, 310, 350, 400])

        base_key = canonicalize_pair(hand, unseen)
        base_vals = solver.evaluate_state_all(hand, unseen, score)

        for perm in COLOR_PERMS:
            p_hand = permute_mask_colors(hand, perm)
            p_unseen = permute_mask_colors(unseen, perm)
            assert canonicalize_pair(p_hand, p_unseen) == base_key

            p_vals = solver.evaluate_state_all(p_hand, p_unseen, score)
            for k in ("e_rem", "p_gold", "p_silver", "p_500"):
                assert p_vals[k] == pytest.approx(base_vals[k], abs=1e-12)


# ----------------------------------------------------------------------
# 4. Exact Endgame DP vs Naive Brute-Force Dogrulamasi (u = 0..3)
# ----------------------------------------------------------------------
def _naive_bruteforce(hand_mask: int, unseen_mask: int, rem_needed: int, mode: str) -> float:
    """Kanoniklestirme, memoization veya budama olmadan saf ozyinelemeli referans."""
    if mode != "e_rem" and rem_needed <= 0:
        return 1.0
    if is_terminal(hand_mask, unseen_mask):
        return 0.0

    best = 0.0
    for act in legal_actions(hand_mask, unseen_mask):
        kept = hand_mask ^ act.mask
        pts = act.points
        next_rem = rem_needed - pts
        if mode != "e_rem" and next_rem <= 0:
            val = 1.0
        elif unseen_mask == 0:
            sub = _naive_bruteforce(kept, 0, next_rem, mode)
            val = (pts + sub) if mode == "e_rem" else sub
        else:
            u_cards = mask_to_cards(unseen_mask)
            need = HAND_LIMIT - popcount(kept)
            k = min(need, len(u_cards))
            if k == len(u_cards):
                sub = _naive_bruteforce(kept | unseen_mask, 0, next_rem, mode)
                val = (pts + sub) if mode == "e_rem" else sub
            else:
                # Tum k'li alt kumeler uzerinden ortalama
                from itertools import combinations
                combos_u = list(combinations(u_cards, k))
                acc = 0.0
                for tup in combos_u:
                    dm = cards_to_mask(tup)
                    acc += _naive_bruteforce(kept | dm, unseen_mask ^ dm, next_rem, mode)
                sub = acc / len(combos_u)
                val = (pts + sub) if mode == "e_rem" else sub

        if val > best:
            best = val
    return best


def test_exact_endgame_matches_naive_bruteforce():
    rng = random.Random(777)
    solver = ExactEndgameSolver(max_unseen=6)

    for u in (0, 1, 2, 3):
        for _ in range(8):
            deck = list(range(DECK_SIZE))
            rng.shuffle(deck)
            hand = cards_to_mask(deck[:5])
            unseen = cards_to_mask(deck[5 : 5 + u])

            # e_rem
            got_e = solver.eval_e_rem(hand, unseen)
            ref_e = _naive_bruteforce(hand, unseen, 0, "e_rem")
            assert got_e == pytest.approx(ref_e, abs=1e-11)

            # Esik olasiliklari (farkli rem_needed degerleri)
            for rem in (0, 30, 60, 100, 150):
                got_t = solver.eval_threshold(hand, unseen, rem)
                ref_t = _naive_bruteforce(hand, unseen, rem, "thresh")
                assert got_t == pytest.approx(ref_t, abs=1e-11)


# ----------------------------------------------------------------------
# 5. Coklu Hedef Farklilasmasi (p_gold vs e_rem) & u=6 Performansi
# ----------------------------------------------------------------------
def test_multi_objective_divergence_safe_gold_vs_greedy_erem():
    """
    Somut coklu-hedef ayrismasi (u = 6, skor = 270):
      - Elde:   R3, B2, B6, B7, Y4
      - Destede: R2, R7, B1, Y2, Y5, Y7
      - p_gold (skor=270): 'At B2' secer -> p_gold = 0.2333 (> 0.2000), e_rem = 122.33
      - e_rem            : 'At R3' secer -> e_rem = 126.00 (> 122.33), p_gold = 0.2000
    """
    hand = cards_to_mask([2, 9, 13, 14, 19])
    unseen = cards_to_mask([1, 6, 8, 17, 20, 22])
    solver = ExactEndgameSolver(max_unseen=6)

    best_gold = solver.best_action(hand, unseen, current_score=270, objective="p_gold")
    best_erem = solver.best_action(hand, unseen, current_score=270, objective="e_rem")

    assert best_gold is not None and best_erem is not None
    assert best_gold.action != best_erem.action
    assert best_gold.p_gold > best_erem.p_gold + 0.02
    assert best_erem.e_rem > best_gold.e_rem + 2.0


def test_custom_objective_endgame_dp():
    """ExactEndgameSolver.rank_actions(..., objective='custom', custom_target=350) testi."""
    hand = cards_to_mask([2, 9, 13, 14, 19])
    unseen = cards_to_mask([1, 6, 8, 17, 20, 22])
    solver = ExactEndgameSolver(max_unseen=6)

    # Skor=220, custom_target=350 -> rem=130 (skor=270, p_gold=400 ile birebir ayni problem!)
    ranked_custom = solver.rank_actions(
        hand, unseen, current_score=220, objective="custom", custom_target=350
    )
    best_gold_ref = solver.best_action(hand, unseen, current_score=270, objective="p_gold")

    assert len(ranked_custom) >= 5
    assert best_gold_ref is not None
    assert ranked_custom[0].action == best_gold_ref.action
    assert ranked_custom[0].p_custom == pytest.approx(best_gold_ref.p_gold, abs=1e-12)


def test_u6_exact_endgame_performance_and_bounds():
    rng = random.Random(42)
    deck = list(range(DECK_SIZE))
    rng.shuffle(deck)
    hand = cards_to_mask(deck[:5])
    unseen = cards_to_mask(deck[5:11])  # u = 6
    assert popcount(unseen) == 6

    solver = ExactEndgameSolver(max_unseen=6)
    t0 = time.perf_counter()
    ranked = solver.rank_actions(hand, unseen, current_score=300, objective="p_gold")
    dt = time.perf_counter() - t0

    assert len(ranked) >= 5  # en az 5 discard hamlesi
    assert dt < 1.5, f"u=6 cozum suresi cok uzun: {dt:.3f}s"

    # Monotoniklik: p_silver >= p_gold >= p_500
    for ev in ranked:
        assert 0.0 <= ev.p_500 <= ev.p_gold + 1e-12
        assert ev.p_gold <= ev.p_silver + 1e-12
        assert ev.p_silver <= 1.0 + 1e-12
        assert 0.0 <= ev.e_rem <= 300.0 + 1e-9  # 11 kartla en fazla 3 kombo = 300 puan


# ----------------------------------------------------------------------
# 6. v2 Dogustan S3 Renk-Simetrik 57-Ciktili Ag, Monotonluk & Vektor Shift
# ----------------------------------------------------------------------
def test_v2_s3_invariance_monotonicity_and_impossible_masking():
    import numpy as np
    import torch
    from engines.okey.model import OkeyS3ValueNetV2, encode_afterstate_v2_np

    torch.manual_seed(0)
    net = OkeyS3ValueNetV2(channels=48, num_blocks=4, embed_dim=160).eval()

    rng = random.Random(314)
    deck = list(range(DECK_SIZE))
    rng.shuffle(deck)
    kept = cards_to_mask(deck[:4])
    unseen = cards_to_mask(deck[4:10])  # n_alive = 10 -> max_combos = 3 -> max_pts = 300

    # 1) 6 renk permutasyonunun tamami birebir ayni (57,) ciktiyi vermeli
    vecs = [
        encode_afterstate_v2_np(permute_mask_colors(kept, p), permute_mask_colors(unseen, p))
        for p in COLOR_PERMS
    ]
    with torch.no_grad():
        out = net(torch.from_numpy(np.stack(vecs, axis=0)))
    assert out.shape == (6, 57)

    base = out[0]
    for i in range(1, 6):
        assert torch.max(torch.abs(out[i] - base)).item() < 1e-4

    # 2) 56 esik kesin monoton: 1 >= P(10) >= P(20) >= ... >= P(560) >= 0
    p56 = base[:56].numpy()
    assert p56[0] <= 1.0 + 1e-6 and p56[-1] >= -1e-6
    assert np.all(np.diff(p56) <= 1e-6), "Monotonluk bozuldu!"

    # 3) Fiziksel ust sinir maskelemesi: n_alive=10 -> max_pts=300 -> k=310..560 (idx 30..55) tam 0.0
    assert np.max(np.abs(p56[30:])) < 1e-6
    assert 0.0 <= base[56].item() <= 300.0 + 1e-5

    # 4) n_alive = 2 (< 3) -> tum 56 esik ve E_rem tam 0.0
    dead_vec = encode_afterstate_v2_np(cards_to_mask([0, 1]), 0)
    with torch.no_grad():
        dead_out = net(torch.from_numpy(dead_vec[None, :]))[0].numpy()
    assert np.max(np.abs(dead_out)) < 1e-6


def test_v2_survival_shift_and_170_bitmask_env():
    import torch
    from engines.okey.train_rl import VectorOkeyEnvV2, shift_survival_vector

    # shift_survival_vector dogrulamasi: r_a = 30 (m_a = 3)
    p_after = torch.linspace(0.95, 0.05, 56).view(1, 1, 56)
    m_a = torch.tensor([[3]], dtype=torch.long)
    base_ar = torch.arange(56, dtype=torch.long)
    q = shift_survival_vector(p_after, m_a, base_ar)[0, 0]
    assert torch.allclose(q[:3], torch.ones(3))
    assert torch.allclose(q[3:], p_after[0, 0, :53])

    # VectorOkeyEnvV2: 170-bitmask yasal kombolar okey/rules.py ile birebir eslesmeli
    env = VectorOkeyEnvV2(16, device=torch.device("cpu"), seed=77)
    cand_states, all_legal, all_pts, is_term, top_cid = env.build_candidates()
    assert cand_states.shape == (16, 15, 48)
    for b in range(16):
        hm = int(env.hand_mask[b].item())
        ref_combos = sorted([pts for _, pts in find_combos_in_hand(hm)], reverse=True)
        got_combos = sorted(
            [int(all_pts[b, 5 + j].item()) for j in range(10) if all_legal[b, 5 + j].item()],
            reverse=True,
        )
        assert got_combos == ref_combos


def test_trained_onnx_v2_parity_and_s3_invariance():
    import os
    import numpy as np
    import onnxruntime as ort
    import torch
    from engines.okey.model import OkeyS3ValueNetV2, encode_afterstate_v2_np

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    onnx_path = os.path.join(root, "artifacts", "okey", "okey_v2.onnx")
    pth_path = os.path.join(root, "artifacts", "okey", "okey_v2_best.pth")
    if not (os.path.exists(onnx_path) and os.path.exists(pth_path)):
        pytest.skip("okey_v2.onnx / okey_v2_best.pth henuz uretilmemis.")

    ckpt = torch.load(pth_path, map_location="cpu", weights_only=False)
    net = OkeyS3ValueNetV2(
        channels=ckpt["channels"], num_blocks=ckpt["blocks"], embed_dim=ckpt["embed_dim"]
    ).eval()
    net.load_state_dict(ckpt["online_state"])

    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])

    rng = random.Random(2026)
    deck = list(range(DECK_SIZE))
    rng.shuffle(deck)
    kept = cards_to_mask(deck[:4])
    unseen = cards_to_mask(deck[4:18])

    batch = np.stack(
        [encode_afterstate_v2_np(permute_mask_colors(kept, p), permute_mask_colors(unseen, p)) for p in COLOR_PERMS],
        axis=0,
    )
    with torch.no_grad():
        pt_out = net(torch.from_numpy(batch)).numpy()
    ort_out = sess.run(None, {"state": batch})[0]

    assert np.max(np.abs(pt_out - ort_out)) < 1e-4
    for i in range(1, 6):
        assert np.max(np.abs(ort_out[i] - ort_out[0])) < 1e-4


# ----------------------------------------------------------------------
# 7. v3 Mimari, Double-Q Izolasyonu & Hiyerarsik Sandik Fallback Testleri
# ----------------------------------------------------------------------
def test_v3_network_s3_monotonicity_and_double_q_isolation():
    import numpy as np
    import torch
    from engines.okey.model import OkeyS3ValueNetV3, encode_afterstate_v2_np
    from engines.okey.train_rl import (
        VectorOkeyEnvV2,
        compute_double_q_targets,
        forward_legal_candidates,
        shift_survival_vector,
    )

    torch.manual_seed(123)
    online = OkeyS3ValueNetV3(channels=64, num_blocks=4, embed_dim=192).eval()
    target = OkeyS3ValueNetV3(channels=64, num_blocks=4, embed_dim=192).eval()

    # 1) S3 degismezlik + 56-esik monotonluk
    rng = random.Random(99)
    deck = list(range(DECK_SIZE))
    rng.shuffle(deck)
    kept = cards_to_mask(deck[:4])
    unseen = cards_to_mask(deck[4:10])
    vecs = [
        encode_afterstate_v2_np(permute_mask_colors(kept, p), permute_mask_colors(unseen, p))
        for p in COLOR_PERMS
    ]
    with torch.no_grad():
        out = online(torch.from_numpy(np.stack(vecs, axis=0)))
    assert out.shape == (6, 57)
    for i in range(1, 6):
        assert torch.max(torch.abs(out[i] - out[0])).item() < 1e-4
    p56 = out[0, :56].numpy()
    assert np.all(np.diff(p56) <= 1e-6)
    assert np.max(np.abs(p56[30:])) < 1e-6  # n_alive=10 -> max 300 puan

    # 2) Double-Q izolasyonu: secici chosen_mask ile tum legal degerlendirme birebir ayni olmali
    env = VectorOkeyEnvV2(12, device=torch.device("cpu"), seed=55)
    cand_states, all_legal, all_pts, is_term, _ = env.build_candidates()
    base_ar = torch.arange(56, dtype=torch.long)

    tgt_p_fast, tgt_e_fast, vals_on, q_p_on, q_e_on = compute_double_q_targets(
        online, target, cand_states, all_legal, all_pts, is_term, base_ar, use_bf16=False
    )

    # Referans: target_net'i TUM legal adaylarda kos
    vals_tgt_full = forward_legal_candidates(target, cand_states, all_legal, use_bf16=False)
    m_a = torch.round(all_pts / 10.0).long().clamp(0, 10)
    q_p_tgt_full = shift_survival_vector(vals_tgt_full[:, :, :56], m_a, base_ar)
    best_a_p = torch.where(all_legal.unsqueeze(2), q_p_on, torch.full_like(q_p_on, -1.0)).argmax(dim=1)
    best_a_e = q_e_on.argmax(dim=1)
    tgt_p_ref = torch.where(
        is_term.unsqueeze(1),
        torch.zeros_like(tgt_p_fast),
        q_p_tgt_full.gather(1, best_a_p.unsqueeze(1)).squeeze(1),
    )
    tgt_e_ref = torch.where(
        is_term,
        torch.zeros_like(tgt_e_fast),
        (all_pts + vals_tgt_full[:, :, 56]).gather(1, best_a_e.unsqueeze(1)).squeeze(1),
    )

    assert torch.max(torch.abs(tgt_p_fast - tgt_p_ref)).item() < 1e-6
    assert torch.max(torch.abs(tgt_e_fast - tgt_e_ref)).item() < 1e-6


def test_hierarchical_chest_fallback():
    from engines.okey.endgame_dp import select_best_index_hierarchical

    # 1) Altin olduyse (max P(>=400) < 1e-3) -> p_silver'a dusmeli!
    cands_dead_gold = [
        {"p_gold": 0.0004, "p_silver": 0.20, "p_500": 0.0, "p_custom": 0.0, "e_rem": 250.0},
        {"p_gold": 0.0001, "p_silver": 0.85, "p_500": 0.0, "p_custom": 0.0, "e_rem": 240.0},
    ]
    assert select_best_index_hierarchical(cands_dead_gold, "p_gold") == 1

    # 2) Gumus garantilendiyse (> 0.999) -> p_gold'a dusmeli!
    cands_safe_silver = [
        {"p_gold": 0.12, "p_silver": 1.0000, "p_500": 0.0, "p_custom": 0.0, "e_rem": 310.0},
        {"p_gold": 0.35, "p_silver": 0.9994, "p_500": 0.0, "p_custom": 0.0, "e_rem": 305.0},
    ]
    assert select_best_index_hierarchical(cands_safe_silver, "p_silver") == 1

    # 3) p_500 esit/olu -> p_gold -> p_silver -> e_rem
    cands_500 = [
        {"p_gold": 0.10, "p_silver": 0.80, "p_500": 0.0002, "p_custom": 0.0, "e_rem": 300.0},
        {"p_gold": 0.25, "p_silver": 0.50, "p_500": 0.0001, "p_custom": 0.0, "e_rem": 290.0},
    ]
    assert select_best_index_hierarchical(cands_500, "p_500") == 1


def test_trained_onnx_v3_parity_and_s3_invariance():
    import os
    import numpy as np
    import onnxruntime as ort
    import torch
    from engines.okey.model import OkeyS3ValueNetV3, encode_afterstate_v2_np

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    onnx_path = os.path.join(root, "artifacts", "okey", "okey_v3.onnx")
    pth_path = os.path.join(root, "artifacts", "okey", "okey_v3_best.pth")
    if not (os.path.exists(onnx_path) and os.path.exists(pth_path)):
        pytest.skip("okey_v3.onnx / okey_v3_best.pth henuz uretilmemis.")

    ckpt = torch.load(pth_path, map_location="cpu", weights_only=False)
    net = OkeyS3ValueNetV3(
        channels=ckpt["channels"], num_blocks=ckpt["blocks"], embed_dim=ckpt["embed_dim"]
    ).eval()
    net.load_state_dict(ckpt["online_state"])

    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])

    rng = random.Random(2026)
    deck = list(range(DECK_SIZE))
    rng.shuffle(deck)
    kept = cards_to_mask(deck[:4])
    unseen = cards_to_mask(deck[4:18])

    batch = np.stack(
        [encode_afterstate_v2_np(permute_mask_colors(kept, p), permute_mask_colors(unseen, p)) for p in COLOR_PERMS],
        axis=0,
    )
    with torch.no_grad():
        pt_out = net(torch.from_numpy(batch)).numpy()
    ort_out = sess.run(None, {"state": batch})[0]

    assert np.max(np.abs(pt_out - ort_out)) < 1e-4
    for i in range(1, 6):
        assert np.max(np.abs(ort_out[i] - ort_out[0])) < 1e-4




