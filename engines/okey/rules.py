"""
Metin2 Okey Etkinligi (Yaz & Yilbasi) — Tek Dogruluk Kaynagi (Rules & Bitmask Engine).

Deste Yapisi (24 Benzersiz Kart):
  - 3 Renk: 0=Kirmizi (R), 1=Mavi (B), 2=Sari (Y)
  - 8 Sayi: 0..7 -> kart numarasi 1..8 (num = val + 1)
  - card_id = color * 8 + val  (0..23)
  - Bitmask: 24-bit int (renk 0: bit 0..7, renk 1: bit 8..15, renk 2: bit 16..23)

Resmi Wiki Puan Tablosu:
  - Ayni Sayi (3 farkli renk):  1-1-1: 20 ... 8-8-8: 90  -> (num + 1) * 10
  - Ardisik Ayni Renk:          1-2-3: 50 ... 6-7-8: 100 -> (start + 4) * 10
  - Ardisik Karisik Renk:       1-2-3: 10 ... 6-7-8: 60  -> start * 10

Odul Esikleri:
  - < 300: Bronz Okey Sandigi
  - 300..399: Gumus Okey Sandigi
  - >= 400: Altin Okey Sandigi
  - >= 500: Sunucu duyurusu + Liderlik Tablosu
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

NUM_COLORS = 3
NUM_VALUES = 8
DECK_SIZE = NUM_COLORS * NUM_VALUES  # 24
FULL_DECK_MASK = (1 << DECK_SIZE) - 1
HAND_LIMIT = 5

COLOR_NAMES_TR = ("Kirmizi", "Mavi", "Sari")
COLOR_SHORT = ("R", "B", "Y")

BRONZE_MAX = 299
SILVER_THRESHOLD = 300
GOLD_THRESHOLD = 400
ANNOUNCE_THRESHOLD = 500
THEORETICAL_MAX_SCORE = 560

# Tum 6 S3 renk permutasyonu (test & dogrulama icin)
COLOR_PERMS: Tuple[Tuple[int, int, int], ...] = (
    (0, 1, 2),
    (0, 2, 1),
    (1, 0, 2),
    (1, 2, 0),
    (2, 0, 1),
    (2, 1, 0),
)


def card_id(color: int, value_idx: int) -> int:
    """color in 0..2, value_idx in 0..7 (num = value_idx + 1) -> 0..23."""
    return color * NUM_VALUES + value_idx


def card_color(cid: int) -> int:
    return cid // NUM_VALUES


def card_value(cid: int) -> int:
    """1..8 kart numarasi doner."""
    return (cid % NUM_VALUES) + 1


def card_str(cid: int) -> str:
    return f"{COLOR_SHORT[card_color(cid)]}{card_value(cid)}"


def mask_to_cards(mask: int) -> List[int]:
    cards: List[int] = []
    m = mask
    while m:
        lsb = m & -m
        cards.append(lsb.bit_length() - 1)
        m ^= lsb
    return cards


def cards_to_mask(cards: List[int] | Tuple[int, ...]) -> int:
    m = 0
    for c in cards:
        m |= 1 << c
    return m


def popcount(mask: int) -> int:
    return mask.bit_count()


def score_combo_cards(c0: int, c1: int, c2: int) -> int:
    """
    3 farkli kartin (0..23) gecerli bir kombinasyon olup olmadigini kontrol eder.
    Gecerliyse puanini (10..100), degilse 0 doner.
    """
    if c0 == c1 or c1 == c2 or c0 == c2:
        return 0

    col0, val0 = c0 // NUM_VALUES, (c0 % NUM_VALUES) + 1
    col1, val1 = c1 // NUM_VALUES, (c1 % NUM_VALUES) + 1
    col2, val2 = c2 // NUM_VALUES, (c2 % NUM_VALUES) + 1

    # 1) Ayni sayi, 3 farkli renk
    if val0 == val1 == val2:
        # Kartlar benzersiz oldugu icin 3 renk otomatik olarak farklidir
        return (val0 + 1) * 10

    # 2) Ardisik 3 sayi
    # Kucukten buyuge sirala (3 elemanli hizli siralama)
    a, b, c = val0, val1, val2
    if a > b:
        a, b = b, a
    if b > c:
        b, c = c, b
    if a > b:
        a, b = b, a

    if b == a + 1 and c == a + 2:
        if col0 == col1 == col2:
            # Ayni renk seri: 1-2-3=50 .. 6-7-8=100
            return (a + 4) * 10
        # Karisik renk seri: 1-2-3=10 .. 6-7-8=60
        return a * 10

    return 0


# Tum gecerli 3'lu kombinasyonlari onceden uret (tam 170 adet)
# Her eleman: (combo_mask, points, (c0, c1, c2))
ALL_VALID_COMBOS: List[Tuple[int, int, Tuple[int, int, int]]] = []
COMBO_MASK_TO_POINTS: Dict[int, int] = {}

for _c0 in range(DECK_SIZE):
    for _c1 in range(_c0 + 1, DECK_SIZE):
        for _c2 in range(_c1 + 1, DECK_SIZE):
            _pts = score_combo_cards(_c0, _c1, _c2)
            if _pts > 0:
                _m = (1 << _c0) | (1 << _c1) | (1 << _c2)
                ALL_VALID_COMBOS.append((_m, _pts, (_c0, _c1, _c2)))
                COMBO_MASK_TO_POINTS[_m] = _pts


def find_combos_in_hand(hand_mask: int) -> List[Tuple[int, int]]:
    """
    Eldeki kartlardan (en fazla 5 kart) olusturulabilecek tum gecerli 3'lu
    kombinasyonlari [(combo_mask, points), ...] olarak doner (puan azalan sirali).
    """
    cards = mask_to_cards(hand_mask)
    n = len(cards)
    if n < 3:
        return []

    found: List[Tuple[int, int]] = []
    for i in range(n - 2):
        ci = cards[i]
        for j in range(i + 1, n - 1):
            cj = cards[j]
            for k in range(j + 1, n):
                ck = cards[k]
                m = (1 << ci) | (1 << cj) | (1 << ck)
                pts = COMBO_MASK_TO_POINTS.get(m, 0)
                if pts:
                    found.append((m, pts))
    if len(found) > 1:
        found.sort(key=lambda x: (-x[1], x[0]))
    return found


def has_any_combo(hand_mask: int) -> bool:
    """Elde en az 1 gecerli 3'lu kombinasyon var mi?"""
    cards = mask_to_cards(hand_mask)
    n = len(cards)
    if n < 3:
        return False
    for i in range(n - 2):
        bi = 1 << cards[i]
        for j in range(i + 1, n - 1):
            bij = bi | (1 << cards[j])
            for k in range(j + 1, n):
                if (bij | (1 << cards[k])) in COMBO_MASK_TO_POINTS:
                    return True
    return False


def is_terminal(hand_mask: int, unseen_mask: int) -> bool:
    """
    Gercek Metin2 Okey bitis kurali:
      - Destede kart kalmadiysa (unseen_mask == 0) ve elde gecerli 3'lu yoksa oyun biter.
      - Ayrica toplam canli kart < 3 ise (elde < 3 ve deste 0) zaten biter.
    """
    if unseen_mask != 0:
        return False
    return not has_any_combo(hand_mask)


def canonicalize_pair(mask_a: int, mask_b: int) -> int:
    """
    S3 renk simetrisi (3! = 6 permutasyon) altinda (mask_a, mask_b) ciftini
    tekil bir 48-bit kanonik tam sayiya indirger.

    Her renk c in {0, 1, 2} icin 16-bit anahtar:
        key_c = ((mask_a >> 8c) & 0xFF) << 8 | ((mask_b >> 8c) & 0xFF)
    Bu 3 tamsayiyi artan sirada siralamak tum 6 renk permutasyonunu ayni anahtara esler.
    """
    p0 = ((mask_a & 0xFF) << 8) | (mask_b & 0xFF)
    p1 = (((mask_a >> 8) & 0xFF) << 8) | ((mask_b >> 8) & 0xFF)
    p2 = (((mask_a >> 16) & 0xFF) << 8) | ((mask_b >> 16) & 0xFF)

    if p0 > p1:
        p0, p1 = p1, p0
    if p1 > p2:
        p1, p2 = p2, p1
    if p0 > p1:
        p0, p1 = p1, p0

    return (p0 << 32) | (p1 << 16) | p2


def permute_mask_colors(mask: int, perm: Tuple[int, int, int]) -> int:
    """Verilen renk permutasyonunu (old_c -> perm[old_c]) 24-bit maskeye uygular."""
    b0 = mask & 0xFF
    b1 = (mask >> 8) & 0xFF
    b2 = (mask >> 16) & 0xFF
    return (b0 << (perm[0] * 8)) | (b1 << (perm[1] * 8)) | (b2 << (perm[2] * 8))


def chest_tier(score: int) -> str:
    if score >= GOLD_THRESHOLD:
        return "Altin"
    if score >= SILVER_THRESHOLD:
        return "Gumus"
    return "Bronz"


@dataclass(frozen=True)
class Action:
    """
    Okey hamlesi:
      - kind == "combo":   mask = 3 kartin bitmaski, points = 10..100
      - kind == "discard": mask = 1 kartin bitmaski, points = 0
    """
    kind: str  # "combo" | "discard"
    mask: int
    points: int = 0

    @property
    def cards(self) -> List[int]:
        return mask_to_cards(self.mask)

    def label(self) -> str:
        names = "+".join(card_str(c) for c in self.cards)
        if self.kind == "combo":
            return f"Kombo {names} (+{self.points})"
        return f"At {names}"


def legal_actions(hand_mask: int, unseen_mask: int) -> List[Action]:
    """
    Verilen (hand_mask, unseen_mask) durumunda yasal hamleleri doner.
      - Gecerli tum 3'lu kombinasyonlar her zaman yasaldir.
      - Destede en az 1 kart varsa (unseen_mask != 0), eldeki herhangi 1 karti
        sag tikla atmak yasaldir.
      - Destede 0 kart kaldiginda atma hamlesi puan kazandirmaz (yeni kart gelmez);
        elde kombo yoksa oyun biter, kombo varsa sadece kombo hamleleri sunulur.
    """
    actions: List[Action] = []
    for cmask, pts in find_combos_in_hand(hand_mask):
        actions.append(Action(kind="combo", mask=cmask, points=pts))

    if unseen_mask != 0:
        m = hand_mask
        while m:
            lsb = m & -m
            actions.append(Action(kind="discard", mask=lsb, points=0))
            m ^= lsb

    return actions


class OkeyGame:
    """
    Gercek Metin2 Okey kurallarini birebir uygulayan oyun oturumu.
    Deste bitmedigi surece her hamle sonrasi el 5 karta tamamlanir.
    """

    def __init__(self, seed: Optional[int] = None, deck_order: Optional[List[int]] = None):
        if deck_order is not None:
            if len(deck_order) != DECK_SIZE or set(deck_order) != set(range(DECK_SIZE)):
                raise ValueError("deck_order 0..23 kartlarinin tam permutasyonu olmalidir.")
            self._deck = list(deck_order)
        else:
            rng = random.Random(seed)
            self._deck = list(range(DECK_SIZE))
            rng.shuffle(self._deck)

        self.hand_mask: int = 0
        self.unseen_mask: int = FULL_DECK_MASK
        self.used_mask: int = 0
        self.score: int = 0
        self.turn: int = 0
        self.history: List[Tuple[Action, List[int]]] = []

        # Ilk 5 karti cek
        self._draw_up_to_hand_limit()

    def _draw_cards(self, count: int) -> List[int]:
        drawn: List[int] = []
        n = min(count, len(self._deck))
        for _ in range(n):
            cid = self._deck.pop()
            bit = 1 << cid
            self.unseen_mask ^= bit
            self.hand_mask |= bit
            drawn.append(cid)
        return drawn

    def _draw_up_to_hand_limit(self) -> List[int]:
        need = HAND_LIMIT - popcount(self.hand_mask)
        if need <= 0 or not self._deck:
            return []
        return self._draw_cards(need)

    @property
    def deck_remaining(self) -> int:
        return len(self._deck)

    @property
    def done(self) -> bool:
        return is_terminal(self.hand_mask, self.unseen_mask)

    def get_legal_actions(self) -> List[Action]:
        return legal_actions(self.hand_mask, self.unseen_mask)

    def step(self, action: Action) -> Tuple[int, bool, List[int]]:
        """
        Hamleyi uygular, desteden eksigi (5'e kadar) tamamlar.
        Donus: (kazanilan_puan, oyun_bitti_mi, cekilen_kartlar)
        """
        if self.done:
            raise RuntimeError("Oyun zaten bitmis.")
        if (action.mask & self.hand_mask) != action.mask:
            raise ValueError(f"Hamledeki kartlar elde degil: {action}")

        if action.kind == "combo":
            pts = COMBO_MASK_TO_POINTS.get(action.mask, 0)
            if pts <= 0:
                raise ValueError(f"Gecersiz 3'lu kombinasyon: {action}")
            self.hand_mask ^= action.mask
            self.used_mask |= action.mask
            self.score += pts
            drawn = self._draw_up_to_hand_limit()
            self.turn += 1
            self.history.append((action, drawn))
            return pts, self.done, drawn

        if action.kind == "discard":
            if popcount(action.mask) != 1:
                raise ValueError("Discard hamlesi tam 1 kart olmalidir.")
            if self.unseen_mask == 0:
                raise ValueError("Deste bosken kart atma hamlesi anlamsiz/yasak.")
            self.hand_mask ^= action.mask
            self.used_mask |= action.mask
            drawn = self._draw_up_to_hand_limit()
            self.turn += 1
            self.history.append((action, drawn))
            return 0, self.done, drawn

        raise ValueError(f"Bilinmeyen hamle turu: {action.kind}")
