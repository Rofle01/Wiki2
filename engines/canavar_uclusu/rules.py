"""Game rules and deterministic simulation environment for Canavar Üçlüsü."""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

NUM_SPECIES = 9
COPIES_PER_SPECIES = 3
DECK_SIZE = NUM_SPECIES * COPIES_PER_SPECIES  # 27
GOLD_MAX_TURNS = 16
SILVER_MAX_TURNS = 24


def classify_tier(turns: int) -> str:
    """Classify final turn count into reward tier ('gold', 'silver', 'bronze')."""
    if turns <= GOLD_MAX_TURNS:
        return "gold"
    if turns <= SILVER_MAX_TURNS:
        return "silver"
    return "bronze"


@dataclass
class MonsterTrioEnv:
    """Deterministic simulation environment for the 27-card Monster Trio game."""

    seed: int = 0
    deck: List[int] = field(init=False)
    cleared: List[bool] = field(init=False)
    known: List[bool] = field(init=False)
    opened: List[int] = field(init=False)
    turns: int = field(default=0, init=False)
    cleared_count: int = field(default=0, init=False)

    def __post_init__(self) -> None:
        self.reset(self.seed)

    def reset(self, seed: Optional[int] = None) -> None:
        """Reset environment with a deterministic 27-card permutation."""
        if seed is not None:
            self.seed = seed
        rng = random.Random(self.seed)
        self.deck = [
            species
            for species in range(NUM_SPECIES)
            for _ in range(COPIES_PER_SPECIES)
        ]
        rng.shuffle(self.deck)
        self.cleared = [False] * DECK_SIZE
        self.known = [False] * DECK_SIZE
        self.opened = []
        self.turns = 0
        self.cleared_count = 0

    @property
    def done(self) -> bool:
        return self.cleared_count == NUM_SPECIES

    @property
    def step_in_turn(self) -> int:
        return len(self.opened)

    def legal_card_indices(self) -> List[int]:
        """Return all card indices that can be flipped right now."""
        if self.done:
            return []
        opened_set = set(self.opened)
        return [
            i
            for i in range(DECK_SIZE)
            if not self.cleared[i] and i not in opened_set
        ]

    def unknown_card_indices(self) -> List[int]:
        """Return all never-seen closed card indices."""
        if self.done:
            return []
        opened_set = set(self.opened)
        return [
            i
            for i in range(DECK_SIZE)
            if not self.cleared[i] and not self.known[i] and i not in opened_set
        ]

    def known_closed_by_species(self) -> Dict[int, List[int]]:
        """Return {species: [card_indices]} for known, closed, uncleared cards."""
        if self.done:
            return {}
        opened_set = set(self.opened)
        groups: Dict[int, List[int]] = {}
        for i in range(DECK_SIZE):
            if not self.cleared[i] and self.known[i] and i not in opened_set:
                sp = self.deck[i]
                groups.setdefault(sp, []).append(i)
        return groups

    def flip_card(self, card_idx: int) -> Dict[str, object]:
        """Flip a legal card and advance turn/match state."""
        if self.done:
            raise ValueError("Game is already finished.")
        if card_idx < 0 or card_idx >= DECK_SIZE:
            raise ValueError(f"Card index out of range: {card_idx}")
        if self.cleared[card_idx]:
            raise ValueError(f"Card {card_idx} is already cleared.")
        if card_idx in self.opened:
            raise ValueError(f"Card {card_idx} is already open in this turn.")

        species = self.deck[card_idx]
        self.known[card_idx] = True
        self.opened.append(card_idx)

        if len(self.opened) == 3:
            self.turns += 1
            s0, s1, s2 = (self.deck[idx] for idx in self.opened)
            matched = s0 == s1 == s2
            if matched:
                for idx in self.opened:
                    self.cleared[idx] = True
                self.cleared_count += 1
            self.opened.clear()
            return {
                "species": species,
                "turn_ended": True,
                "matched": matched,
                "turns": self.turns,
                "cleared": self.cleared_count,
                "done": self.done,
            }

        return {
            "species": species,
            "turn_ended": False,
            "matched": False,
            "turns": self.turns,
            "cleared": self.cleared_count,
            "done": self.done,
        }

    def canonical_state(self) -> Dict[str, object]:
        """Extract canonical DP state and species-to-group mapping in a single pass."""
        opened_set = set(self.opened)
        opened_species = [self.deck[i] for i in self.opened]
        opened_unique = set(opened_species)

        cleared_per_sp = [0] * NUM_SPECIES
        kc_per_sp = [0] * NUM_SPECIES
        known_by_sp: Dict[int, List[int]] = {}
        unknown_indices: List[int] = []

        for i in range(DECK_SIZE):
            sp = self.deck[i]
            if self.cleared[i]:
                cleared_per_sp[sp] += 1
            elif i not in opened_set:
                if self.known[i]:
                    kc_per_sp[sp] += 1
                    known_by_sp.setdefault(sp, []).append(i)
                else:
                    unknown_indices.append(i)

        known_closed_count: Dict[int, int] = {}
        u = 0
        s1 = 0
        s2 = 0
        s3 = 0
        other_groups: Dict[str, List[int]] = {"s1": [], "s2": [], "s3": []}

        for sp in range(NUM_SPECIES):
            if cleared_per_sp[sp] == COPIES_PER_SPECIES:
                continue
            kc = kc_per_sp[sp]
            known_closed_count[sp] = kc
            if sp in opened_unique:
                continue
            if kc == 0:
                u += 1
            elif kc == 1:
                s1 += 1
                other_groups["s1"].append(sp)
            elif kc == 2:
                s2 += 1
                other_groups["s2"].append(sp)
            elif kc == 3:
                s3 += 1
                other_groups["s3"].append(sp)

        step = len(self.opened)
        if step == 0:
            intra_state: Tuple[object, ...] = ("step0", (u, s1, s2, s3))
            opened_meta: Tuple[object, ...] = ()
        elif step == 1:
            sp_a = opened_species[0]
            intra_state = ("step1", (u, s1, s2, s3), kc_per_sp[sp_a])
            opened_meta = (sp_a,)
        elif step == 2:
            sp_a, sp_b = opened_species[0], opened_species[1]
            if sp_a == sp_b:
                intra_state = ("step2_same", (u, s1, s2, s3), kc_per_sp[sp_a])
                opened_meta = (sp_a,)
            else:
                intra_state = (
                    "step2_diff",
                    (u, s1, s2, s3),
                    kc_per_sp[sp_a],
                    kc_per_sp[sp_b],
                )
                opened_meta = (sp_a, sp_b)
        else:
            raise RuntimeError(f"Invalid step_in_turn={step}")

        return {
            "step": step,
            "turns_used": self.turns,
            "counts": (u, s1, s2, s3),
            "intra_state": intra_state,
            "opened_species": opened_meta,
            "other_groups": other_groups,
            "known_closed_count": known_closed_count,
            "unknown_indices": unknown_indices,
            "known_closed_by_species": known_by_sp,
        }
