"""Game rules and deterministic simulation environment for Kahin Yarismasi."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Callable

BLACK_CARDS: tuple[int, ...] = (0, 2, 4, 6, 8)
WHITE_CARDS: tuple[int, ...] = (1, 3, 5, 7)
ALL_CARDS: tuple[int, ...] = tuple(range(9))
FULL_MASK: int = (1 << 9) - 1  # 511

STARTER_NPC = "npc"
STARTER_PLAYER = "player"


def card_color(card: int) -> str:
    """Return 'black' for even cards (0,2,4,6,8) and 'white' for odd cards (1,3,5,7)."""
    if not (0 <= card <= 8):
        raise ValueError(f"Invalid card {card}; expected 0..8")
    return "black" if (card & 1) == 0 else "white"


def round_outcome(player_card: int, npc_card: int) -> int:
    """Return +1 if player wins, 0 for draw, -1 if NPC wins."""
    if player_card > npc_card:
        return 1
    if player_card < npc_card:
        return -1
    return 0


def coins(player_score: int, npc_score: int) -> int:
    """End-of-match reward: p + max(0, p - c)."""
    return player_score + max(0, player_score - npc_score)


def mask_to_cards(mask: int) -> tuple[int, ...]:
    """Return sorted tuple of card indices present in a 9-bit mask."""
    return tuple(c for c in range(9) if (mask >> c) & 1)


@dataclass
class GameResult:
    starter: str
    player_score: int
    npc_score: int
    coins: int
    won: bool
    draw: bool
    lost: bool


class KahinEnv:
    """Deterministic single-match environment for Kahin Yarismasi."""

    def __init__(self, starter: str, seed: int) -> None:
        if starter not in (STARTER_NPC, STARTER_PLAYER):
            raise ValueError(f"Invalid starter {starter!r}")
        self.starter = starter
        self.rng = random.Random(seed)
        self.player_mask: int = FULL_MASK
        self.npc_cards: list[int] = list(ALL_CARDS)
        self.player_score: int = 0
        self.npc_score: int = 0
        self.turn: int = 0

    def draw_npc_card(self) -> int:
        """Uniformly pick one remaining NPC card and remove it."""
        idx = self.rng.randrange(len(self.npc_cards))
        return self.npc_cards.pop(idx)

    def apply_round(self, player_card: int, npc_card: int) -> int:
        """Apply a round given both chosen cards and return outcome (+1, 0, -1)."""
        bit = 1 << player_card
        if not (self.player_mask & bit):
            raise ValueError(f"Player card {player_card} not available in mask {self.player_mask}")
        self.player_mask ^= bit
        out = round_outcome(player_card, npc_card)
        if out == 1:
            self.player_score += 1
        elif out == -1:
            self.npc_score += 1
        self.turn += 1
        return out

    def result(self) -> GameResult:
        return GameResult(
            starter=self.starter,
            player_score=self.player_score,
            npc_score=self.npc_score,
            coins=coins(self.player_score, self.npc_score),
            won=self.player_score > self.npc_score,
            draw=self.player_score == self.npc_score,
            lost=self.player_score < self.npc_score,
        )


def simulate_game(
    choose_card_fn: Callable[[dict], int],
    starter: str,
    seed: int,
    on_round_end: Callable[[dict], None] | None = None,
) -> GameResult:
    """Run a full 9-turn game with a stateful or stateless decision callback.

    choose_card_fn receives a state dict:
      - starter: 'npc' | 'player'
      - turn: int (0..8)
      - player_mask: int
      - player_score: int
      - npc_score: int
      - observed_color: str | None ('black'|'white' when starter=='npc', else None)
    """
    env = KahinEnv(starter=starter, seed=seed)
    for turn in range(9):
        if starter == STARTER_NPC:
            npc_card = env.draw_npc_card()
            obs_color = card_color(npc_card)
            player_card = choose_card_fn({
                "starter": starter,
                "turn": turn,
                "player_mask": env.player_mask,
                "player_score": env.player_score,
                "npc_score": env.npc_score,
                "observed_color": obs_color,
            })
            out = env.apply_round(player_card, npc_card)
        else:
            player_card = choose_card_fn({
                "starter": starter,
                "turn": turn,
                "player_mask": env.player_mask,
                "player_score": env.player_score,
                "npc_score": env.npc_score,
                "observed_color": None,
            })
            npc_card = env.draw_npc_card()
            obs_color = card_color(npc_card)
            out = env.apply_round(player_card, npc_card)

        if on_round_end is not None:
            on_round_end({
                "starter": starter,
                "turn": turn,
                "player_card": player_card,
                "observed_color": obs_color,
                "outcome": out,
                "player_score": env.player_score,
                "npc_score": env.npc_score,
                "player_mask": env.player_mask,
            })
    return env.result()
