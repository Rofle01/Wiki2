"""Canavar Üçlüsü (Monster Trio) exact Bellman DP engine."""

from .rules import (
    COPIES_PER_SPECIES,
    DECK_SIZE,
    GOLD_MAX_TURNS,
    NUM_SPECIES,
    SILVER_MAX_TURNS,
    MonsterTrioEnv,
    classify_tier,
)
from .solver import (
    ActionEval,
    CanavarUclusuSolver,
    best_action,
    get_solver,
)

__all__ = [
    "COPIES_PER_SPECIES",
    "DECK_SIZE",
    "GOLD_MAX_TURNS",
    "NUM_SPECIES",
    "SILVER_MAX_TURNS",
    "MonsterTrioEnv",
    "classify_tier",
    "ActionEval",
    "CanavarUclusuSolver",
    "best_action",
    "get_solver",
]
