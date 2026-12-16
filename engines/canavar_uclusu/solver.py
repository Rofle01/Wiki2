"""Exact canonical Bellman DP solver for Canavar Üçlüsü."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Union

from .rules import GOLD_MAX_TURNS, NUM_SPECIES, SILVER_MAX_TURNS, MonsterTrioEnv

Counts = Tuple[int, int, int, int]  # (u, s1, s2, s3)
IntraState = Tuple[object, ...]
Transition = Tuple[float, object]  # (prob, next_node)

TIE_TOL = 1e-12
INF_TURNS = 1e9


def _add_species(counts: Counts, known_total: int) -> Counts:
    """Increment the bucket corresponding to known_total in {0, 1, 2, 3}."""
    u, s1, s2, s3 = counts
    if known_total == 0:
        return (u + 1, s1, s2, s3)
    if known_total == 1:
        return (u, s1 + 1, s2, s3)
    if known_total == 2:
        return (u, s1, s2 + 1, s3)
    if known_total == 3:
        return (u, s1, s2, s3 + 1)
    raise ValueError(f"Invalid known_total={known_total}")


def iter_all_counts(max_species: int = NUM_SPECIES) -> List[Counts]:
    """Generate all canonical turn-start states (u, s1, s2, s3) with sum <= max_species."""
    states: List[Counts] = []
    for total in range(max_species + 1):
        for u in range(total + 1):
            for s1 in range(total - u + 1):
                for s2 in range(total - u - s1 + 1):
                    s3 = total - u - s1 - s2
                    states.append((u, s1, s2, s3))
    return states


def _unknown_count(counts: Counts) -> int:
    u, s1, s2, _ = counts
    return 3 * u + 2 * s1 + s2


def generate_step0_actions(counts: Counts) -> Dict[str, List[Tuple[float, IntraState]]]:
    """Generate exact legal actions and transitions from a step-0 state."""
    u, s1, s2, s3 = counts
    if u + s1 + s2 + s3 == 0:
        return {}
    actions: Dict[str, List[Tuple[float, IntraState]]] = {}
    n_unk = _unknown_count(counts)
    if n_unk > 0:
        trans: List[Tuple[float, IntraState]] = []
        if u > 0:
            trans.append(((3 * u) / n_unk, ("step1", (u - 1, s1, s2, s3), 0)))
        if s1 > 0:
            trans.append(((2 * s1) / n_unk, ("step1", (u, s1 - 1, s2, s3), 1)))
        if s2 > 0:
            trans.append((s2 / n_unk, ("step1", (u, s1, s2 - 1, s3), 2)))
        actions["FLIP_UNKNOWN"] = trans
    if s1 > 0:
        actions["PICK_KNOWN_S1"] = [(1.0, ("step1", (u, s1 - 1, s2, s3), 0))]
    if s2 > 0:
        actions["PICK_KNOWN_S2"] = [(1.0, ("step1", (u, s1, s2 - 1, s3), 1))]
    if s3 > 0:
        actions["PICK_KNOWN_S3"] = [(1.0, ("step1", (u, s1, s2, s3 - 1), 2))]
    return actions


def generate_step1_actions(
    rem_counts: Counts, kc_a: int
) -> Dict[str, List[Tuple[float, IntraState]]]:
    """Generate exact legal actions and transitions from a step-1 state."""
    u, s1, s2, s3 = rem_counts
    unk_a = 2 - kc_a
    n_unk_rem = _unknown_count(rem_counts) + unk_a
    actions: Dict[str, List[Tuple[float, IntraState]]] = {}

    if n_unk_rem > 0:
        trans: List[Tuple[float, IntraState]] = []
        if u > 0:
            trans.append(
                ((3 * u) / n_unk_rem, ("step2_diff", (u - 1, s1, s2, s3), kc_a, 0))
            )
        if s1 > 0:
            trans.append(
                ((2 * s1) / n_unk_rem, ("step2_diff", (u, s1 - 1, s2, s3), kc_a, 1))
            )
        if s2 > 0:
            trans.append(
                (s2 / n_unk_rem, ("step2_diff", (u, s1, s2 - 1, s3), kc_a, 2))
            )
        if unk_a > 0:
            trans.append(
                (unk_a / n_unk_rem, ("step2_same", (u, s1, s2, s3), kc_a))
            )
        actions["FLIP_UNKNOWN"] = trans

    if kc_a > 0:
        actions["PICK_KNOWN_A"] = [(1.0, ("step2_same", (u, s1, s2, s3), kc_a - 1))]
    if s1 > 0:
        actions["PICK_KNOWN_OTHER_S1"] = [
            (1.0, ("step2_diff", (u, s1 - 1, s2, s3), kc_a, 0))
        ]
    if s2 > 0:
        actions["PICK_KNOWN_OTHER_S2"] = [
            (1.0, ("step2_diff", (u, s1, s2 - 1, s3), kc_a, 1))
        ]
    if s3 > 0:
        actions["PICK_KNOWN_OTHER_S3"] = [
            (1.0, ("step2_diff", (u, s1, s2, s3 - 1), kc_a, 2))
        ]
    return actions


def generate_step2_same_actions(
    rem_counts: Counts, kc_a: int
) -> Dict[str, List[Tuple[float, Counts]]]:
    """Generate exact legal actions and next turn-start transitions from step2_same."""
    u, s1, s2, s3 = rem_counts
    unk_a = 1 - kc_a
    n_unk_rem = _unknown_count(rem_counts) + unk_a
    a_fail_known = 2 + kc_a
    actions: Dict[str, List[Tuple[float, Counts]]] = {}

    if n_unk_rem > 0:
        trans: List[Tuple[float, Counts]] = []
        if unk_a > 0:
            trans.append((unk_a / n_unk_rem, rem_counts))
        if u > 0:
            nxt = _add_species((u - 1, s1 + 1, s2, s3), a_fail_known)
            trans.append(((3 * u) / n_unk_rem, nxt))
        if s1 > 0:
            nxt = _add_species((u, s1 - 1, s2 + 1, s3), a_fail_known)
            trans.append(((2 * s1) / n_unk_rem, nxt))
        if s2 > 0:
            nxt = _add_species((u, s1, s2 - 1, s3 + 1), a_fail_known)
            trans.append((s2 / n_unk_rem, nxt))
        actions["FLIP_UNKNOWN"] = trans

    if kc_a > 0:
        actions["PICK_KNOWN_A"] = [(1.0, rem_counts)]
    if s1 > 0:
        nxt = _add_species(rem_counts, a_fail_known)
        actions["PICK_KNOWN_OTHER_S1"] = [(1.0, nxt)]
    if s2 > 0:
        nxt = _add_species(rem_counts, a_fail_known)
        actions["PICK_KNOWN_OTHER_S2"] = [(1.0, nxt)]
    if s3 > 0:
        nxt = _add_species(rem_counts, a_fail_known)
        actions["PICK_KNOWN_OTHER_S3"] = [(1.0, nxt)]
    return actions


def generate_step2_diff_actions(
    rem_counts: Counts, kc_a: int, kc_b: int
) -> Dict[str, List[Tuple[float, Counts]]]:
    """Generate exact legal actions and next turn-start transitions from step2_diff."""
    u, s1, s2, s3 = rem_counts
    unk_a = 2 - kc_a
    unk_b = 2 - kc_b
    n_unk_rem = _unknown_count(rem_counts) + unk_a + unk_b
    a_base = 1 + kc_a
    b_base = 1 + kc_b
    actions: Dict[str, List[Tuple[float, Counts]]] = {}

    if n_unk_rem > 0:
        trans: List[Tuple[float, Counts]] = []
        if u > 0:
            nxt = _add_species(_add_species((u - 1, s1 + 1, s2, s3), a_base), b_base)
            trans.append(((3 * u) / n_unk_rem, nxt))
        if s1 > 0:
            nxt = _add_species(_add_species((u, s1 - 1, s2 + 1, s3), a_base), b_base)
            trans.append(((2 * s1) / n_unk_rem, nxt))
        if s2 > 0:
            nxt = _add_species(_add_species((u, s1, s2 - 1, s3 + 1), a_base), b_base)
            trans.append((s2 / n_unk_rem, nxt))
        if unk_a > 0:
            nxt = _add_species(_add_species(rem_counts, a_base + 1), b_base)
            trans.append((unk_a / n_unk_rem, nxt))
        if unk_b > 0:
            nxt = _add_species(_add_species(rem_counts, a_base), b_base + 1)
            trans.append((unk_b / n_unk_rem, nxt))
        actions["FLIP_UNKNOWN"] = trans

    base_nxt = _add_species(_add_species(rem_counts, a_base), b_base)
    if kc_a > 0:
        actions["PICK_KNOWN_A"] = [(1.0, base_nxt)]
    if kc_b > 0:
        actions["PICK_KNOWN_B"] = [(1.0, base_nxt)]
    if s1 > 0:
        actions["PICK_KNOWN_OTHER_S1"] = [(1.0, base_nxt)]
    if s2 > 0:
        actions["PICK_KNOWN_OTHER_S2"] = [(1.0, base_nxt)]
    if s3 > 0:
        actions["PICK_KNOWN_OTHER_S3"] = [(1.0, base_nxt)]
    return actions


def generate_intra_actions(intra_state: IntraState) -> Dict[str, List[Tuple[float, object]]]:
    """Dispatch exact legal action generation for any canonical intra-turn state."""
    kind = intra_state[0]
    if kind == "step0":
        return generate_step0_actions(intra_state[1])  # type: ignore[arg-type]
    if kind == "step1":
        return generate_step1_actions(intra_state[1], intra_state[2])  # type: ignore[arg-type]
    if kind == "step2_same":
        return generate_step2_same_actions(intra_state[1], intra_state[2])  # type: ignore[arg-type]
    if kind == "step2_diff":
        return generate_step2_diff_actions(
            intra_state[1], intra_state[2], intra_state[3]  # type: ignore[arg-type]
        )
    raise ValueError(f"Unknown intra-turn state: {intra_state}")


@dataclass(frozen=True)
class ActionEval:
    """Evaluated legal action at a decision node."""

    action: str
    kind: str
    value: object
    species: Optional[int] = None
    card_idx: Optional[int] = None


def _better_gold(a: Tuple[float, float], b: Tuple[float, float]) -> bool:
    if abs(a[0] - b[0]) > TIE_TOL:
        return a[0] > b[0]
    return a[1] > b[1] + TIE_TOL


def _better_silver(
    a: Tuple[float, float, float], b: Tuple[float, float, float]
) -> bool:
    if abs(a[0] - b[0]) > TIE_TOL:
        return a[0] > b[0]
    if abs(a[1] - b[1]) > TIE_TOL:
        return a[1] > b[1]
    return a[2] > b[2] + TIE_TOL


class CanavarUclusuSolver:
    """Exact canonical Bellman DP solver for min_turns, gold (<=16), and silver (<=24)."""

    def __init__(self) -> None:
        t0 = time.perf_counter()

        self.all_counts: List[Counts] = iter_all_counts(NUM_SPECIES)
        self.sid_map: Dict[Counts, int] = {
            c: idx for idx, c in enumerate(self.all_counts)
        }
        self.num_turn_states = len(self.all_counts)  # 715

        # Precompile intra-turn nodes for fast multi-horizon DP
        self._step2_same_nodes: Dict[Tuple[int, int], List[Tuple[str, List[Tuple[float, int]]]]] = {}
        self._step2_diff_nodes: Dict[Tuple[int, int, int], List[Tuple[str, List[Tuple[float, int]]]]] = {}
        self._step1_nodes: Dict[Tuple[int, int], List[Tuple[str, List[Tuple[float, Tuple[str, int, int, int]]]]]] = {}
        self._step0_nodes: List[List[Tuple[str, List[Tuple[float, Tuple[int, int]]]]]] = []

        self._precompile_intra_turn()

        # Solve min_turns
        t_min0 = time.perf_counter()
        self.v_min_turns: List[float] = [0.0] * self.num_turn_states
        self._solve_min_turns()
        self.min_turns_ms = (time.perf_counter() - t_min0) * 1000.0

        # Solve gold (P(total_turns <= 16), tie-break -E[turns])
        t_gold0 = time.perf_counter()
        self.v_gold: List[List[Tuple[float, float]]] = [
            [(0.0, 0.0)] * self.num_turn_states for _ in range(GOLD_MAX_TURNS + 1)
        ]
        self._solve_gold()
        self.gold_ms = (time.perf_counter() - t_gold0) * 1000.0

        # Solve silver (P(total_turns <= 24), tie-break P(<=16), -E[turns])
        t_silver0 = time.perf_counter()
        self.v_silver: List[List[Tuple[float, float, float]]] = [
            [(0.0, 0.0, 0.0)] * self.num_turn_states
            for _ in range(SILVER_MAX_TURNS + 1)
        ]
        self._solve_silver()
        self.silver_ms = (time.perf_counter() - t_silver0) * 1000.0

        self.total_solve_ms = (time.perf_counter() - t0) * 1000.0

        self.num_intra_nodes = (
            len(self._step2_same_nodes)
            + len(self._step2_diff_nodes)
            + len(self._step1_nodes)
            + (self.num_turn_states - 1)
        )

    def _precompile_intra_turn(self) -> None:
        # Build step2_same nodes
        for c in iter_all_counts(NUM_SPECIES - 1):
            sid_rem = self.sid_map[c]
            for kc_a in (0, 1):
                acts = generate_step2_same_actions(c, kc_a)
                compiled = [
                    (name, [(p, self.sid_map[nxt]) for p, nxt in trans])
                    for name, trans in acts.items()
                ]
                self._step2_same_nodes[(sid_rem, kc_a)] = compiled

        # Build step2_diff nodes
        for c in iter_all_counts(NUM_SPECIES - 2):
            sid_rem = self.sid_map[c]
            for kc_a in (0, 1, 2):
                for kc_b in (0, 1, 2):
                    acts = generate_step2_diff_actions(c, kc_a, kc_b)
                    compiled = [
                        (name, [(p, self.sid_map[nxt]) for p, nxt in trans])
                        for name, trans in acts.items()
                    ]
                    self._step2_diff_nodes[(sid_rem, kc_a, kc_b)] = compiled

        # Build step1 nodes
        for c in iter_all_counts(NUM_SPECIES - 1):
            sid_rem = self.sid_map[c]
            for kc_a in (0, 1, 2):
                acts = generate_step1_actions(c, kc_a)
                compiled_s1: List[
                    Tuple[str, List[Tuple[float, Tuple[str, int, int, int]]]]
                ] = []
                for name, trans in acts.items():
                    t_list: List[Tuple[float, Tuple[str, int, int, int]]] = []
                    for p, nxt_intra in trans:
                        if nxt_intra[0] == "step2_same":
                            t_list.append(
                                (p, ("same", self.sid_map[nxt_intra[1]], nxt_intra[2], 0))  # type: ignore[index]
                            )
                        else:
                            t_list.append(
                                (
                                    p,
                                    (
                                        "diff",
                                        self.sid_map[nxt_intra[1]],  # type: ignore[index]
                                        nxt_intra[2],  # type: ignore[arg-type]
                                        nxt_intra[3],  # type: ignore[arg-type]
                                    ),
                                )
                            )
                    compiled_s1.append((name, t_list))
                self._step1_nodes[(sid_rem, kc_a)] = compiled_s1

        # Build step0 nodes aligned with self.all_counts
        for c in self.all_counts:
            acts = generate_step0_actions(c)
            compiled_s0: List[Tuple[str, List[Tuple[float, Tuple[int, int]]]]] = []
            for name, trans in acts.items():
                t_list_s0: List[Tuple[float, Tuple[int, int]]] = [
                    (p, (self.sid_map[nxt_intra[1]], nxt_intra[2]))  # type: ignore[index]
                    for p, nxt_intra in trans
                ]
                compiled_s0.append((name, t_list_s0))
            self._step0_nodes.append(compiled_s0)

    def _solve_min_turns(self) -> None:
        # Topological order: (total_remaining_species, N_unk) ascending
        order = sorted(
            range(self.num_turn_states),
            key=lambda sid: (sum(self.all_counts[sid]), _unknown_count(self.all_counts[sid])),
        )
        v = self.v_min_turns
        v[0] = 0.0

        # Evaluate step2 -> step1 -> step0 per state in topological order
        # Cache step2 and step1 values across states since v[next] is already final
        s2_same_val: Dict[Tuple[int, int], float] = {}
        s2_diff_val: Dict[Tuple[int, int, int], float] = {}
        s1_val: Dict[Tuple[int, int], float] = {}

        for sid in order:
            if sid == 0:
                continue
            # All next states in topological order have strictly smaller (R, N_unk),
            # except exact self-loops (p=1.0 -> sid) which have cost 1 + v[sid] > v[sid].
            best_s0 = INF_TURNS
            for _, trans_s0 in self._step0_nodes[sid]:
                q0 = 0.0
                for p0, s1_key in trans_s0:
                    val_s1 = s1_val.get(s1_key)
                    if val_s1 is None:
                        best_s1 = INF_TURNS
                        for _, trans_s1 in self._step1_nodes[s1_key]:
                            q1 = 0.0
                            for p1, (kind2, sid2, kc_a2, kc_b2) in trans_s1:
                                if kind2 == "same":
                                    k2 = (sid2, kc_a2)
                                    val_s2 = s2_same_val.get(k2)
                                    if val_s2 is None:
                                        best_s2 = INF_TURNS
                                        for _, trans_s2 in self._step2_same_nodes[k2]:
                                            q2 = 0.0
                                            for p2, nxt_sid in trans_s2:
                                                v_nxt = INF_TURNS if nxt_sid == sid else v[nxt_sid]
                                                q2 += p2 * v_nxt
                                            if q2 < best_s2:
                                                best_s2 = q2
                                        val_s2 = best_s2
                                        # Only cache if it didn't depend on self-loop == sid
                                        s2_same_val[k2] = val_s2
                                else:
                                    k2d = (sid2, kc_a2, kc_b2)
                                    val_s2 = s2_diff_val.get(k2d)
                                    if val_s2 is None:
                                        best_s2 = INF_TURNS
                                        for _, trans_s2 in self._step2_diff_nodes[k2d]:
                                            q2 = 0.0
                                            for p2, nxt_sid in trans_s2:
                                                v_nxt = INF_TURNS if nxt_sid == sid else v[nxt_sid]
                                                q2 += p2 * v_nxt
                                            if q2 < best_s2:
                                                best_s2 = q2
                                        val_s2 = best_s2
                                        # Note: if best_s2 used a self-loop on sid, don't poison cache
                                        if val_s2 < INF_TURNS * 0.5:
                                            s2_diff_val[k2d] = val_s2
                                q1 += p1 * val_s2
                            if q1 < best_s1:
                                best_s1 = q1
                        val_s1 = best_s1
                        if val_s1 < INF_TURNS * 0.5:
                            s1_val[s1_key] = val_s1
                    q0 += p0 * val_s1
                if q0 < best_s0:
                    best_s0 = q0
            v[sid] = 1.0 + best_s0

    def _eval_turn_gold(
        self, next_v: List[Tuple[float, float]]
    ) -> List[Tuple[float, float]]:
        """Perform one exact turn backup for gold objective."""
        s2_same_val: Dict[Tuple[int, int], Tuple[float, float]] = {}
        for key, acts in self._step2_same_nodes.items():
            best = (-1.0, -INF_TURNS)
            for _, trans in acts:
                p_sum = 0.0
                neg_e_sum = 0.0
                for p, nxt_sid in trans:
                    np, nne = next_v[nxt_sid]
                    p_sum += p * np
                    neg_e_sum += p * nne
                cand = (p_sum, neg_e_sum)
                if _better_gold(cand, best):
                    best = cand
            s2_same_val[key] = best

        s2_diff_val: Dict[Tuple[int, int, int], Tuple[float, float]] = {}
        for key, acts in self._step2_diff_nodes.items():
            best = (-1.0, -INF_TURNS)
            for _, trans in acts:
                p_sum = 0.0
                neg_e_sum = 0.0
                for p, nxt_sid in trans:
                    np, nne = next_v[nxt_sid]
                    p_sum += p * np
                    neg_e_sum += p * nne
                cand = (p_sum, neg_e_sum)
                if _better_gold(cand, best):
                    best = cand
            s2_diff_val[key] = best

        s1_val: Dict[Tuple[int, int], Tuple[float, float]] = {}
        for key, acts in self._step1_nodes.items():
            best = (-1.0, -INF_TURNS)
            for _, trans in acts:
                p_sum = 0.0
                neg_e_sum = 0.0
                for p, (kind2, sid2, kc_a2, kc_b2) in trans:
                    vp, vne = (
                        s2_same_val[(sid2, kc_a2)]
                        if kind2 == "same"
                        else s2_diff_val[(sid2, kc_a2, kc_b2)]
                    )
                    p_sum += p * vp
                    neg_e_sum += p * vne
                cand = (p_sum, neg_e_sum)
                if _better_gold(cand, best):
                    best = cand
            s1_val[key] = best

        cur_v: List[Tuple[float, float]] = [(1.0, 0.0)] * self.num_turn_states
        for sid in range(1, self.num_turn_states):
            best = (-1.0, -INF_TURNS)
            for _, trans in self._step0_nodes[sid]:
                p_sum = 0.0
                neg_e_sum = 0.0
                for p, s1_key in trans:
                    vp, vne = s1_val[s1_key]
                    p_sum += p * vp
                    neg_e_sum += p * vne
                cand = (p_sum, -1.0 + neg_e_sum)
                if _better_gold(cand, best):
                    best = cand
            cur_v[sid] = best
        return cur_v

    def _solve_gold(self) -> None:
        # Base at turns_used = 16
        base = [(1.0, 0.0)] + [
            (0.0, -self.v_min_turns[sid]) for sid in range(1, self.num_turn_states)
        ]
        self.v_gold[GOLD_MAX_TURNS] = base
        for t in range(GOLD_MAX_TURNS - 1, -1, -1):
            self.v_gold[t] = self._eval_turn_gold(self.v_gold[t + 1])

    def _eval_turn_silver(
        self, next_v: List[Tuple[float, float, float]]
    ) -> List[Tuple[float, float, float]]:
        """Perform one exact turn backup for silver objective."""
        s2_same_val: Dict[Tuple[int, int], Tuple[float, float, float]] = {}
        for key, acts in self._step2_same_nodes.items():
            best = (-1.0, -1.0, -INF_TURNS)
            for _, trans in acts:
                ps = 0.0
                pg = 0.0
                ne = 0.0
                for p, nxt_sid in trans:
                    ns, ng, nne = next_v[nxt_sid]
                    ps += p * ns
                    pg += p * ng
                    ne += p * nne
                cand = (ps, pg, ne)
                if _better_silver(cand, best):
                    best = cand
            s2_same_val[key] = best

        s2_diff_val: Dict[Tuple[int, int, int], Tuple[float, float, float]] = {}
        for key, acts in self._step2_diff_nodes.items():
            best = (-1.0, -1.0, -INF_TURNS)
            for _, trans in acts:
                ps = 0.0
                pg = 0.0
                ne = 0.0
                for p, nxt_sid in trans:
                    ns, ng, nne = next_v[nxt_sid]
                    ps += p * ns
                    pg += p * ng
                    ne += p * nne
                cand = (ps, pg, ne)
                if _better_silver(cand, best):
                    best = cand
            s2_diff_val[key] = best

        s1_val: Dict[Tuple[int, int], Tuple[float, float, float]] = {}
        for key, acts in self._step1_nodes.items():
            best = (-1.0, -1.0, -INF_TURNS)
            for _, trans in acts:
                ps = 0.0
                pg = 0.0
                ne = 0.0
                for p, (kind2, sid2, kc_a2, kc_b2) in trans:
                    vs, vg, vne = (
                        s2_same_val[(sid2, kc_a2)]
                        if kind2 == "same"
                        else s2_diff_val[(sid2, kc_a2, kc_b2)]
                    )
                    ps += p * vs
                    pg += p * vg
                    ne += p * vne
                cand = (ps, pg, ne)
                if _better_silver(cand, best):
                    best = cand
            s1_val[key] = best

        cur_v: List[Tuple[float, float, float]] = [
            (1.0, 1.0, 0.0)
        ] * self.num_turn_states
        for sid in range(1, self.num_turn_states):
            best = (-1.0, -1.0, -INF_TURNS)
            for _, trans in self._step0_nodes[sid]:
                ps = 0.0
                pg = 0.0
                ne = 0.0
                for p, s1_key in trans:
                    vs, vg, vne = s1_val[s1_key]
                    ps += p * vs
                    pg += p * vg
                    ne += p * vne
                cand = (ps, pg, -1.0 + ne)
                if _better_silver(cand, best):
                    best = cand
            cur_v[sid] = best
        return cur_v

    def _solve_silver(self) -> None:
        base = [(1.0, 1.0, 0.0)] + [
            (0.0, 0.0, -self.v_min_turns[sid])
            for sid in range(1, self.num_turn_states)
        ]
        self.v_silver[SILVER_MAX_TURNS] = base
        for t in range(SILVER_MAX_TURNS - 1, -1, -1):
            cur = self._eval_turn_silver(self.v_silver[t + 1])
            # At t == GOLD_MAX_TURNS, only cleared boards (sid == 0) achieve Gold (<=16 turns);
            # propagating backward from this boundary keeps (P_silver, P_gold, -E_turns) Bellman-consistent.
            if t == GOLD_MAX_TURNS:
                cur = [
                    (cur[sid][0], 1.0 if sid == 0 else 0.0, cur[sid][2])
                    for sid in range(self.num_turn_states)
                ]
            self.v_silver[t] = cur

    def root_values(self) -> Dict[str, object]:
        """Return exact analytical root values at initial state (9, 0, 0, 0), t=0."""
        root_sid = self.sid_map[(NUM_SPECIES, 0, 0, 0)]
        return {
            "expected_turns_min_turns": self.v_min_turns[root_sid],
            "gold_prob": self.v_gold[0][root_sid][0],
            "expected_turns_gold": -self.v_gold[0][root_sid][1],
            "silver_plus_prob": self.v_silver[0][root_sid][0],
            "expected_turns_silver": -self.v_silver[0][root_sid][2],
        }

    def _eval_intra_value(
        self,
        intra_state: IntraState,
        turns_used: int,
        objective: str,
        cache: Dict[IntraState, object],
    ) -> object:
        if intra_state in cache:
            return cache[intra_state]

        kind = intra_state[0]
        if kind in ("step2_same", "step2_diff"):
            acts = generate_intra_actions(intra_state)
            best_val = None
            for trans in acts.values():
                val = self._q_end_turn(trans, turns_used + 1, objective)
                if best_val is None or self._is_better(val, best_val, objective):
                    best_val = val
            cache[intra_state] = best_val
            return best_val

        acts = generate_intra_actions(intra_state)
        best_val = None
        for trans in acts.values():
            val = self._q_intra(trans, turns_used, objective, cache)
            if best_val is None or self._is_better(val, best_val, objective):
                best_val = val
        cache[intra_state] = best_val
        return best_val

    def _turn_start_value(self, counts: Counts, next_turns_used: int, objective: str) -> object:
        sid = self.sid_map[counts]
        if objective == "min_turns":
            return self.v_min_turns[sid]
        if objective == "gold":
            if next_turns_used > GOLD_MAX_TURNS:
                return (0.0, -self.v_min_turns[sid]) if sid != 0 else (1.0, 0.0)
            return self.v_gold[next_turns_used][sid]
        if objective == "silver":
            if next_turns_used > SILVER_MAX_TURNS:
                return (0.0, 0.0, -self.v_min_turns[sid]) if sid != 0 else (1.0, 1.0, 0.0)
            return self.v_silver[next_turns_used][sid]
        raise ValueError(f"Unknown objective: {objective}")

    def _q_end_turn(
        self,
        trans: List[Tuple[float, object]],
        next_turns_used: int,
        objective: str,
    ) -> object:
        if objective == "min_turns":
            return 1.0 + sum(
                p * self._turn_start_value(nxt, next_turns_used, objective)  # type: ignore[arg-type, operator]
                for p, nxt in trans
            )
        if objective == "gold":
            p_sum = 0.0
            ne_sum = 0.0
            for p, nxt in trans:
                vp, vne = self._turn_start_value(nxt, next_turns_used, objective)  # type: ignore[arg-type, misc]
                p_sum += p * vp
                ne_sum += p * vne
            return (p_sum, -1.0 + ne_sum)
        if objective == "silver":
            ps = 0.0
            pg = 0.0
            ne = 0.0
            for p, nxt in trans:
                vs, vg, vne = self._turn_start_value(nxt, next_turns_used, objective)  # type: ignore[arg-type, misc]
                ps += p * vs
                pg += p * vg
                ne += p * vne
            return (ps, pg, -1.0 + ne)
        raise ValueError(f"Unknown objective: {objective}")

    def _q_intra(
        self,
        trans: List[Tuple[float, object]],
        turns_used: int,
        objective: str,
        cache: Dict[IntraState, object],
    ) -> object:
        if objective == "min_turns":
            return sum(
                p * self._eval_intra_value(nxt, turns_used, objective, cache)  # type: ignore[arg-type, operator]
                for p, nxt in trans
            )
        if objective == "gold":
            p_sum = 0.0
            ne_sum = 0.0
            for p, nxt in trans:
                vp, vne = self._eval_intra_value(nxt, turns_used, objective, cache)  # type: ignore[arg-type, misc]
                p_sum += p * vp
                ne_sum += p * vne
            return (p_sum, ne_sum)
        if objective == "silver":
            ps = 0.0
            pg = 0.0
            ne = 0.0
            for p, nxt in trans:
                vs, vg, vne = self._eval_intra_value(nxt, turns_used, objective, cache)  # type: ignore[arg-type, misc]
                ps += p * vs
                pg += p * vg
                ne += p * vne
            return (ps, pg, ne)
        raise ValueError(f"Unknown objective: {objective}")

    @staticmethod
    def _is_better(a: object, b: object, objective: str) -> bool:
        if objective == "min_turns":
            return float(a) < float(b) - TIE_TOL  # type: ignore[arg-type]
        if objective == "gold":
            return _better_gold(a, b)  # type: ignore[arg-type]
        if objective == "silver":
            return _better_silver(a, b)  # type: ignore[arg-type]
        raise ValueError(f"Unknown objective: {objective}")

    def best_action(
        self,
        board_state: Union[MonsterTrioEnv, Dict[str, object]],
        objective: str = "gold",
    ) -> Dict[str, object]:
        """Return optimal action and exact values for all legal actions at current step."""
        if objective not in ("min_turns", "gold", "silver"):
            raise ValueError(f"Unsupported objective: {objective}")

        state = (
            board_state.canonical_state()
            if isinstance(board_state, MonsterTrioEnv)
            else board_state
        )

        intra_state: IntraState = state["intra_state"]  # type: ignore[assignment]
        turns_used = int(state["turns_used"])  # type: ignore[arg-type]
        acts = generate_intra_actions(intra_state)
        if not acts:
            raise ValueError("No legal actions: game is already finished.")

        cache: Dict[IntraState, object] = {}
        is_step2 = intra_state[0] in ("step2_same", "step2_diff")

        other_groups: Dict[str, List[int]] = state.get("other_groups", {})  # type: ignore[assignment]
        opened_species: Tuple[int, ...] = state.get("opened_species", ())  # type: ignore[assignment]
        unknown_indices: List[int] = state.get("unknown_indices", [])  # type: ignore[assignment]
        known_by_sp: Dict[int, List[int]] = state.get("known_closed_by_species", {})  # type: ignore[assignment]

        evaluated: List[ActionEval] = []
        for action_name, trans in acts.items():
            if is_step2:
                val = self._q_end_turn(trans, turns_used + 1, objective)
            else:
                val = self._q_intra(trans, turns_used, objective, cache)

            sp: Optional[int] = None
            card_idx: Optional[int] = None
            kind = "FLIP_UNKNOWN" if action_name == "FLIP_UNKNOWN" else "PICK_KNOWN"

            if kind == "FLIP_UNKNOWN":
                if unknown_indices:
                    card_idx = unknown_indices[0]
            else:
                if action_name in ("PICK_KNOWN_S1", "PICK_KNOWN_OTHER_S1"):
                    sp = other_groups.get("s1", [None])[0]
                elif action_name in ("PICK_KNOWN_S2", "PICK_KNOWN_OTHER_S2"):
                    sp = other_groups.get("s2", [None])[0]
                elif action_name in ("PICK_KNOWN_S3", "PICK_KNOWN_OTHER_S3"):
                    sp = other_groups.get("s3", [None])[0]
                elif action_name == "PICK_KNOWN_A" and len(opened_species) >= 1:
                    sp = opened_species[0]
                elif action_name == "PICK_KNOWN_B" and len(opened_species) >= 2:
                    sp = opened_species[1]

                if sp is not None and sp in known_by_sp and known_by_sp[sp]:
                    card_idx = known_by_sp[sp][0]

            evaluated.append(
                ActionEval(
                    action=action_name,
                    kind=kind,
                    value=val,
                    species=sp,
                    card_idx=card_idx,
                )
            )

        best_eval = evaluated[0]
        for ev in evaluated[1:]:
            if self._is_better(ev.value, best_eval.value, objective):
                best_eval = ev

        # Sort evaluated best-first
        def sort_key(ev: ActionEval) -> object:
            if objective == "min_turns":
                return ev.value
            if objective == "gold":
                vp, vne = ev.value  # type: ignore[misc]
                return (-vp, -vne)
            vs, vg, vne = ev.value  # type: ignore[misc]
            return (-vs, -vg, -vne)

        evaluated_sorted = sorted(evaluated, key=sort_key)

        return {
            "action": best_eval.action,
            "kind": best_eval.kind,
            "species": best_eval.species,
            "card_idx": best_eval.card_idx,
            "value": best_eval.value,
            "actions": [
                {
                    "action": ev.action,
                    "kind": ev.kind,
                    "species": ev.species,
                    "card_idx": ev.card_idx,
                    "value": ev.value,
                }
                for ev in evaluated_sorted
            ],
        }


_SOLVER_SINGLETON: Optional[CanavarUclusuSolver] = None


def get_solver() -> CanavarUclusuSolver:
    """Return cached singleton CanavarUclusuSolver instance."""
    global _SOLVER_SINGLETON
    if _SOLVER_SINGLETON is None:
        _SOLVER_SINGLETON = CanavarUclusuSolver()
    return _SOLVER_SINGLETON


def best_action(
    board_state: Union[MonsterTrioEnv, Dict[str, object]],
    objective: str = "gold",
) -> Dict[str, object]:
    """Convenience wrapper around get_solver().best_action()."""
    return get_solver().best_action(board_state, objective=objective)
