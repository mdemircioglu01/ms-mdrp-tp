"""
ms_mdrp_tp/objective.py
------------------------
Lexicographic objective for MS-MDRP-TP.

Replaces the previous weighted-sum Z = α·Z1 - β·Z2 + γ·Z3 with a
hierarchical 5-level objective:

    Level 1: minimise Z1e   (Express tier total delay)        [hard, top priority]
    Level 2: minimise Z1p   (Premium tier total delay)
    Level 3: maximise Z2    (platform profit; stored as -Z2)
    Level 4: minimise Z3    (courier workload imbalance, L1)
    Level 5: minimise Z1n   (Normal tier total delay)

Comparison uses lex_compare(a, b, eps_e, eps_p), where eps_e and eps_p
allow a small tolerance at the customer-SLA levels. Levels 3-5 are
compared exactly.

Convention: ALL stored levels are minimised. We store -Z2 (negative
profit) so the natural lexicographic ordering points the same way for
every level.
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Optional, Tuple

from .instance import Instance
from .solution import Solution


# ── Lex objective container ──────────────────────────────────────────────────

@dataclass(frozen=True)
class LexObjective:
    """5-level lexicographic objective. All levels are 'minimise'."""
    z1e:    float   # Express delay (sum of d_o for o in Express)
    z1p:    float   # Premium delay
    z2_neg: float   # negative profit (= -Z2), so smaller = more profit
    z3:     float   # workload imbalance
    z1n:    float   # Normal delay

    @property
    def z2(self) -> float:
        """Convenience: return the positive profit value."""
        return -self.z2_neg

    def as_tuple(self) -> Tuple[float, float, float, float, float]:
        return (self.z1e, self.z1p, self.z2_neg, self.z3, self.z1n)

    def __repr__(self) -> str:
        return (f"Lex(Z1e={self.z1e:.3f}, Z1p={self.z1p:.3f}, "
                f"Z2={self.z2:.3f}, Z3={self.z3:.3f}, Z1n={self.z1n:.3f})")


# ── Computation ─────────────────────────────────────────────────────────────

def compute_lex_objective(sol: Solution, inst: Instance) -> LexObjective:
    """
    Compute the 5-tuple lexicographic objective from a solution.

    Notes
    -----
    Z1e, Z1p, Z1n are unweighted sums of tier-specific delays — the tier
    PRIORITY is now encoded by the hierarchical comparison, not by a
    penalty weight. Penalty constants TIER_PENALTY are no longer used
    in the objective (they may still be used inside operators as
    heuristics, but the objective uses raw delays).
    """
    z1e = 0.0; z1p = 0.0; z1n = 0.0

    for o in inst.orders:
        d = sol.delay(o.id, inst)
        if o.tier == "express":
            z1e += d
        elif o.tier == "premium":
            z1p += d
        else:
            z1n += d

    # Profit: fee revenue minus courier operating costs
    fee_revenue = 0.0
    for o in inst.orders:
        k = sol.courier_of(o.id)
        if k is not None:
            fee_revenue += o.fee
    loads = sol.courier_workloads(inst)
    courier_cost = sum(inst.couriers[k].cost_per_min * L
                        for k, L in loads.items())
    z2 = fee_revenue - courier_cost

    # Workload imbalance (L1)
    values = list(loads.values())
    if values:
        L_bar = sum(values) / len(values)
        z3 = sum(abs(L - L_bar) for L in values)
    else:
        z3 = 0.0

    return LexObjective(z1e=z1e, z1p=z1p, z2_neg=-z2, z3=z3, z1n=z1n)


# ── Lexicographic comparison ─────────────────────────────────────────────────

def lex_compare(a: LexObjective, b: LexObjective,
                  eps_e: float = 0.0, eps_p: float = 0.0) -> int:
    """
    Compare two lex objectives. Returns:
        -1 if a < b  (a is strictly better)
         0 if a ≈ b  (indistinguishable at all levels)
        +1 if a > b  (a is strictly worse)

    Tolerances eps_e and eps_p apply ONLY at Levels 1 and 2 (the
    customer-SLA levels). Levels 3-5 are compared exactly.

    Tolerance semantics: if |a.z1e - b.z1e| <= eps_e, levels 1 are
    considered tied and comparison falls through to level 2. Otherwise,
    the smaller value wins.
    """
    # Level 1: Express delay
    if abs(a.z1e - b.z1e) > eps_e:
        return -1 if a.z1e < b.z1e else +1

    # Level 2: Premium delay
    if abs(a.z1p - b.z1p) > eps_p:
        return -1 if a.z1p < b.z1p else +1

    # Level 3: -profit  (smaller stored value = more profit)
    if a.z2_neg != b.z2_neg:
        return -1 if a.z2_neg < b.z2_neg else +1

    # Level 4: imbalance
    if a.z3 != b.z3:
        return -1 if a.z3 < b.z3 else +1

    # Level 5: Normal delay
    if a.z1n != b.z1n:
        return -1 if a.z1n < b.z1n else +1

    return 0


def lex_better(a: LexObjective, b: LexObjective,
                 eps_e: float = 0.0, eps_p: float = 0.0) -> bool:
    """Shortcut: True iff a is strictly better than b."""
    return lex_compare(a, b, eps_e, eps_p) < 0


def lex_better_or_equal(a: LexObjective, b: LexObjective,
                          eps_e: float = 0.0, eps_p: float = 0.0) -> bool:
    """Shortcut: True iff a is better than or indistinguishable from b."""
    return lex_compare(a, b, eps_e, eps_p) <= 0


# ── Hybrid lexicographic comparison (paper formulation) ─────────────────────

def hybrid_lex_compare(a: LexObjective, b: LexObjective,
                         beta: float = 0.5, gamma: float = 0.3,
                         delta: float = 0.1,
                         eps_e: float = 0.0, eps_p: float = 0.0) -> int:
    """
    Three-level hybrid lexicographic comparison.

      Level 1: Z1e (Express delay)       — strict, eps_e tolerance
      Level 2: Z1p (Premium delay)       — strict, eps_p tolerance
      Level 3: weighted scalar  =  -beta*Z2 + gamma*Z3 + delta*Z1n
                                     — compared exactly

    Returns -1 if a is strictly better, 0 if tied, +1 if a is worse.
    This is the comparison used by the hybrid lex MILP and ALNS.
    """
    # Level 1: Express
    if abs(a.z1e - b.z1e) > eps_e:
        return -1 if a.z1e < b.z1e else +1
    # Level 2: Premium
    if abs(a.z1p - b.z1p) > eps_p:
        return -1 if a.z1p < b.z1p else +1
    # Level 3: weighted scalar
    a_l3 = -beta * a.z2 + gamma * a.z3 + delta * a.z1n
    b_l3 = -beta * b.z2 + gamma * b.z3 + delta * b.z1n
    if a_l3 < b_l3 - 1e-9:
        return -1
    if a_l3 > b_l3 + 1e-9:
        return +1
    return 0


def hybrid_lex_deterioration(cand: LexObjective, curr: LexObjective,
                                beta: float = 0.5, gamma: float = 0.3,
                                delta: float = 0.1,
                                eps_e: float = 0.0, eps_p: float = 0.0
                                ) -> Optional[Tuple[int, float]]:
    """
    Same as lex_deterioration but for the 3-level hybrid framework.
    Returns (level, delta) where level ∈ {1, 2, 3}, or None.
    """
    cmp = hybrid_lex_compare(cand, curr, beta, gamma, delta, eps_e, eps_p)
    if cmp <= 0:
        return None

    # Level 1 deterioration?
    if abs(cand.z1e - curr.z1e) > eps_e and cand.z1e > curr.z1e:
        return (1, cand.z1e - curr.z1e)
    # Level 2 deterioration?
    if abs(cand.z1p - curr.z1p) > eps_p and cand.z1p > curr.z1p:
        return (2, cand.z1p - curr.z1p)
    # Level 3 deterioration
    cand_l3 = -beta * cand.z2 + gamma * cand.z3 + delta * cand.z1n
    curr_l3 = -beta * curr.z2 + gamma * curr.z3 + delta * curr.z1n
    return (3, cand_l3 - curr_l3)


# ── Scalar projection for SA acceptance (LEVEL-AWARE) ────────────────────────

def lex_deterioration(cand: LexObjective, curr: LexObjective,
                       eps_e: float = 0.0, eps_p: float = 0.0
                       ) -> Optional[Tuple[int, float]]:
    """
    Identify the FIRST (highest-priority) level at which `cand` is
    strictly worse than `curr`, and by how much. Returns (level, delta)
    where level ∈ {1,2,3,4,5} and delta > 0, or None if `cand` is not
    worse than `curr` at any level.

    This is used by the SA acceptance rule: simulated annealing is
    applied ONLY at the level where deterioration occurs, never crossing
    levels. A worse Z1e can NEVER be accepted no matter the temperature
    (level 1 is a hard hierarchy).
    """
    cmp = lex_compare(cand, curr, eps_e, eps_p)
    if cmp <= 0:
        return None  # cand is better or equal — not deterioration

    # Find the first level where cand > curr
    a_tuple = cand.as_tuple()
    b_tuple = curr.as_tuple()
    eps_tuple = (eps_e, eps_p, 0.0, 0.0, 0.0)

    for level in range(5):
        diff = a_tuple[level] - b_tuple[level]
        if abs(diff) <= eps_tuple[level]:
            continue  # tied at this level, move on
        if diff > 0:
            return (level + 1, diff)
        # diff < 0 — cand is better at this level; can't happen if cmp > 0
        return None

    return None


# ── Incremental cost (for repair operators) ──────────────────────────────────

def incremental_lex_cost(
    sol: Solution,
    order,                       # Order
    courier_id: int,
    position: int,
    inst: Instance,
    eps_e: float = 0.0,
    eps_p: float = 0.0,
) -> Tuple[LexObjective, LexObjective]:
    """
    Evaluate the insertion of `order` into `courier_id`'s route at
    `position`. Returns (new_obj, old_obj). Caller uses lex_compare to
    decide whether the insertion is an improvement.

    Unlike the scalar incremental_cost from the weighted-sum version,
    we return BOTH lex objectives so the caller can compare them
    however it likes (different operators may use different eps).
    """
    from .solution import Stop

    tmp = sol.copy()
    pickup   = Stop(order.restaurant_id, order.id, "pickup")
    delivery = Stop(order.customer_id,   order.id, "delivery")
    route = tmp.routes[courier_id]
    ins_pos = min(position, len(route))
    route.insert(ins_pos, delivery)
    route.insert(ins_pos, pickup)
    tmp._invalidate()

    new_obj = compute_lex_objective(tmp, inst)
    old_obj = compute_lex_objective(sol, inst)
    return new_obj, old_obj
