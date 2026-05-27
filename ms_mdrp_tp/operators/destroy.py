"""
ms_mdrp_tp/operators/destroy.py
--------------------------------
Five destroy operators for the MS-MDRP-TP ALNS.

  D1 - Random Removal
  D2 - Worst Delay Removal
  D3 - Priority-Violation Removal     [NEW: this paper]
  D4 - Related Removal (Shaw 1998)
  D5 - Courier Overload Removal

Each operator returns a list of order_ids that have been removed
from the solution. The solution object is modified in-place.
"""

from __future__ import annotations
import random
from typing import List

from ..instance import Instance, TIER_DEADLINE
from ..solution import Solution


# ── D1: Random Removal ────────────────────────────────────────────────────────

def d1_random_removal(sol: Solution, inst: Instance,
                       q: int, rng: random.Random) -> List[int]:
    assigned = sol.assigned_order_ids()
    if not assigned:
        return []
    q = min(q, len(assigned))
    removed = rng.sample(assigned, q)
    for oid in removed:
        sol.remove_order(oid)
    return removed


# ── D2: Worst Delay Removal ───────────────────────────────────────────────────

def d2_worst_delay(sol: Solution, inst: Instance,
                    q: int, rng: random.Random) -> List[int]:
    """Remove the q orders with the highest tier-weighted delay."""
    assigned = sol.assigned_order_ids()
    if not assigned:
        return []
    scored = []
    for oid in assigned:
        o = inst.order_by_id(oid)
        delay = sol.delay(oid, inst)
        score = o.penalty_weight * delay
        scored.append((score, oid))
    scored.sort(reverse=True)
    q = min(q, len(scored))
    removed = [oid for _, oid in scored[:q]]
    for oid in removed:
        sol.remove_order(oid)
    return removed


# ── D3: Priority-Violation Removal  [OLD version, kept for ablation] ─────────

def d3_priority_violation_OLD(sol: Solution, inst: Instance,
                                q: int, rng: random.Random,
                                lam: float = 0.85) -> List[int]:
    """
    [OLD design — ablation only]
    Remove Express/Premium orders whose delivery time has consumed
    at least `lam` * tier deadline (i.e. at-risk of breaching the SLA),
    then fill up to q with worst-delay orders.

    Found to be redundant under the lex framework (lex itself protects
    Z1e and Z1p, so at-risk Express/Premium orders are rare).
    """
    assigned = sol.assigned_order_ids()
    if not assigned:
        return []

    # V* — at-risk Express/Premium orders
    at_risk: List[int] = []
    for oid in assigned:
        o = inst.order_by_id(oid)
        if o.tier not in ("express", "premium"):
            continue
        t_del = sol.delivery_time(oid, inst)
        if t_del is None:
            continue
        elapsed = t_del - o.placement_time
        if elapsed >= lam * TIER_DEADLINE[o.tier]:
            at_risk.append(oid)

    # Cap V* by q
    if len(at_risk) > q:
        rng.shuffle(at_risk)
        at_risk = at_risk[:q]

    removed = list(at_risk)

    # Fill remainder with worst-delay orders not already chosen
    remaining_slots = q - len(removed)
    if remaining_slots > 0:
        rest = [oid for oid in assigned if oid not in removed]
        scored = []
        for oid in rest:
            o = inst.order_by_id(oid)
            delay = sol.delay(oid, inst)
            score = o.penalty_weight * delay
            scored.append((score, oid))
        scored.sort(reverse=True)
        extra = [oid for _, oid in scored[:remaining_slots]]
        removed.extend(extra)

    for oid in removed:
        sol.remove_order(oid)
    return removed


# ── D3: Workload-Tier Removal  [NEW design] ───────────────────────────────────

TIER_RANK_LOW_FIRST = {"normal": 0, "premium": 1, "express": 2}

def d3_workload_tier(sol: Solution, inst: Instance,
                       q: int, rng: random.Random,
                       lam: float = 0.85   # unused but accepted for API compat
                       ) -> List[int]:
    """
    [NEW design — Workload-Tier Removal]

    Removes q orders from the most heavily loaded courier, prioritising
    LOW-tier orders (Normal first, then Premium, then Express last).

    Rationale: Under the lex framework, Express and Premium tier delays
    are already protected by the hierarchy. The role of a destroy operator
    is to improve Stage 3 (the weighted scalar over profit, balance, and
    Normal delay). Removing Normal orders from an overloaded courier:
      - directly addresses workload imbalance (Z3),
      - frees capacity without disturbing Express positions,
      - lets the repair operators re-route Normals more efficiently.

    If the most loaded courier has fewer than q orders, fill the rest
    from the next most-loaded courier, same tier rule.
    """
    assigned = sol.assigned_order_ids()
    if not assigned:
        return []

    loads = sol.courier_workloads(inst)
    if not loads or all(L < 1e-12 for L in loads.values()):
        # No workload data — fall back to random
        return d1_random_removal(sol, inst, q, rng)

    # Sort couriers by workload, heaviest first
    couriers_sorted = sorted(loads.items(), key=lambda kv: -kv[1])

    removed: List[int] = []
    # Diversification: with 30% probability, take orders RANDOMLY from
    # the most-loaded courier (any tier) instead of strict Normal-first.
    # This breaks the deterministic pattern that can pin the search to
    # a local optimum.
    use_random_tier = rng.random() < 0.30

    for k_star, _load in couriers_sorted:
        if len(removed) >= q:
            break
        orders_on_k = [
            inst.order_by_id(st.order_id)
            for st in sol.routes[k_star]
            if st.stop_type == "pickup" and st.order_id not in removed
        ]
        if not orders_on_k:
            continue
        if use_random_tier:
            rng.shuffle(orders_on_k)
        else:
            # Sort by tier (Normal first, Premium, Express last); tie-break random
            orders_on_k.sort(key=lambda o: (TIER_RANK_LOW_FIRST[o.tier], rng.random()))
        slots = q - len(removed)
        for o in orders_on_k[:slots]:
            removed.append(o.id)

    for oid in removed:
        sol.remove_order(oid)
    return removed


# ── D3v2: Slack-Aware Tier-Crossing Removal  [NEW v2] ─────────────────────────

def d3_slack_aware(sol: Solution, inst: Instance,
                     q: int, rng: random.Random,
                     lam: float = 0.85   # unused, API compat
                     ) -> List[int]:
    """
    [NEW v2 — Slack-Aware Removal]

    Key idea: under lex framework, an Express order with positive slack
    (delivery_time + slack <= deadline) is a "safe" Express — we can
    afford to disturb its courier with a Normal order without breaking
    Z1e. Conversely, a tight Express (low slack) is critical.

    Strategy:
      1. Compute Express slack per courier.
         slack_k = min over Express orders on k: (deadline - delivery_time)
         A courier with high slack has "room" to absorb Normal orders.
      2. Identify the OPPOSITE: couriers with low slack (Express is tight)
         AND high Normal load. From these, remove Normal orders.
      3. The removed Normals will be re-inserted by R2 into the
         high-slack couriers, balancing workload without breaking Express.

    Falls back to D5 (overload removal) if no Express orders exist or
    no clear slack signal.
    """
    assigned = sol.assigned_order_ids()
    if not assigned:
        return []

    express_orders = inst.orders_by_tier("express")
    if not express_orders:
        # No Express → fall back to plain courier overload
        return d5_courier_overload(sol, inst, q, rng)

    # Compute slack per courier (couriers with no Express get infinite slack)
    loads = sol.courier_workloads(inst)
    couriers = list(loads.keys())
    slack: dict = {}
    for k in couriers:
        ex_on_k = [o for o in express_orders
                   if sol.courier_of(o.id) == k]
        if not ex_on_k:
            slack[k] = float("inf")
            continue
        min_slack = float("inf")
        for o in ex_on_k:
            t_del = sol.delivery_time(o.id, inst)
            if t_del is None:
                continue
            s = o.deadline - t_del
            if s < min_slack:
                min_slack = s
        slack[k] = min_slack if min_slack != float("inf") else 0.0

    # Diversification: 30% of the time, behave like D5
    if rng.random() < 0.30:
        return d5_courier_overload(sol, inst, q, rng)

    # Identify the "tight + high load" courier: high load, low slack
    # Combined score = load - slack_bonus
    # Couriers with high slack are LESS likely to be picked (their Express
    # is safe; we don't need to remove orders from them)
    def tightness(k):
        s = slack[k]
        if s == float("inf"):
            return -float("inf")   # no Express, not the target
        # higher load + lower slack → higher tightness
        return loads[k] - 2.0 * s

    couriers_sorted = sorted(couriers, key=tightness, reverse=True)

    removed: List[int] = []
    for k_star in couriers_sorted:
        if len(removed) >= q:
            break
        # Remove Normal orders first (don't touch Express on tight courier!)
        orders_on_k = [
            inst.order_by_id(st.order_id)
            for st in sol.routes[k_star]
            if st.stop_type == "pickup" and st.order_id not in removed
        ]
        if not orders_on_k:
            continue
        # Strictly prefer Normal, then Premium; NEVER Express on tight courier
        orders_on_k.sort(key=lambda o: (TIER_RANK_LOW_FIRST[o.tier], rng.random()))
        slots = q - len(removed)
        for o in orders_on_k[:slots]:
            # Skip Express on a tight courier
            if o.tier == "express" and slack[k_star] < 5.0:
                continue
            removed.append(o.id)

    # If we didn't get enough, fall back to D5
    if len(removed) < q // 2:
        return d5_courier_overload(sol, inst, q, rng)

    for oid in removed:
        sol.remove_order(oid)
    return removed


# Map main name to slack-aware version (the version we'll test)
d3_priority_violation = d3_slack_aware


# ── D4: Related (Shaw) Removal ────────────────────────────────────────────────

def d4_related_removal(sol: Solution, inst: Instance,
                         q: int, rng: random.Random,
                         w1: float = 1.0,    # spatial
                         w2: float = 0.5,    # temporal
                         w3: float = 5.0     # tier mismatch
                         ) -> List[int]:
    """Shaw-style related removal — orders similar to a random seed are removed together."""
    assigned = sol.assigned_order_ids()
    if not assigned:
        return []

    seed_oid = rng.choice(assigned)
    seed = inst.order_by_id(seed_oid)

    scored = []
    for oid in assigned:
        if oid == seed_oid:
            continue
        o = inst.order_by_id(oid)
        spatial  = inst.travel_time[seed.customer_id, o.customer_id]
        temporal = abs(seed.placement_time - o.placement_time)
        tier_mis = 0.0 if seed.tier == o.tier else 1.0
        rel = w1 * spatial + w2 * temporal + w3 * tier_mis
        scored.append((rel, oid))
    scored.sort()  # smallest relatedness distance = most similar
    q = min(q, 1 + len(scored))
    removed = [seed_oid] + [oid for _, oid in scored[:q - 1]]
    for oid in removed:
        sol.remove_order(oid)
    return removed


# ── D5: Courier Overload Removal ──────────────────────────────────────────────

def d5_courier_overload(sol: Solution, inst: Instance,
                          q: int, rng: random.Random) -> List[int]:
    """Pick the most-loaded courier and randomly remove q of its orders."""
    if not sol.routes:
        return []
    loads = sol.courier_workloads(inst)
    if not loads or all(L < 1e-12 for L in loads.values()):
        return d1_random_removal(sol, inst, q, rng)
    k_star = max(loads, key=loads.get)
    pickups = [st.order_id for st in sol.routes[k_star]
               if st.stop_type == "pickup"]
    if not pickups:
        return d1_random_removal(sol, inst, q, rng)
    q = min(q, len(pickups))
    removed = rng.sample(pickups, q)
    for oid in removed:
        sol.remove_order(oid)
    return removed


# ── Registry ──────────────────────────────────────────────────────────────────

DESTROY_OPERATORS = {
    "D1": d1_random_removal,
    "D2": d2_worst_delay,
    "D3": d3_priority_violation,
    "D4": d4_related_removal,
    "D5": d5_courier_overload,
}
