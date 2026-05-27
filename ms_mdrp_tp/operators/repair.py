"""
ms_mdrp_tp/operators/repair.py
--------------------------------
Repair operators R1-R3 for MS-MDRP-TP ALNS.
"""

from __future__ import annotations
import random
from typing import List, Tuple, Optional

from ..instance import Instance, Order
from ..solution import Solution, Stop
from ..objective import incremental_cost


TIER_ORDER = {"express": 0, "premium": 1, "normal": 2}


def _best_insertion(sol, order, inst, alpha, beta, gamma, penalty_phi=1e6):
    """Find the best (courier, position) to insert `order`."""
    best_k, best_pos, best_delta = None, 0, float("inf")
    for k in sol.routes:
        route_len = len(sol.routes[k])
        for p in range(route_len + 1):
            delta = incremental_cost(
                sol, order, k, p, inst,
                alpha=alpha, beta=beta, gamma=gamma,
                penalty_phi=penalty_phi)
            if delta < best_delta:
                best_delta, best_k, best_pos = delta, k, p
    return best_k, best_pos, best_delta


def _insert_at(sol, order, courier_id, position):
    pickup   = Stop(order.restaurant_id, order.id, "pickup")
    delivery = Stop(order.customer_id,   order.id, "delivery")
    route = sol.routes[courier_id]
    pos = min(position, len(route))
    route.insert(pos, delivery)
    route.insert(pos, pickup)
    sol._invalidate()


# R1: Greedy Insertion
def greedy_insertion(sol, inst, removed_ids, rng,
                     alpha=1.0, beta=0.5, gamma=0.3):
    order_list = [inst.order_by_id(oid) for oid in removed_ids]
    rng.shuffle(order_list)
    for order in order_list:
        k_star, p_star, _ = _best_insertion(sol, order, inst,
                                             alpha, beta, gamma)
        if k_star is not None:
            _insert_at(sol, order, k_star, p_star)
    return sol


# R2: Priority-First Insertion [NEW]
def priority_first_insertion(sol, inst, removed_ids, rng,
                             alpha=1.0, beta=0.5, gamma=0.3,
                             penalty_phi=1e6):
    orders = [inst.order_by_id(oid) for oid in removed_ids]
    orders.sort(key=lambda o: (TIER_ORDER[o.tier], o.placement_time))
    for order in orders:
        k_star, p_star, _ = _best_insertion(sol, order, inst,
                                             alpha, beta, gamma,
                                             penalty_phi=penalty_phi)
        if k_star is not None:
            _insert_at(sol, order, k_star, p_star)
    return sol


# R3: Regret-k Insertion
def regret_insertion(sol, inst, removed_ids, rng,
                     alpha=1.0, beta=0.5, gamma=0.3, k_regret=3):
    pending = [inst.order_by_id(oid) for oid in removed_ids]
    while pending:
        regret_scores = []
        best_insertions = {}
        for order in pending:
            costs = []
            for k in sol.routes:
                route_len = len(sol.routes[k])
                for p in range(route_len + 1):
                    delta = incremental_cost(sol, order, k, p, inst,
                                             alpha=alpha, beta=beta,
                                             gamma=gamma)
                    costs.append((delta, k, p))
            if not costs:
                continue
            costs.sort(key=lambda x: x[0])
            best_delta, best_k, best_p = costs[0]
            best_insertions[order.id] = (best_k, best_p, best_delta)
            top_k = costs[:k_regret]
            regret = sum(c[0] - best_delta for c in top_k[1:])
            regret_scores.append((order.id, regret, best_delta))
        if not regret_scores:
            break
        regret_scores.sort(key=lambda x: (-x[1], x[2]))
        chosen_id = regret_scores[0][0]
        chosen = next(o for o in pending if o.id == chosen_id)
        k_star, p_star, _ = best_insertions[chosen_id]
        if k_star is not None:
            _insert_at(sol, chosen, k_star, p_star)
        pending = [o for o in pending if o.id != chosen_id]
    return sol


REPAIR_OPERATORS = {
    "R1": greedy_insertion,
    "R2": priority_first_insertion,
    "R3": regret_insertion,
}
