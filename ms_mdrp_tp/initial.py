"""
ms_mdrp_tp/initial.py
----------------------
Initial solution constructor: priority-aware greedy insertion.
"""

from __future__ import annotations
import random
from .instance import Instance
from .solution import Solution, Stop
from .objective import incremental_cost


TIER_ORDER = {"express": 0, "premium": 1, "normal": 2}


def priority_greedy_init(inst: Instance,
                         rng: random.Random = None,
                         alpha: float = 1.0,
                         beta:  float = 0.5,
                         gamma: float = 0.3,
                         penalty_phi: float = 1e6) -> Solution:
    """
    Initial solution: insert orders in tier order
    (Express -> Premium -> Normal), each at its cheapest position.
    """
    if rng is None:
        rng = random.Random(0)

    sol = Solution(n_couriers=len(inst.couriers))
    orders_sorted = sorted(
        inst.orders,
        key=lambda o: (TIER_ORDER[o.tier], o.placement_time))

    for order in orders_sorted:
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

        if best_k is not None:
            pickup   = Stop(order.restaurant_id, order.id, "pickup")
            delivery = Stop(order.customer_id,   order.id, "delivery")
            route = sol.routes[best_k]
            pos = min(best_pos, len(route))
            route.insert(pos, delivery)
            route.insert(pos, pickup)
            sol._invalidate()

    return sol
