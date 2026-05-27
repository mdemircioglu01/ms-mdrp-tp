"""
ms_mdrp_tp/initial_lex.py
--------------------------
Priority-aware greedy initial solution under the hybrid lex objective.

Orders are inserted in tier order (Express -> Premium -> Normal), each at
the position that minimises the LEX objective (compared via lex_compare).
"""

from __future__ import annotations
import random
from .instance import Instance
from .solution import Solution, Stop
from .objective_lex import (
    LexObjective, compute_lex_objective,
    lex_compare, hybrid_lex_compare, incremental_lex_cost,
)


TIER_ORDER = {"express": 0, "premium": 1, "normal": 2}


def _level3_scalar(obj: LexObjective, beta: float, gamma: float,
                    delta: float) -> float:
    return -beta * obj.z2 + gamma * obj.z3 + delta * obj.z1n


def priority_greedy_init_lex(
    inst: Instance,
    rng: random.Random = None,
    beta:  float = 0.5,
    gamma: float = 0.3,
    delta: float = 0.1,
    eps_e: float = 0.0,
    eps_p: float = 0.0,
    penalty_phi: float = 1e6,
) -> Solution:
    """
    Build an initial solution by inserting orders in tier order
    (Express -> Premium -> Normal). For each order, try every (courier,
    position) and pick the one whose resulting LEX objective is best.

    Selection rule (for the *insertion* search, not for the overall ALNS):
      - First, prefer any insertion that does NOT increase Z1e (Express
        delay). If none exists, prefer the smallest Z1e increase.
      - Among those tied on Z1e, prefer smallest Z1p.
      - Among those tied on Z1p, prefer smallest Level-3 scalar.
    This is exactly lex_compare with eps_e, eps_p applied at the first
    two levels.
    """
    if rng is None:
        rng = random.Random(0)

    sol = Solution(n_couriers=len(inst.couriers))

    # Sort orders: Express first, then Premium, then Normal; within tier
    # by placement_time (FIFO).
    orders_sorted = sorted(
        inst.orders,
        key=lambda o: (TIER_ORDER[o.tier], o.placement_time))

    for order in orders_sorted:
        best_k, best_pos, best_new_obj = None, 0, None

        for k in sol.routes:
            route_len = len(sol.routes[k])
            for p in range(route_len + 1):
                new_obj, _old_obj = incremental_lex_cost(
                    sol, order, k, p, inst,
                    eps_e=eps_e, eps_p=eps_p,
                )
                if best_new_obj is None:
                    best_new_obj, best_k, best_pos = new_obj, k, p
                else:
                    if hybrid_lex_compare(new_obj, best_new_obj,
                                            beta, gamma, delta,
                                            eps_e, eps_p) < 0:
                        best_new_obj, best_k, best_pos = new_obj, k, p

        if best_k is not None:
            pickup   = Stop(order.restaurant_id, order.id, "pickup")
            delivery = Stop(order.customer_id,   order.id, "delivery")
            route = sol.routes[best_k]
            pos = min(best_pos, len(route))
            route.insert(pos, delivery)
            route.insert(pos, pickup)
            sol._invalidate()

    return sol
