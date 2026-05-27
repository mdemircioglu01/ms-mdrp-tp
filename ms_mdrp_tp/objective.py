"""
ms_mdrp_tp/objective.py
------------------------
Objective function components for MS-MDRP-TP.

Z = alpha * Z1  -  beta * Z2  +  gamma * Z3

Z1 = tier-weighted delay penalty
Z2 = platform net profit  (priority fees - courier costs)
Z3 = courier workload imbalance  (L1 deviation from mean)
"""

from __future__ import annotations
from typing import Tuple, Dict
import numpy as np

from .instance import Instance
from .solution import Solution


def compute_z1(sol: Solution, inst: Instance) -> float:
    """Tier-weighted total delay (minimise)."""
    z1 = 0.0
    for o in inst.orders:
        d = sol.delay(o.id, inst)
        z1 += o.penalty_weight * d
    return z1


def compute_z2(sol: Solution, inst: Instance) -> float:
    """
    Platform net profit (maximise -> enter as -Z2 in objective).
    profit = sum of priority fees for served orders
             minus sum of courier operating costs
    """
    fee_revenue = 0.0
    for o in inst.orders:
        k = sol.courier_of(o.id)
        if k is not None:
            fee_revenue += o.fee

    loads = sol.courier_workloads(inst)
    courier_cost = sum(inst.couriers[k].cost_per_min * L
                       for k, L in loads.items())
    return fee_revenue - courier_cost


def compute_z3(sol: Solution, inst: Instance) -> float:
    """
    Courier workload imbalance: sum of absolute L1 deviations from mean.
    Z3 = sum_k |L_k - L_bar|
    """
    loads = sol.courier_workloads(inst)
    values = list(loads.values())
    if not values:
        return 0.0
    L_bar = sum(values) / len(values)
    return sum(abs(L - L_bar) for L in values)


def compute_objective(
    sol: Solution,
    inst: Instance,
    alpha: float = 1.0,
    beta: float  = 0.5,
    gamma: float = 0.3,
) -> Tuple[float, float, float, float]:
    """
    Returns (Z, Z1, Z2, Z3).
    Z = alpha*Z1 - beta*Z2 + gamma*Z3
    """
    z1 = compute_z1(sol, inst)
    z2 = compute_z2(sol, inst)
    z3 = compute_z3(sol, inst)
    z  = alpha * z1 - beta * z2 + gamma * z3
    return z, z1, z2, z3


def incremental_cost(
    sol: Solution,
    order: "Order",
    courier_id: int,
    position: int,           # insert pickup at this index in route
    inst: Instance,
    alpha: float = 1.0,
    beta: float  = 0.5,
    gamma: float = 0.3,
    penalty_phi: float = 1e6,
) -> float:
    """
    Cost increase delta_Z when inserting `order` into courier_id's route
    at position `position` (pickup inserted at position,
    delivery inserted right after the pickup).

    A large penalty (phi) is added if the insertion violates an
    Express deadline.
    """
    from .solution import Stop

    # build a temporary solution copy with the order inserted
    tmp = sol.copy()
    pickup   = Stop(order.restaurant_id, order.id, "pickup")
    delivery = Stop(order.customer_id,   order.id, "delivery")

    route = tmp.routes[courier_id]
    # insert pickup at position, delivery immediately after
    ins_pos = min(position, len(route))
    route.insert(ins_pos, delivery)
    route.insert(ins_pos, pickup)

    z_new, _, _, _ = compute_objective(tmp, inst, alpha, beta, gamma)
    z_old, _, _, _ = compute_objective(sol, inst, alpha, beta, gamma)

    delta = z_new - z_old

    # hard penalty for Express violation
    if order.tier == "express":
        t_del = tmp.delivery_time(order.id, inst)
        if t_del is not None and t_del > order.deadline:
            delta += penalty_phi

    return delta
