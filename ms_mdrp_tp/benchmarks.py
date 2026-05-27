"""
ms_mdrp_tp/benchmarks.py
-------------------------
Five algorithms for comparison:
    OPT  - exact MILP (Gurobi/CBC)
    B1   - Greedy nearest-first (no priority)
    B2   - Standard ALNS (D3 and R2 disabled)
    B3   - Priority-only heuristic (strict pre-emption)
    PROP - Full MS-MDRP-TP ALNS
"""

from __future__ import annotations
import random
from typing import Tuple

from .instance import Instance
from .solution import Solution, Stop
from .alns import run_alns, ALNSParams, ALNSHistory
from .objective import compute_objective


# ── B1: Greedy nearest-first (no priority) ────────────────────────────────────

def run_b1_greedy(inst: Instance, seed: int = 0) -> Solution:
    """
    Nearest-first insertion with NO tier differentiation.
    Each order is greedily inserted at the lowest-cost position,
    using a flat objective that ignores priority weights.
    """
    rng = random.Random(seed)
    sol = Solution(n_couriers=len(inst.couriers))

    # sort by placement time (FIFO) - no tier preference
    orders_sorted = sorted(inst.orders, key=lambda o: o.placement_time)

    for o in orders_sorted:
        # find closest courier (by current end-of-route node)
        best_k, best_pos, best_cost = None, None, float("inf")
        for k in sol.routes:
            route_len = len(sol.routes[k])
            for p in range(route_len + 1):
                for d in range(p + 1, route_len + 2):
                    # use travel time only (no tier penalties)
                    pickup   = Stop(o.restaurant_id, o.id, "pickup")
                    delivery = Stop(o.customer_id,   o.id, "delivery")
                    new_route = list(sol.routes[k])
                    new_route.insert(d, delivery)
                    new_route.insert(p, pickup)

                    # compute travel cost
                    cost = 0.0
                    prev = 0
                    for st in new_route:
                        cost += inst.travel_time[prev, st.node_id]
                        prev = st.node_id

                    if cost < best_cost:
                        best_cost = cost
                        best_k, best_pos = k, p

        if best_k is not None:
            pickup   = Stop(o.restaurant_id, o.id, "pickup")
            delivery = Stop(o.customer_id,   o.id, "delivery")
            sol.routes[best_k].insert(best_pos, pickup)
            sol.routes[best_k].insert(best_pos + 1, delivery)
            sol._invalidate()

    return sol


# ── B2: Standard ALNS (no D3, no R2) ──────────────────────────────────────────

def run_b2_standard_alns(inst: Instance,
                          n_iter: int = 1000,
                          seed: int = 0
                          ) -> Tuple[Solution, ALNSHistory]:
    """
    Standard ALNS literature setup: D3 (priority-violation) and R2
    (priority-first) operators disabled.
    """
    params = ALNSParams(n_iter=n_iter, seed=seed)
    return run_alns(
        inst, params,
        enabled_destroy=["D1", "D2", "D4", "D5"],
        enabled_repair=["R1", "R3"],
    )


# ── B3: Priority-only (strict pre-emption) ────────────────────────────────────

def run_b3_priority_only(inst: Instance, seed: int = 0) -> Solution:
    """
    Express orders are dispatched immediately and route around them.
    Premium and Normal orders are inserted afterwards using greedy
    insertion, but without any workload-balance or platform-profit
    considerations.
    """
    rng = random.Random(seed)
    sol = Solution(n_couriers=len(inst.couriers))

    # Phase 1: assign each Express order to its nearest courier alone
    express = sorted(inst.orders_by_tier("express"),
                     key=lambda o: o.placement_time)

    for o in express:
        # pick least-loaded courier
        loads = sol.courier_workloads(inst)
        k = min(loads, key=lambda kk: loads[kk]) if loads else 0
        sol.routes[k].append(Stop(o.restaurant_id, o.id, "pickup"))
        sol.routes[k].append(Stop(o.customer_id, o.id, "delivery"))
        sol._invalidate()

    # Phase 2: insert remaining orders with simple greedy travel-cost
    rest = [o for o in inst.orders if o.tier != "express"]
    rest.sort(key=lambda o: (
        0 if o.tier == "premium" else 1, o.placement_time))

    for o in rest:
        best_k, best_pos, best_cost = None, None, float("inf")
        for k in sol.routes:
            route_len = len(sol.routes[k])
            for p in range(route_len + 1):
                for d in range(p + 1, route_len + 2):
                    new_route = list(sol.routes[k])
                    pickup   = Stop(o.restaurant_id, o.id, "pickup")
                    delivery = Stop(o.customer_id,   o.id, "delivery")
                    new_route.insert(d, delivery)
                    new_route.insert(p, pickup)

                    cost = 0.0
                    prev = 0
                    for st in new_route:
                        cost += inst.travel_time[prev, st.node_id]
                        prev = st.node_id

                    if cost < best_cost:
                        best_cost = cost
                        best_k, best_pos = k, p

        if best_k is not None:
            pickup   = Stop(o.restaurant_id, o.id, "pickup")
            delivery = Stop(o.customer_id,   o.id, "delivery")
            sol.routes[best_k].insert(best_pos, pickup)
            sol.routes[best_k].insert(best_pos + 1, delivery)
            sol._invalidate()

    return sol


# ── PROP: Full MS-MDRP-TP ALNS ────────────────────────────────────────────────

def run_prop_ms_mdrp_tp(inst: Instance,
                         n_iter: int = 1000,
                         seed: int = 0
                         ) -> Tuple[Solution, ALNSHistory]:
    """
    Full proposed algorithm with all 5 destroy and 3 repair operators
    including the new D3 (priority-violation) and R2 (priority-first).
    """
    params = ALNSParams(n_iter=n_iter, seed=seed)
    return run_alns(inst, params)
