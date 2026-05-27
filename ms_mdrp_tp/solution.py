"""
ms_mdrp_tp/solution.py
-----------------------
Solution representation, feasibility check, and arrival time
calculation for MS-MDRP-TP.

A solution maps each courier to an ordered sequence of orders.
Each order o in the sequence requires visiting:
    1. res(o)  — restaurant node  (pickup)
    2. cus(o)  — customer node    (delivery)
in that order relative to other pickups/deliveries on the same route.

The route is stored as an explicit node visit sequence
(alternating pickups and deliveries) to allow precise
arrival-time propagation.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import copy
import numpy as np

from .instance import Instance, Order, DEPOT_ID, TIER_PENALTY


# ── Route node ────────────────────────────────────────────────────────────────

@dataclass
class Stop:
    node_id: int
    order_id: int
    stop_type: str   # "pickup" | "delivery"


# ── Solution ──────────────────────────────────────────────────────────────────

class Solution:
    """
    A complete routing solution.

    routes[k] = list of Stop objects for courier k,
                in visit order (depot excluded).
    """

    def __init__(self, n_couriers: int):
        self.routes: Dict[int, List[Stop]] = {k: [] for k in range(n_couriers)}
        # cached values (invalidated on modification)
        self._arrival_cache: Optional[Dict[int, Dict[int, float]]] = None
        self._obj_cache: Optional[Tuple[float, float, float]] = None

    # ── cache invalidation ────────────────────────────────────────────────────
    def _invalidate(self):
        self._arrival_cache = None
        self._obj_cache = None

    def copy(self) -> "Solution":
        s = Solution(len(self.routes))
        s.routes = {k: list(v) for k, v in self.routes.items()}
        return s

    # ── assigned orders ───────────────────────────────────────────────────────
    def assigned_order_ids(self) -> List[int]:
        seen = []
        for stops in self.routes.values():
            for st in stops:
                if st.stop_type == "pickup" and st.order_id not in seen:
                    seen.append(st.order_id)
        return seen

    def courier_of(self, order_id: int) -> Optional[int]:
        for k, stops in self.routes.items():
            for st in stops:
                if st.order_id == order_id and st.stop_type == "pickup":
                    return k
        return None

    def remove_order(self, order_id: int):
        """Remove both pickup and delivery stops for the given order."""
        for k in self.routes:
            self.routes[k] = [s for s in self.routes[k]
                               if s.order_id != order_id]
        self._invalidate()

    # ── arrival times ─────────────────────────────────────────────────────────
    def compute_arrivals(self, inst: Instance) -> Dict[int, Dict[int, float]]:
        """
        Returns arrival_times[k][node_id] for every courier k and
        every node in their route.  Waits at restaurant until meal ready.
        """
        if self._arrival_cache is not None:
            return self._arrival_cache

        tt = inst.travel_time
        arrivals: Dict[int, Dict[int, float]] = {}

        for k, stops in self.routes.items():
            arr: Dict[int, float] = {}
            t = 0.0                          # courier starts at depot, t=0
            prev_node = DEPOT_ID

            for st in stops:
                node = st.node_id
                t += tt[prev_node, node]     # travel to node

                if st.stop_type == "pickup":
                    # wait until meal is ready
                    order = inst.order_by_id(st.order_id)
                    ready = order.placement_time + order.prep_time
                    t = max(t, ready)

                arr[node] = t
                prev_node = node

            arrivals[k] = arr

        self._arrival_cache = arrivals
        return arrivals

    # ── workloads ─────────────────────────────────────────────────────────────
    def courier_workloads(self, inst: Instance) -> Dict[int, float]:
        """Total active travel time for each courier."""
        tt = inst.travel_time
        loads: Dict[int, float] = {}
        for k, stops in self.routes.items():
            L = 0.0
            prev = DEPOT_ID
            for st in stops:
                L += tt[prev, st.node_id]
                prev = st.node_id
            loads[k] = L
        return loads

    # ── delivery time for one order ───────────────────────────────────────────
    def delivery_time(self, order_id: int, inst: Instance) -> Optional[float]:
        k = self.courier_of(order_id)
        if k is None:
            return None
        order = inst.order_by_id(order_id)
        arr = self.compute_arrivals(inst)
        return arr[k].get(order.customer_id)

    # ── delay for one order ───────────────────────────────────────────────────
    def delay(self, order_id: int, inst: Instance) -> float:
        t_del = self.delivery_time(order_id, inst)
        if t_del is None:
            return 0.0
        order = inst.order_by_id(order_id)
        return max(0.0, t_del - order.deadline)

    # ── feasibility ───────────────────────────────────────────────────────────
    def is_feasible(self, inst: Instance) -> bool:
        """Check pickup-before-delivery precedence for every order."""
        arrivals = self.compute_arrivals(inst)
        for k, stops in self.routes.items():
            pickup_time: Dict[int, float] = {}
            for st in stops:
                arr = arrivals[k].get(st.node_id, 0)
                if st.stop_type == "pickup":
                    pickup_time[st.order_id] = arr
                else:
                    p_time = pickup_time.get(st.order_id)
                    if p_time is None or arr < p_time:
                        return False
        return True

    # ── string repr ──────────────────────────────────────────────────────────
    def __repr__(self) -> str:
        lines = []
        for k, stops in self.routes.items():
            seq = [f"{'P' if s.stop_type=='pickup' else 'D'}{s.order_id}"
                   for s in stops]
            lines.append(f"  Courier {k}: {' -> '.join(seq) or '(empty)'}")
        return "Solution:\n" + "\n".join(lines)
