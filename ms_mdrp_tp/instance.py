"""
ms_mdrp_tp/instance.py
-----------------------
Data structures and synthetic instance generator for
Multi-Stakeholder Meal Delivery Routing Problem with Tiered Priority.
"""

from __future__ import annotations
import random
import math
from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Optional
import numpy as np


# ── Tier constants ────────────────────────────────────────────────────────────
TIERS = ("express", "premium", "normal")

TIER_DEADLINE: Dict[str, float] = {
    "express": 30.0,   # minutes
    "premium": 45.0,
    "normal":  60.0,
}

TIER_PENALTY: Dict[str, float] = {
    "express": 10.0,
    "premium":  4.0,
    "normal":   1.0,
}

TIER_FEE_MULTIPLIER: Dict[str, float] = {
    "express": 3.0,
    "premium": 1.5,
    "normal":  1.0,
}


# ── Node types ────────────────────────────────────────────────────────────────
DEPOT_ID = 0   # virtual origin


@dataclass
class Order:
    id: int
    restaurant_id: int          # node id in graph
    customer_id: int            # node id in graph
    placement_time: float       # minutes from shift start
    prep_time: float            # meal preparation time (minutes)
    tier: str                   # "express" | "premium" | "normal"
    base_fee: float = 1.0       # normalised base fee

    @property
    def fee(self) -> float:
        return self.base_fee * TIER_FEE_MULTIPLIER[self.tier]

    @property
    def deadline(self) -> float:
        return self.placement_time + TIER_DEADLINE[self.tier]

    @property
    def penalty_weight(self) -> float:
        return TIER_PENALTY[self.tier]


@dataclass
class Courier:
    id: int
    cost_per_min: float = 0.15  # operating cost per minute


@dataclass
class Instance:
    """
    Full problem instance.

    Nodes:
        0            = virtual depot (all couriers start/end here)
        1..n_rest    = restaurant nodes
        n_rest+1..N  = customer nodes
    """
    orders:          List[Order]
    couriers:        List[Courier]
    n_restaurants:   int
    n_customers:     int
    travel_time:     np.ndarray        # (N+1) x (N+1) matrix (minutes)
    coordinates:     np.ndarray        # (N+1) x 2 array (for visualisation)
    planning_horizon: float = 120.0   # minutes

    # ── derived helpers ───────────────────────────────────────────────────────
    @property
    def n_nodes(self) -> int:
        return 1 + self.n_restaurants + self.n_customers   # depot + R + C

    @property
    def restaurant_nodes(self) -> List[int]:
        return list(range(1, self.n_restaurants + 1))

    @property
    def customer_nodes(self) -> List[int]:
        return list(range(self.n_restaurants + 1, self.n_nodes))

    def orders_by_tier(self, tier: str) -> List[Order]:
        return [o for o in self.orders if o.tier == tier]

    def order_by_id(self, oid: int) -> Order:
        return next(o for o in self.orders if o.id == oid)


# ── Synthetic instance generator ──────────────────────────────────────────────

def generate_instance(
    n_orders: int,
    n_couriers: int,
    n_restaurants: int,
    tier_ratios: Tuple[float, float, float] = (0.10, 0.30, 0.60),
    area_size: float = 10.0,          # km
    avg_speed: float = 25.0,          # km/h -> minutes
    planning_horizon: float = 120.0,
    seed: int = 42,
) -> Instance:
    """
    Generate a synthetic MS-MDRP-TP instance.

    Parameters
    ----------
    n_orders      : total orders placed during the horizon
    n_couriers    : number of couriers available
    n_restaurants : distinct restaurant locations
    tier_ratios   : (express, premium, normal) fractions, must sum to 1
    area_size     : delivery area side length in km
    avg_speed     : courier average speed km/h
    planning_horizon : shift length in minutes
    seed          : random seed for reproducibility
    """
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)

    assert abs(sum(tier_ratios) - 1.0) < 1e-9, "tier_ratios must sum to 1"
    assert n_orders >= n_restaurants, "Need at least one order per restaurant"

    # Each order gets a UNIQUE pickup node (one node per order) and a
    # UNIQUE customer node. This avoids the multi-visit-per-node issue
    # in the MILP formulation. Multiple orders from the "same restaurant"
    # share the same physical coordinates but have distinct node IDs.
    n_pickup_nodes  = n_orders
    n_customer_nodes = n_orders
    N = 1 + n_pickup_nodes + n_customer_nodes

    # ── physical restaurant locations ───────────────────────────────────────
    rest_coords = np_rng.uniform(0, area_size, size=(n_restaurants, 2))

    # ── node coordinates ────────────────────────────────────────────────────
    coords = np.zeros((N, 2))
    coords[DEPOT_ID] = np.array([area_size / 2, area_size / 2])  # depot centre

    # assign each pickup node to a physical restaurant
    pickup_to_rest: List[int] = []
    for i in range(n_pickup_nodes):
        rest_idx = rng.randint(0, n_restaurants - 1)
        pickup_to_rest.append(rest_idx)
        coords[1 + i] = rest_coords[rest_idx]

    # customer locations (random points in area)
    for i in range(n_customer_nodes):
        coords[1 + n_pickup_nodes + i] = np_rng.uniform(0, area_size, size=2)

    # ── travel time matrix  (Euclidean / avg_speed) ─────────────────────────
    speed_km_per_min = avg_speed / 60.0
    diff = coords[:, None, :] - coords[None, :, :]         # (N,N,2)
    dist = np.sqrt((diff ** 2).sum(axis=-1))                # km
    travel_time = dist / speed_km_per_min                   # minutes

    # ── orders ──────────────────────────────────────────────────────────────
    # assign tiers
    n_express = max(1, round(n_orders * tier_ratios[0]))
    n_premium = max(1, round(n_orders * tier_ratios[1]))
    n_normal  = n_orders - n_express - n_premium
    tier_list = (["express"] * n_express +
                 ["premium"] * n_premium +
                 ["normal"]  * max(1, n_normal))[:n_orders]
    rng.shuffle(tier_list)

    orders: List[Order] = []
    for i in range(n_orders):
        pickup_node = 1 + i                              # unique pickup node
        cust_node   = 1 + n_pickup_nodes + i             # unique customer node
        placement   = rng.uniform(0, planning_horizon * 0.8)
        prep        = rng.uniform(5, 20)
        base_fee    = round(rng.uniform(0.8, 1.2), 2)
        orders.append(Order(
            id=i,
            restaurant_id=pickup_node,                    # = unique node id
            customer_id=cust_node,
            placement_time=round(placement, 2),
            prep_time=round(prep, 2),
            tier=tier_list[i],
            base_fee=base_fee,
        ))

    # sort by placement time (simulate arrival stream)
    orders.sort(key=lambda o: o.placement_time)

    # ── couriers ────────────────────────────────────────────────────────────
    couriers = [Courier(id=k, cost_per_min=round(rng.uniform(0.10, 0.20), 3))
                for k in range(n_couriers)]

    return Instance(
        orders=orders,
        couriers=couriers,
        n_restaurants=n_pickup_nodes,
        n_customers=n_customer_nodes,
        travel_time=travel_time,
        coordinates=coords,
        planning_horizon=planning_horizon,
    )


def assign_tiers(instance: Instance,
                 ratios: Tuple[float, float, float]) -> Instance:
    """Re-assign tier labels in-place (for scenario analysis)."""
    n = len(instance.orders)
    rng = random.Random(0)
    n_e = max(1, round(n * ratios[0]))
    n_p = max(1, round(n * ratios[1]))
    n_n = max(1, n - n_e - n_p)
    tiers = (["express"] * n_e + ["premium"] * n_p + ["normal"] * n_n)[:n]
    rng.shuffle(tiers)
    for o, t in zip(instance.orders, tiers):
        o.tier = t
    return instance


# ── Scenario presets ──────────────────────────────────────────────────────────
SCENARIOS: Dict[str, Tuple[float, float, float]] = {
    "S1": (0.05, 0.15, 0.80),
    "S2": (0.10, 0.30, 0.60),
    "S3": (0.20, 0.40, 0.40),
}

# ── Instance size presets ─────────────────────────────────────────────────────
SIZE_PRESETS = {
    "small":  dict(n_orders=30,  n_couriers=4,  n_restaurants=6),
    "medium": dict(n_orders=150, n_couriers=12, n_restaurants=15),
    "large":  dict(n_orders=400, n_couriers=30, n_restaurants=35),
}
