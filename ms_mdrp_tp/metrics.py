"""
ms_mdrp_tp/metrics.py
----------------------
Performance metrics M1-M6 for evaluating MS-MDRP-TP solutions.

M1: EVR     - Express violation rate
M2: Z1      - Tier-weighted total delay
M3: Z2      - Platform net profit
M4: Z3      - Workload imbalance
M5: D_bar^h - Average delivery time per tier
M6: Gap     - Optimality gap vs MILP (only for small instances)
"""

from __future__ import annotations
from typing import Dict, Optional

from .instance import Instance
from .solution import Solution
from .objective import compute_z1, compute_z2, compute_z3


def metric_evr(sol: Solution, inst: Instance) -> float:
    """M1 - Fraction of Express orders that violate their deadline."""
    express = inst.orders_by_tier("express")
    if not express:
        return 0.0
    violations = sum(1 for o in express if sol.delay(o.id, inst) > 0)
    return violations / len(express)


def metric_z1(sol: Solution, inst: Instance) -> float:
    """M2 - Tier-weighted total delay."""
    return compute_z1(sol, inst)


def metric_z2(sol: Solution, inst: Instance) -> float:
    """M3 - Platform net profit."""
    return compute_z2(sol, inst)


def metric_z3(sol: Solution, inst: Instance) -> float:
    """M4 - Workload imbalance (L1)."""
    return compute_z3(sol, inst)


def metric_avg_delivery_time(sol: Solution, inst: Instance) -> Dict[str, float]:
    """
    M5 - Average delivery time per tier.
    Returns dict {'express': ..., 'premium': ..., 'normal': ...}
    """
    out: Dict[str, float] = {}
    for tier in ("express", "premium", "normal"):
        orders = inst.orders_by_tier(tier)
        if not orders:
            out[tier] = 0.0
            continue
        total = 0.0
        served = 0
        for o in orders:
            t_del = sol.delivery_time(o.id, inst)
            if t_del is not None:
                total += (t_del - o.placement_time)
                served += 1
        out[tier] = (total / served) if served else 0.0
    return out


def metric_optimality_gap(z_alns: float, z_opt: float) -> float:
    """M6 - Optimality gap (%) vs the MILP optimum."""
    if abs(z_opt) < 1e-9:
        return 0.0
    return (z_alns - z_opt) / abs(z_opt) * 100.0


def all_metrics(sol: Solution, inst: Instance,
                 z_opt: Optional[float] = None) -> Dict:
    """Compute the full metric dictionary for one (algorithm, instance) pair."""
    out = {
        "EVR":     metric_evr(sol, inst),
        "Z1":      metric_z1(sol, inst),
        "Z2":      metric_z2(sol, inst),
        "Z3":      metric_z3(sol, inst),
        "avg_delivery_express": 0.0,
        "avg_delivery_premium": 0.0,
        "avg_delivery_normal":  0.0,
    }
    avg = metric_avg_delivery_time(sol, inst)
    out["avg_delivery_express"] = avg["express"]
    out["avg_delivery_premium"] = avg["premium"]
    out["avg_delivery_normal"]  = avg["normal"]
    n_assigned = len(sol.assigned_order_ids())
    out["assigned"]   = n_assigned
    out["unassigned"] = len(inst.orders) - n_assigned

    if z_opt is not None:
        from .objective import compute_objective
        z, _, _, _ = compute_objective(sol, inst)
        out["gap_pct"] = metric_optimality_gap(z, z_opt)

    return out
