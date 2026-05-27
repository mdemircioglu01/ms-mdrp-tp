"""
MS-MDRP-TP — Multi-Stakeholder Meal Delivery Routing Problem
              with Tiered Priority

Python implementation of the full computational framework.
"""

__version__ = "0.1.0"

from .instance import (
    Order, Courier, Instance,
    generate_instance, assign_tiers,
    SCENARIOS, SIZE_PRESETS, TIERS,
    TIER_DEADLINE, TIER_PENALTY, TIER_FEE_MULTIPLIER,
)
from .solution  import Solution, Stop
from .objective import compute_objective, compute_z1, compute_z2, compute_z3
from .initial   import priority_greedy_init
from .alns      import run_alns, ALNSParams, ALNSHistory
from .milp      import build_and_solve_milp
from .metrics   import all_metrics

__all__ = [
    "Order", "Courier", "Instance",
    "generate_instance", "assign_tiers",
    "SCENARIOS", "SIZE_PRESETS", "TIERS",
    "TIER_DEADLINE", "TIER_PENALTY", "TIER_FEE_MULTIPLIER",
    "Solution", "Stop",
    "compute_objective", "compute_z1", "compute_z2", "compute_z3",
    "priority_greedy_init",
    "run_alns", "ALNSParams", "ALNSHistory",
    "build_and_solve_milp",
    "all_metrics",
]
