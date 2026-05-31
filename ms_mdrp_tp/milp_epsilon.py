"""
ε-Constraint MILP Solver for MS-MDRP-TP
========================================

Classical ε-constraint multi-objective baseline, requested as a
comparison method for the hybrid lexicographic formulation.

Whereas the hybrid lex solver (milp_lex.py) optimises the tier
objectives in strict lexicographic order, the ε-constraint method
treats the tier delays as *constraints* and optimises only the
Level-3 operational scalar:

    min   L3  =  -beta*Z2 + gamma*Z3 + delta*Z1n
    s.t.  Z1e <= eps_e
          Z1p <= eps_p
          (all C1-C12 structural constraints)

Sweeping (eps_e, eps_p) over a grid traces the Pareto frontier
between tier protection and operational performance. The hybrid
lexicographic solution is the special case eps_e = eps_p = 0
(strictest tier protection), and this solver lets us locate the
hybrid lex point on the ε-constraint frontier empirically.

This module reuses the base model builder and stage-objective
expressions from milp_lex.py to guarantee an identical feasible
region.
"""
from __future__ import annotations
from typing import Optional, Tuple, Dict

import pulp

from .milp_lex import (
    _build_base_model, _z1_tier_expr, _z2_expr, _z3_expr,
    _solve_one_stage, _recover_solution,
)
from .objective_lex import compute_lex_objective


def solve_epsilon_milp(
    inst,
    eps_e: float,
    eps_p: float,
    beta: float = 0.5,
    gamma: float = 0.3,
    delta: float = 0.1,
    capacity: int = 3,
    big_M: Optional[float] = None,
    time_limit: int = 600,
    solver_name: str = "GUROBI",
    verbose: bool = False,
    mandatory_assignment: bool = True,
) -> Tuple[Optional[object], Dict]:
    """
    Solve the ε-constraint single-stage MILP:
        min L3 s.t. Z1e <= eps_e, Z1p <= eps_p.

    Parameters
    ----------
    eps_e, eps_p : upper bounds on Express / Premium total delay.
    beta, gamma, delta : Level-3 scalar weights (must match the
        hybrid lex Level-3 weights for a fair comparison).

    Returns
    -------
    (solution, info) where info has:
        - status: 'Optimal' / 'Feasible' / 'Infeasible' / 'Failed'
        - l3: achieved Level-3 scalar (None if no solution)
        - lex_obj: full LexObjective of the recovered solution
        - cpu: wall-clock seconds
        - eps_e, eps_p: the bounds used
    """
    info = {
        "status": "Failed", "l3": None, "lex_obj": None,
        "cpu": 0.0, "eps_e": eps_e, "eps_p": eps_p,
    }

    m, V, S, H = _build_base_model(inst, capacity, big_M,
                                    mandatory_assignment)

    # ── Objective: minimise L3 = -beta*Z2 + gamma*Z3 + delta*Z1n ──────────
    z2_expr  = _z2_expr(V, S, H)
    z3_expr  = _z3_expr(V, S)
    z1n_expr = _z1_tier_expr("normal", V, S, H)
    l3_expr  = -beta * z2_expr + gamma * z3_expr + delta * z1n_expr
    m += l3_expr, "L3"

    # ── ε-constraints on the tier delays ──────────────────────────────────
    z1e_expr = _z1_tier_expr("express", V, S, H)
    z1p_expr = _z1_tier_expr("premium", V, S, H)
    # Small numerical slack so that eps=0 is interpreted as "<= 0"
    # rather than an infeasible strict bound under float rounding.
    SLACK = 1e-6
    m += z1e_expr <= eps_e + SLACK, "eps_constraint_Z1e"
    m += z1p_expr <= eps_p + SLACK, "eps_constraint_Z1p"

    if verbose:
        print(f"  [eps-constraint] min L3 s.t. Z1e<={eps_e}, "
              f"Z1p<={eps_p} ...", flush=True)

    status, obj, cpu, raw = _solve_one_stage(
        m, time_limit, solver_name, verbose)
    info["cpu"] = cpu
    info["status"] = status
    info["raw_status"] = raw

    if status in ("Optimal", "Feasible") and obj is not None:
        sol = _recover_solution(inst, V, S, H)
        if sol is not None:
            lex_obj = compute_lex_objective(sol, inst)
            info["lex_obj"] = lex_obj
            info["l3"] = (-beta * lex_obj.z2 + gamma * lex_obj.z3
                          + delta * lex_obj.z1n)
            return sol, info
        else:
            info["status"] = "Fractional"
    elif status == "Infeasible":
        info["status"] = "Infeasible"

    return None, info
