"""
ms_mdrp_tp/milp_lex.py
-----------------------
Lexicographic MILP solver for MS-MDRP-TP.

Solves the problem in 5 sequential stages, each respecting the optimal
value(s) of the previous stage(s) as constraints:

  Stage 1: min Z1e  (Express total delay)
  Stage 2: min Z1p  s.t. Z1e <= Z1e* + eps_e
  Stage 3: max Z2   s.t. Z1e, Z1p bounded
  Stage 4: min Z3   s.t. Z1e, Z1p, Z2 bounded
  Stage 5: min Z1n  s.t. Z1e, Z1p, Z2, Z3 bounded

Tolerances eps_e and eps_p loosen the constraints at Levels 1 and 2,
implementing the ε-constraint variant of the lexicographic method.

Each stage builds a complete MILP from scratch (simpler and easier to
debug than warm-start model updates). For paper-grade timing, a future
optimised version using Gurobi's model.update() can be added.
"""

from __future__ import annotations
import time
from typing import Tuple, Optional, Dict, List

import pulp

from .instance import Instance, DEPOT_ID, TIER_DEADLINE
from .solution import Solution, Stop
from .objective_lex import LexObjective, compute_lex_objective


# ── Stage labels for one solution iteration ──────────────────────────────────
STAGE_NAMES = ("Z1e", "Z1p", "Z2", "Z3", "Z1n")


def _build_base_model(
    inst: Instance,
    capacity: int,
    big_M: Optional[float],
    mandatory_assignment: bool,
):
    """
    Build the common variables and constraints shared by all stages.
    Returns (model, variables_dict, sets_dict, helpers_dict) so the
    caller can attach a stage-specific objective and extra constraints.

    All structural constraints (C1-C12) are added here. The OBJECTIVE
    is NOT added — the caller sets it for each stage.
    """
    K = list(range(len(inst.couriers)))
    O = [o.id for o in inst.orders]
    V = list(range(inst.n_nodes))
    V_nd = [v for v in V if v != DEPOT_ID]
    A = [(i, j) for i in V for j in V if i != j]

    tau = inst.travel_time
    if big_M is None:
        big_M = 2 * inst.planning_horizon + 2 * float(tau.max()) + 50.0

    res_of   = {o.id: o.restaurant_id    for o in inst.orders}
    cus_of   = {o.id: o.customer_id      for o in inst.orders}
    tier_of  = {o.id: o.tier             for o in inst.orders}
    place_of = {o.id: o.placement_time   for o in inst.orders}
    prep_of  = {o.id: o.prep_time        for o in inst.orders}
    fee_of   = {o.id: o.fee              for o in inst.orders}
    T_h      = TIER_DEADLINE
    c_k      = {k: inst.couriers[k].cost_per_min for k in K}

    pickup_node_of_order   = {o.id: o.restaurant_id for o in inst.orders}
    delivery_node_of_order = {o.id: o.customer_id   for o in inst.orders}
    order_of_pickup_node   = {n: oid for oid, n in pickup_node_of_order.items()}
    order_of_delivery_node = {n: oid for oid, n in delivery_node_of_order.items()}

    def node_role(n):
        if n in order_of_pickup_node:   return ("pickup",   order_of_pickup_node[n])
        if n in order_of_delivery_node: return ("delivery", order_of_delivery_node[n])
        return (None, None)

    N = len(V)

    m = pulp.LpProblem("MS_MDRP_TP_LEX", pulp.LpMinimize)

    x = pulp.LpVariable.dicts("x", (A, K), cat="Binary")
    y = pulp.LpVariable.dicts("y", (O, K), cat="Binary")
    z = pulp.LpVariable.dicts("z", (V_nd, K), cat="Binary")
    q = pulp.LpVariable.dicts("q", (V_nd, K), lowBound=0, upBound=capacity)
    t = pulp.LpVariable.dicts("t", (V, K),  lowBound=0,
                                upBound=4 * inst.planning_horizon)
    u = pulp.LpVariable.dicts("u", (V_nd, K), lowBound=0, upBound=N)
    d = pulp.LpVariable.dicts("d", O, lowBound=0)
    L = pulp.LpVariable.dicts("L", K, lowBound=0)
    delta = pulp.LpVariable.dicts("delta", K, lowBound=0)

    # ── constraints ──────────────────────────────────────────────────────────
    # C1: order assignment
    for o in O:
        if mandatory_assignment:
            m += pulp.lpSum(y[o][k] for k in K) == 1, f"C1_{o}"
        else:
            m += pulp.lpSum(y[o][k] for k in K) <= 1, f"C1_{o}"

    # C2: visit-assignment coupling
    for o in O:
        for k in K:
            m += z[res_of[o]][k] == y[o][k], f"C2res_{o}_{k}"
            m += z[cus_of[o]][k] == y[o][k], f"C2cus_{o}_{k}"

    # C3: flow-visit consistency
    for i in V_nd:
        for k in K:
            inflow  = pulp.lpSum(x[(j, i)][k] for j in V if j != i)
            outflow = pulp.lpSum(x[(i, j)][k] for j in V if j != i)
            m += inflow  == z[i][k], f"C3in_{i}_{k}"
            m += outflow == z[i][k], f"C3out_{i}_{k}"

    # C4: depot
    for k in K:
        depot_out = pulp.lpSum(x[(DEPOT_ID, j)][k] for j in V if j != DEPOT_ID)
        depot_in  = pulp.lpSum(x[(j, DEPOT_ID)][k] for j in V if j != DEPOT_ID)
        m += depot_out <= 1, f"C4out_{k}"
        m += depot_in  <= 1, f"C4in_{k}"
        m += depot_out == depot_in, f"C4bal_{k}"
        for i in V_nd:
            m += depot_out >= z[i][k], f"C4dep_{i}_{k}"

    # C5: arrival time
    for (i, j) in A:
        if j == DEPOT_ID:
            continue
        for k in K:
            if i == DEPOT_ID:
                m += t[j][k] >= tau[i, j] - big_M * (1 - x[(i, j)][k]), f"C5d_{j}_{k}"
            else:
                m += t[j][k] >= t[i][k] + tau[i, j] - big_M * (1 - x[(i, j)][k]), \
                     f"C5_{i}_{j}_{k}"
    for k in K:
        m += t[DEPOT_ID][k] == 0, f"C5_depot_{k}"

    # C6: meal readiness
    for o in O:
        for k in K:
            m += (t[res_of[o]][k] >= place_of[o] + prep_of[o]
                  - big_M * (1 - y[o][k])), f"C6_{o}_{k}"

    # C7: pickup-before-delivery (time)
    for o in O:
        for k in K:
            m += (t[cus_of[o]][k] >= t[res_of[o]][k]
                  + tau[res_of[o], cus_of[o]]
                  - big_M * (1 - y[o][k])), f"C7_{o}_{k}"

    # C7b: pickup-before-delivery (position)
    for o in O:
        for k in K:
            m += (u[res_of[o]][k] + 1 <= u[cus_of[o]][k]
                  + N * (1 - y[o][k])), f"C7b_{o}_{k}"

    # C8: tier delay
    for o in O:
        for k in K:
            m += (d[o] >= t[cus_of[o]][k] - place_of[o]
                  - T_h[tier_of[o]] - big_M * (1 - y[o][k])), f"C8_{o}_{k}"

    # C9: capacity via on-board load tracking
    for k in K:
        for (i, j) in A:
            if j == DEPOT_ID:
                continue
            role_j, _ = node_role(j)
            if role_j == "pickup":
                delta_load = 1
            elif role_j == "delivery":
                delta_load = -1
            else:
                continue
            if i == DEPOT_ID:
                m += q[j][k] >= delta_load - big_M * (1 - x[(i, j)][k]), f"C9lo_d_{j}_{k}"
                m += q[j][k] <= delta_load + big_M * (1 - x[(i, j)][k]), f"C9hi_d_{j}_{k}"
            else:
                m += q[j][k] >= q[i][k] + delta_load - big_M * (1 - x[(i, j)][k]), \
                     f"C9lo_{i}_{j}_{k}"
                m += q[j][k] <= q[i][k] + delta_load + big_M * (1 - x[(i, j)][k]), \
                     f"C9hi_{i}_{j}_{k}"
    for i in V_nd:
        for k in K:
            m += q[i][k] <= capacity * z[i][k], f"C9z_{i}_{k}"

    # C10: MTZ
    for k in K:
        for (i, j) in A:
            if i == DEPOT_ID or j == DEPOT_ID:
                continue
            m += (u[i][k] - u[j][k] + N * x[(i, j)][k] <= N - 1), \
                 f"MTZ_{i}_{j}_{k}"
        for i in V_nd:
            m += u[i][k] <= N * z[i][k], f"MTZ_z_{i}_{k}"

    # C11: workload (excluding return-to-depot, per the physical convention)
    for k in K:
        m += L[k] == pulp.lpSum(tau[i, j] * x[(i, j)][k]
                                  for (i, j) in A if j != DEPOT_ID), f"C11_{k}"

    # C12: linearised workload balance
    if len(K) > 1:
        Lbar = pulp.lpSum(L[k] for k in K) / len(K)
        for k in K:
            m += delta[k] >= L[k] - Lbar, f"C12a_{k}"
            m += delta[k] >= Lbar - L[k], f"C12b_{k}"

    variables = dict(x=x, y=y, z=z, q=q, t=t, u=u, d=d, L=L, delta=delta)
    sets = dict(K=K, O=O, V=V, V_nd=V_nd, A=A)
    helpers = dict(
        res_of=res_of, cus_of=cus_of, tier_of=tier_of,
        place_of=place_of, prep_of=prep_of, fee_of=fee_of,
        c_k=c_k, big_M=big_M, N=N, tau=tau,
        order_of_pickup_node=order_of_pickup_node,
        order_of_delivery_node=order_of_delivery_node,
    )
    return m, variables, sets, helpers


# ── Stage objectives ────────────────────────────────────────────────────────

def _z1_tier_expr(tier: str, variables, sets, helpers):
    """Build the LP expression for total delay over orders of one tier."""
    O = sets["O"]
    d = variables["d"]
    tier_of = helpers["tier_of"]
    return pulp.lpSum(d[o] for o in O if tier_of[o] == tier)


def _z2_expr(variables, sets, helpers):
    """Build the LP expression for platform profit."""
    O = sets["O"]; K = sets["K"]
    y = variables["y"]; L = variables["L"]
    fee_of = helpers["fee_of"]; c_k = helpers["c_k"]
    return (pulp.lpSum(fee_of[o] * y[o][k] for o in O for k in K)
            - pulp.lpSum(c_k[k] * L[k] for k in K))


def _z3_expr(variables, sets):
    """Build the LP expression for total workload imbalance."""
    K = sets["K"]
    delta = variables["delta"]
    return pulp.lpSum(delta[k] for k in K)


# ── Solver invocation ───────────────────────────────────────────────────────

def _solve_one_stage(m: pulp.LpProblem,
                       time_limit: int,
                       solver_name: str,
                       verbose: bool,
                       mip_gap: float = 0.01):
    """Solve one stage's MILP. Returns (status_str, obj_value, cpu_seconds)."""
    t0 = time.time()
    if solver_name in ("GUROBI", "GUROBI_CMD"):
        try:
            solver = pulp.GUROBI(timeLimit=time_limit, msg=verbose,
                                  MIPGap=mip_gap)
            if not solver.available():
                raise RuntimeError("gurobipy not available")
        except (AttributeError, RuntimeError, Exception):
            solver = pulp.GUROBI_CMD(timeLimit=time_limit, msg=verbose,
                                       options=[("MIPGap", mip_gap)])
    else:
        solver = pulp.PULP_CBC_CMD(timeLimit=time_limit, msg=verbose,
                                     presolve=False, cuts=False)
    m.solve(solver)
    cpu = time.time() - t0
    obj_val = pulp.value(m.objective)
    raw_status = pulp.LpStatus[m.status]
    timed_out = cpu >= 0.95 * time_limit

    # If solver proved infeasibility, obj_val is stale (LP relaxation)
    # — invalidate it.
    if raw_status == "Infeasible":
        return "Infeasible", None, cpu, raw_status

    if obj_val is not None:
        status = "Optimal" if (raw_status == "Optimal" and not timed_out) else "Feasible"
    else:
        status = raw_status
    return status, obj_val, cpu, raw_status


# ── Stage 1: min Z1e ────────────────────────────────────────────────────────

def _stage1_min_z1e(inst, capacity, big_M, mandatory_assignment,
                      time_limit, solver_name, verbose):
    m, V, S, H = _build_base_model(inst, capacity, big_M, mandatory_assignment)
    expr = _z1_tier_expr("express", V, S, H)
    m += expr, "Z1e"
    status, obj, cpu, raw = _solve_one_stage(m, time_limit, solver_name, verbose)
    return dict(status=status, raw_status=raw, obj=obj, cpu=cpu,
                model=m, vars=V, sets=S, helpers=H)


# ── Stage k: with extra upper-bound constraints from previous stages ────────

def _stage_with_bounds(inst, capacity, big_M, mandatory_assignment,
                         time_limit, solver_name, verbose,
                         stage_objective_fn,   # function(V,S,H) -> LpAffineExpression
                         bounds,                # list of (LpExpr, upper_bound, name)
                         sense="min",
                         obj_name="stage_obj"):
    m, V, S, H = _build_base_model(inst, capacity, big_M, mandatory_assignment)

    expr = stage_objective_fn(V, S, H)
    if sense == "min":
        m += expr, obj_name
    else:
        m += -expr, obj_name   # maximise via negate

    for (b_expr_fn, ub, bname) in bounds:
        b_expr = b_expr_fn(V, S, H)
        m += b_expr <= ub, bname

    status, obj, cpu, raw = _solve_one_stage(m, time_limit, solver_name, verbose)
    # Always report the natural sense (not negated)
    natural_obj = obj if sense == "min" else (-obj if obj is not None else None)
    return dict(status=status, raw_status=raw, obj=natural_obj, cpu=cpu,
                model=m, vars=V, sets=S, helpers=H)


# ── Solution recovery ────────────────────────────────────────────────────────

def _recover_solution(inst, V_vars, sets, helpers):
    """Reconstruct a Solution by following arcs from depot for each courier.
    Returns None if y-variables are not integer (LP relaxation case)."""
    K = sets["K"]; V = sets["V"]; V_nd = sets["V_nd"]
    x = V_vars["x"]; y = V_vars["y"]; z = V_vars["z"]; u = V_vars["u"]
    O = sets["O"]
    pickup_map = helpers["order_of_pickup_node"]
    delivery_map = helpers["order_of_delivery_node"]

    # Validate y-variables are integer (within tolerance)
    INT_TOL = 1e-4
    for o in O:
        for k in K:
            val = y[o][k].value() or 0
            if INT_TOL < val < 1 - INT_TOL:
                # fractional y — LP relaxation, no real integer solution
                return None

    sol = Solution(n_couriers=len(K))
    for k in K:
        out_arc = {}
        for i in V:
            for j in V:
                if i == j:
                    continue
                val = x[(i, j)][k].value() if (i, j) in x else 0
                if val and val > 0.5:
                    out_arc[i] = j

        route_nodes = []
        cur = DEPOT_ID
        visited = {DEPOT_ID}
        while cur in out_arc:
            nxt = out_arc[cur]
            if nxt in visited or nxt == DEPOT_ID:
                break
            route_nodes.append(nxt)
            visited.add(nxt)
            cur = nxt

        visited_nodes = [n for n in V_nd if (z[n][k].value() or 0) > 0.5]
        if len(route_nodes) < len(visited_nodes):
            route_nodes = sorted(visited_nodes,
                                  key=lambda n: u[n][k].value() or 0)

        for n in route_nodes:
            if n in pickup_map:
                sol.routes[k].append(Stop(n, pickup_map[n], "pickup"))
            elif n in delivery_map:
                sol.routes[k].append(Stop(n, delivery_map[n], "delivery"))
    return sol


# ── Main entry point ────────────────────────────────────────────────────────

def solve_lex_milp(
    inst: Instance,
    eps_e: float = 0.0,
    eps_p: float = 0.0,
    capacity: int = 3,
    big_M: Optional[float] = None,
    time_limit_per_stage: int = 600,
    solver_name: str = "GUROBI",
    verbose: bool = False,
    mandatory_assignment: bool = True,
) -> Tuple[Optional[Solution], Dict]:
    """
    Solve the MS-MDRP-TP MILP lexicographically in 5 stages.

    Parameters
    ----------
    eps_e, eps_p : tolerance allowed at Stages 1 and 2 (default 0 = pure lex)
    time_limit_per_stage : seconds budget for each Gurobi call

    Returns
    -------
    (solution, info) where info has:
        - status: 'Optimal' / 'Feasible' / 'Failed'
        - stages: list of 5 per-stage dicts with status/Z*/CPU
        - lex_obj: final LexObjective achieved (None if failed)
        - total_cpu: sum of CPU times across stages
    """
    info = {"stages": [], "total_cpu": 0.0, "status": "Failed", "lex_obj": None}

    # Bounds list grows after each stage
    bounds: List = []

    # ── Stage 1: min Z1e ────────────────────────────────────────────────────
    if verbose:
        print(f"  [Stage 1] min Z1e ...", flush=True)
    r = _stage1_min_z1e(inst, capacity, big_M, mandatory_assignment,
                          time_limit_per_stage, solver_name, verbose)
    info["stages"].append(dict(name="Z1e", status=r["status"],
                                  obj=r["obj"], cpu=r["cpu"]))
    info["total_cpu"] += r["cpu"]
    if r["obj"] is None:
        info["status"] = f"Failed at Stage 1: {r['status']}"
        return None, info
    Z1e_star = r["obj"]
    if verbose:
        print(f"  [Stage 1] Z1e* = {Z1e_star:.4f}  ({r['status']}, {r['cpu']:.1f}s)")

    Z1e_BOUND = Z1e_star + eps_e + max(1e-3, abs(Z1e_star) * 1e-4)
    bounds.append((
        lambda V, S, H: _z1_tier_expr("express", V, S, H),
        Z1e_BOUND,
        "bound_Z1e",
    ))

    # ── Stage 2: min Z1p s.t. Z1e bound ────────────────────────────────────
    if verbose:
        print(f"  [Stage 2] min Z1p s.t. Z1e <= {Z1e_star + eps_e:.4f} ...", flush=True)
    r = _stage_with_bounds(
        inst, capacity, big_M, mandatory_assignment,
        time_limit_per_stage, solver_name, verbose,
        stage_objective_fn=lambda V, S, H: _z1_tier_expr("premium", V, S, H),
        bounds=bounds, sense="min", obj_name="Z1p",
    )
    info["stages"].append(dict(name="Z1p", status=r["status"],
                                  obj=r["obj"], cpu=r["cpu"]))
    info["total_cpu"] += r["cpu"]
    if r["obj"] is None:
        info["status"] = f"Failed at Stage 2: {r['status']}"
        return None, info
    Z1p_star = r["obj"]
    if verbose:
        print(f"  [Stage 2] Z1p* = {Z1p_star:.4f}  ({r['status']}, {r['cpu']:.1f}s)")

    Z1p_BOUND = Z1p_star + eps_p + max(1e-3, abs(Z1p_star) * 1e-4)
    bounds.append((
        lambda V, S, H: _z1_tier_expr("premium", V, S, H),
        Z1p_BOUND,
        "bound_Z1p",
    ))

    # ── Stage 3: max Z2 s.t. Z1e, Z1p bounds ────────────────────────────────
    if verbose:
        print(f"  [Stage 3] max Z2 ...", flush=True)
    r = _stage_with_bounds(
        inst, capacity, big_M, mandatory_assignment,
        time_limit_per_stage, solver_name, verbose,
        stage_objective_fn=lambda V, S, H: _z2_expr(V, S, H),
        bounds=bounds, sense="max", obj_name="neg_Z2",
    )
    info["stages"].append(dict(name="Z2", status=r["status"],
                                  obj=r["obj"], cpu=r["cpu"]))
    info["total_cpu"] += r["cpu"]
    if r["obj"] is None:
        info["status"] = f"Failed at Stage 3: {r['status']}"
        return None, info
    Z2_star = r["obj"]
    if verbose:
        print(f"  [Stage 3] Z2* = {Z2_star:.4f}  ({r['status']}, {r['cpu']:.1f}s)")

    # For "max Z2", the constraint we add to later stages is Z2 >= Z2_star.
    # Add a tiny numerical slack so the next stage's solver doesn't fail
    # due to floating-point imprecision in -Z2_star.
    Z2_SLACK = max(1e-3, abs(Z2_star) * 1e-4)
    bounds.append((
        lambda V, S, H: -_z2_expr(V, S, H),   # -Z2 <= -(Z2_star - slack)  ⇔  Z2 >= Z2_star - slack
        -Z2_star + Z2_SLACK,
        "bound_Z2",
    ))

    # ── Stage 4: min Z3 s.t. all prior bounds ────────────────────────────────
    if verbose:
        print(f"  [Stage 4] min Z3 ...", flush=True)
    r = _stage_with_bounds(
        inst, capacity, big_M, mandatory_assignment,
        time_limit_per_stage, solver_name, verbose,
        stage_objective_fn=lambda V, S, H: _z3_expr(V, S),
        bounds=bounds, sense="min", obj_name="Z3",
    )
    info["stages"].append(dict(name="Z3", status=r["status"],
                                  obj=r["obj"], cpu=r["cpu"]))
    info["total_cpu"] += r["cpu"]
    if r["obj"] is None:
        info["status"] = f"Failed at Stage 4: {r['status']}"
        return None, info
    Z3_star = r["obj"]
    if verbose:
        print(f"  [Stage 4] Z3* = {Z3_star:.4f}  ({r['status']}, {r['cpu']:.1f}s)")

    Z3_SLACK = max(1e-3, abs(Z3_star) * 1e-4)
    bounds.append((
        lambda V, S, H: _z3_expr(V, S),
        Z3_star + Z3_SLACK,
        "bound_Z3",
    ))

    # ── Stage 5: min Z1n s.t. all prior bounds ───────────────────────────────
    if verbose:
        print(f"  [Stage 5] min Z1n ...", flush=True)
    r = _stage_with_bounds(
        inst, capacity, big_M, mandatory_assignment,
        time_limit_per_stage, solver_name, verbose,
        stage_objective_fn=lambda V, S, H: _z1_tier_expr("normal", V, S, H),
        bounds=bounds, sense="min", obj_name="Z1n",
    )
    info["stages"].append(dict(name="Z1n", status=r["status"],
                                  obj=r["obj"], cpu=r["cpu"]))
    info["total_cpu"] += r["cpu"]
    if r["obj"] is None:
        info["status"] = f"Failed at Stage 5: {r['status']}"
        return None, info
    Z1n_star = r["obj"]
    if verbose:
        print(f"  [Stage 5] Z1n* = {Z1n_star:.4f}  ({r['status']}, {r['cpu']:.1f}s)")

    # ── Recover final solution ──────────────────────────────────────────────
    sol = _recover_solution(inst, r["vars"], r["sets"], r["helpers"])
    lex = LexObjective(z1e=Z1e_star, z1p=Z1p_star, z2_neg=-Z2_star,
                         z3=Z3_star, z1n=Z1n_star)
    info["lex_obj"] = lex

    # Overall status: Optimal if every stage was Optimal
    all_opt = all(s["status"] == "Optimal" for s in info["stages"])
    info["status"] = "Optimal" if all_opt else "Feasible"

    return sol, info


# ============================================================================
#  HYBRID LEXICOGRAPHIC SOLVER (recommended for paper)
# ============================================================================

def solve_hybrid_lex_milp(
    inst: Instance,
    eps_e: float = 0.0,
    eps_p: float = 0.0,
    beta:  float = 0.5,    # weight on Z2 (profit; we minimise -beta*Z2)
    gamma: float = 0.3,    # weight on Z3 (imbalance)
    delta: float = 0.1,    # weight on Z1n (Normal delay)
    capacity: int = 3,
    big_M: Optional[float] = None,
    time_limit_per_stage: int = 600,
    solver_name: str = "GUROBI",
    verbose: bool = False,
    mandatory_assignment: bool = True,
) -> Tuple[Optional[Solution], Dict]:
    """
    Hybrid lexicographic MILP for MS-MDRP-TP.

    Formulation:
      Stage 1: min Z1e
      Stage 2: min Z1p              s.t. Z1e <= Z1e* + eps_e
      Stage 3: min -beta*Z2 + gamma*Z3 + delta*Z1n
                                    s.t. Z1e bound, Z1p bound

    This protects customer SLAs (Express, Premium) with strict lexicographic
    priority while jointly optimising the operational trade-offs (profit,
    balance, Normal delay) at the final stage.

    Returns (solution, info). info contains stage-wise breakdown and the
    final LexObjective tuple.
    """
    info = {"stages": [], "total_cpu": 0.0, "status": "Failed", "lex_obj": None}
    bounds: List = []

    # ── Stage 1: min Z1e ────────────────────────────────────────────────────
    if verbose:
        print(f"  [Stage 1] min Z1e ...", flush=True)
    r = _stage1_min_z1e(inst, capacity, big_M, mandatory_assignment,
                          time_limit_per_stage, solver_name, verbose)
    info["stages"].append(dict(name="Z1e", status=r["status"],
                                  obj=r["obj"], cpu=r["cpu"]))
    info["total_cpu"] += r["cpu"]
    if r["obj"] is None:
        info["status"] = f"Failed at Stage 1: {r['status']}"
        return None, info
    Z1e_star = r["obj"]
    if verbose:
        print(f"  [Stage 1] Z1e* = {Z1e_star:.4f}  "
              f"({r['status']}, {r['cpu']:.1f}s)")

    Z1e_BOUND = Z1e_star + eps_e + max(1e-3, abs(Z1e_star) * 1e-4)
    bounds.append((
        lambda V, S, H: _z1_tier_expr("express", V, S, H),
        Z1e_BOUND,
        "bound_Z1e",
    ))

    # ── Stage 2: min Z1p s.t. Z1e bound ─────────────────────────────────────
    if verbose:
        print(f"  [Stage 2] min Z1p s.t. Z1e <= {Z1e_BOUND:.4f} ...",
              flush=True)
    r = _stage_with_bounds(
        inst, capacity, big_M, mandatory_assignment,
        time_limit_per_stage, solver_name, verbose,
        stage_objective_fn=lambda V, S, H: _z1_tier_expr("premium", V, S, H),
        bounds=bounds, sense="min", obj_name="Z1p",
    )
    info["stages"].append(dict(name="Z1p", status=r["status"],
                                  obj=r["obj"], cpu=r["cpu"]))
    info["total_cpu"] += r["cpu"]
    if r["obj"] is None:
        info["status"] = f"Failed at Stage 2: {r['status']}"
        return None, info
    Z1p_star = r["obj"]
    if verbose:
        print(f"  [Stage 2] Z1p* = {Z1p_star:.4f}  "
              f"({r['status']}, {r['cpu']:.1f}s)")

    Z1p_BOUND = Z1p_star + eps_p + max(1e-3, abs(Z1p_star) * 1e-4)
    bounds.append((
        lambda V, S, H: _z1_tier_expr("premium", V, S, H),
        Z1p_BOUND,
        "bound_Z1p",
    ))

    # ── Stage 3: weighted aggregate of Z2, Z3, Z1n ─────────────────────────
    # Objective:  -beta*Z2 + gamma*Z3 + delta*Z1n   (all minimised)
    if verbose:
        print(f"  [Stage 3] min -beta*Z2 + gamma*Z3 + delta*Z1n "
              f"(beta={beta}, gamma={gamma}, delta={delta}) ...", flush=True)

    def stage3_objective(V, S, H):
        z2_expr  = _z2_expr(V, S, H)
        z3_expr  = _z3_expr(V, S)
        z1n_expr = _z1_tier_expr("normal", V, S, H)
        return -beta * z2_expr + gamma * z3_expr + delta * z1n_expr

    r = _stage_with_bounds(
        inst, capacity, big_M, mandatory_assignment,
        time_limit_per_stage, solver_name, verbose,
        stage_objective_fn=stage3_objective,
        bounds=bounds, sense="min", obj_name="weighted_stage3",
    )
    info["stages"].append(dict(name="W3", status=r["status"],
                                  obj=r["obj"], cpu=r["cpu"]))
    info["total_cpu"] += r["cpu"]
    if r["obj"] is None:
        info["status"] = f"Failed at Stage 3: {r['status']}"
        return None, info

    # Extract individual component values from the final model
    V_vars = r["vars"]; S = r["sets"]; H = r["helpers"]
    z2_val  = pulp.value(_z2_expr(V_vars, S, H))
    z3_val  = pulp.value(_z3_expr(V_vars, S))
    z1n_val = pulp.value(_z1_tier_expr("normal", V_vars, S, H))

    if verbose:
        print(f"  [Stage 3] Z2={z2_val:.4f}  Z3={z3_val:.4f}  Z1n={z1n_val:.4f}  "
              f"({r['status']}, {r['cpu']:.1f}s)")

    # ── Recover final solution ──────────────────────────────────────────────
    sol = _recover_solution(inst, V_vars, S, H)
    if sol is None:
        info["status"] = "Failed: solution not integer-feasible"
        return None, info

    lex = LexObjective(
        z1e=Z1e_star, z1p=Z1p_star,
        z2_neg=-z2_val, z3=z3_val, z1n=z1n_val,
    )
    info["lex_obj"] = lex
    all_opt = all(s["status"] == "Optimal" for s in info["stages"])
    info["status"] = "Optimal" if all_opt else "Feasible"
    return sol, info
