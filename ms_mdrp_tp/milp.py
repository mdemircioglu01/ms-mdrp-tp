"""
ms_mdrp_tp/milp.py
-------------------
Exact MILP model for MS-MDRP-TP, implemented with PuLP.

Tightened formulation (v2): introduces a visit variable z[i,k] tying
each non-depot node to a single courier, enforces flow-visit consistency,
and tracks on-board load q[i,k] for proper capacity.

Decision variables
------------------
    x[i,j,k] in {0,1}   arc usage
    y[o,k]   in {0,1}   order assignment
    z[i,k]   in {0,1}   node i visited by courier k
    q[i,k]   >= 0       on-board load at node i for courier k
    t[i,k]   >= 0       arrival time at node i
    u[i,k]   >= 0       MTZ visit position
    d[o]     >= 0       tier-weighted delay
    L[k]     >= 0       courier workload
    delta[k] >= 0       L1 deviation from fleet mean
"""

from __future__ import annotations
import time
from typing import Tuple, Optional, Dict, List

import pulp

from .instance import Instance, DEPOT_ID, TIER_DEADLINE, TIER_PENALTY
from .solution import Solution, Stop


def build_and_solve_milp(
    inst: Instance,
    alpha: float = 1.0, beta: float = 0.5, gamma: float = 0.3,
    capacity: int = 3,
    big_M: Optional[float] = None,
    time_limit: int = 600,
    solver_name: str = "PULP_CBC_CMD",
    verbose: bool = False,
    mandatory_assignment: bool = True,
) -> Tuple[Optional[Solution], Dict]:
    """
    Build and solve the MS-MDRP-TP MILP. Returns (solution, info).

    info keys: status, raw_status, objective, cpu_time, z1, z2, z3.
    """
    t_start = time.time()

    # ── sets and parameters ──────────────────────────────────────────────────
    K = list(range(len(inst.couriers)))
    O = [o.id for o in inst.orders]
    V = list(range(inst.n_nodes))
    V_nd = [v for v in V if v != DEPOT_ID]
    A = [(i, j) for i in V for j in V if i != j]

    tau = inst.travel_time
    if big_M is None:
        # Tight horizon-based bound: anything beyond ~3× planning horizon is unreachable
        big_M = 2 * inst.planning_horizon + 2 * float(tau.max()) + 50.0

    res_of   = {o.id: o.restaurant_id    for o in inst.orders}
    cus_of   = {o.id: o.customer_id      for o in inst.orders}
    tier_of  = {o.id: o.tier             for o in inst.orders}
    place_of = {o.id: o.placement_time   for o in inst.orders}
    prep_of  = {o.id: o.prep_time        for o in inst.orders}
    fee_of   = {o.id: o.fee              for o in inst.orders}
    T_h      = TIER_DEADLINE
    pi_h     = TIER_PENALTY
    c_k      = {k: inst.couriers[k].cost_per_min for k in K}

    # Each order has a dedicated pickup node and a dedicated delivery node.
    pickup_node_of_order   = {o.id: o.restaurant_id for o in inst.orders}
    delivery_node_of_order = {o.id: o.customer_id   for o in inst.orders}
    order_of_pickup_node   = {n: oid for oid, n in pickup_node_of_order.items()}
    order_of_delivery_node = {n: oid for oid, n in delivery_node_of_order.items()}

    def node_role(n):
        """Return ('pickup', oid) or ('delivery', oid) for non-depot node n."""
        if n in order_of_pickup_node:
            return ("pickup", order_of_pickup_node[n])
        if n in order_of_delivery_node:
            return ("delivery", order_of_delivery_node[n])
        return (None, None)

    N = len(V)

    # ── model ────────────────────────────────────────────────────────────────
    m = pulp.LpProblem("MS_MDRP_TP", pulp.LpMinimize)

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

    # ── objective ────────────────────────────────────────────────────────────
    Z1 = pulp.lpSum(pi_h[tier_of[o]] * d[o] for o in O)
    Z2 = (pulp.lpSum(fee_of[o] * y[o][k] for o in O for k in K)
          - pulp.lpSum(c_k[k] * L[k] for k in K))
    Z3 = pulp.lpSum(delta[k] for k in K)

    if mandatory_assignment:
        m += alpha * Z1 - beta * Z2 + gamma * Z3, "Z"
    else:
        REJECT = {"express": 1e6, "premium": 5e5, "normal": 1e5}
        rejection = pulp.lpSum(
            REJECT[tier_of[o]] *
            (1 - pulp.lpSum(y[o][k] for k in K))
            for o in O
        )
        m += alpha * Z1 - beta * Z2 + gamma * Z3 + rejection, "Z"

    # ── constraints ──────────────────────────────────────────────────────────

    # C1: order assignment
    for o in O:
        if mandatory_assignment:
            m += pulp.lpSum(y[o][k] for k in K) == 1, f"C1_{o}"
        else:
            m += pulp.lpSum(y[o][k] for k in K) <= 1, f"C1_{o}"

    # C2: visit-assignment coupling (THE KEY FIX)
    # The pickup node of o is visited by k iff o is assigned to k. Same for cus.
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

    # C4: depot — single departure and matching return per courier.
    # Return-to-depot is needed for flow conservation balance (C3),
    # but its travel cost is NOT included in workload L_k (see C11),
    # to match the physical convention in solution.py.
    for k in K:
        depot_out = pulp.lpSum(x[(DEPOT_ID, j)][k] for j in V if j != DEPOT_ID)
        depot_in  = pulp.lpSum(x[(j, DEPOT_ID)][k] for j in V if j != DEPOT_ID)
        m += depot_out <= 1, f"C4out_{k}"
        m += depot_in  <= 1, f"C4in_{k}"
        m += depot_out == depot_in, f"C4bal_{k}"
        # if courier visits any node, it must leave depot
        for i in V_nd:
            m += depot_out >= z[i][k], f"C4dep_{i}_{k}"

    # C5: arrival time propagation along used arcs
    # NOTE: skip arcs returning to depot, since t[depot]=0 conflicts with
    #       any positive travel time back to depot.
    for (i, j) in A:
        if j == DEPOT_ID:
            continue
        for k in K:
            if i == DEPOT_ID:
                m += t[j][k] >= tau[i, j] - big_M * (1 - x[(i, j)][k]), \
                     f"C5d_{j}_{k}"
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

    # C8: tier-weighted delay
    for o in O:
        for k in K:
            m += (d[o] >= t[cus_of[o]][k] - place_of[o]
                  - T_h[tier_of[o]] - big_M * (1 - y[o][k])), f"C8_{o}_{k}"

    # C9: capacity via on-board load tracking.
    # q[i,k] is the number of packages on board when courier k visits node i.
    # Pickups increase load by 1, deliveries decrease by 1.
    # The upper bound q[i,k] <= capacity (set at variable declaration) enforces
    # the simultaneous-carry capacity, NOT a total-served limit.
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
            # Lower bound on q[j]: enforced when arc (i,j) is used
            if i == DEPOT_ID:
                # Starting from depot, load before arrival is 0
                m += q[j][k] >= delta_load - big_M * (1 - x[(i, j)][k]), \
                     f"C9lo_d_{j}_{k}"
            else:
                m += q[j][k] >= q[i][k] + delta_load - big_M * (1 - x[(i, j)][k]), \
                     f"C9lo_{i}_{j}_{k}"
            # Upper bound on q[j]: matching tightness for the load drop on delivery
            # (without this, q can stay too high after a delivery and capacity
            #  becomes a sham)
            if i == DEPOT_ID:
                m += q[j][k] <= delta_load + big_M * (1 - x[(i, j)][k]), \
                     f"C9hi_d_{j}_{k}"
            else:
                m += q[j][k] <= q[i][k] + delta_load + big_M * (1 - x[(i, j)][k]), \
                     f"C9hi_{i}_{j}_{k}"

    # q tied to visit: if node not visited by k, q[i][k] = 0
    for i in V_nd:
        for k in K:
            m += q[i][k] <= capacity * z[i][k], f"C9z_{i}_{k}"

    # C10: subtour elimination (MTZ) on non-depot nodes
    for k in K:
        for (i, j) in A:
            if i == DEPOT_ID or j == DEPOT_ID:
                continue
            m += (u[i][k] - u[j][k] + N * x[(i, j)][k] <= N - 1), \
                 f"MTZ_{i}_{j}_{k}"
        for i in V_nd:
            m += u[i][k] <= N * z[i][k], f"MTZ_z_{i}_{k}"

    # C11: workload — sum of travel times along used arcs EXCLUDING
    # the final return-to-depot arc. This matches the physical convention
    # in solution.py (Solution.courier_workloads), where a courier's
    # active work ends at the last delivery.
    for k in K:
        m += L[k] == pulp.lpSum(tau[i, j] * x[(i, j)][k]
                                for (i, j) in A if j != DEPOT_ID), \
             f"C11_{k}"

    # C12: linearised workload balance
    if len(K) > 1:
        Lbar = pulp.lpSum(L[k] for k in K) / len(K)
        for k in K:
            m += delta[k] >= L[k] - Lbar, f"C12a_{k}"
            m += delta[k] >= Lbar - L[k], f"C12b_{k}"

    # ── solve ────────────────────────────────────────────────────────────────
    if solver_name in ("GUROBI", "GUROBI_CMD"):
        # Try in-process gurobipy first (faster, no file I/O), fall back to
        # command-line interface if not installed.
        try:
            solver = pulp.GUROBI(timeLimit=time_limit, msg=verbose,
                                  MIPGap=0.01)
            if not solver.available():
                raise RuntimeError("gurobipy not available")
        except (AttributeError, RuntimeError, Exception):
            solver = pulp.GUROBI_CMD(timeLimit=time_limit, msg=verbose,
                                       options=[("MIPGap", 0.01)])
    else:
        solver = pulp.PULP_CBC_CMD(
            timeLimit=time_limit, msg=verbose,
            presolve=False, cuts=False,
        )

    m.solve(solver)
    cpu = time.time() - t_start

    obj_val = pulp.value(m.objective)
    raw_status = pulp.LpStatus[m.status]

    has_assignment = obj_val is not None and any(
        (y[o][k].value() or 0) > 0.5
        for o in O for k in K
    )

    # CBC bug: PuLP reports m.status=Optimal even when CBC stopped on time
    # limit. Detect this by comparing elapsed CPU vs the requested limit.
    timed_out = (time_limit is not None) and (cpu >= 0.95 * time_limit)

    if has_assignment:
        if raw_status == "Optimal" and not timed_out:
            status = "Optimal"
        else:
            status = "Feasible"
    else:
        status = raw_status

    info = {
        "status":     status,
        "raw_status": raw_status,
        "objective":  obj_val,
        "cpu_time":   cpu,
        "z1":         pulp.value(Z1),
        "z2":         pulp.value(Z2),
        "z3":         pulp.value(Z3),
    }

    if not has_assignment:
        return None, info

    sol = _recover_solution_from_milp(inst, x, y, z, t, u, K, V, V_nd,
                                        order_of_pickup_node,
                                        order_of_delivery_node)
    return sol, info


def _recover_solution_from_milp(inst, x, y, z, t, u, K, V, V_nd,
                                  pickup_map, delivery_map) -> Solution:
    """Follow arcs from depot for each courier; fall back to u-sort if needed."""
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
                oid = pickup_map[n]
                sol.routes[k].append(Stop(n, oid, "pickup"))
            elif n in delivery_map:
                oid = delivery_map[n]
                sol.routes[k].append(Stop(n, oid, "delivery"))

    return sol
