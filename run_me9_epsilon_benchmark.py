"""
ME9 — ε-Constraint Pareto Frontier Benchmark
==============================================

Reviewer-requested comparison: the classical ε-constraint
multi-objective method versus the hybrid lexicographic formulation.

For each small instance (D1, D2, D3) we:
  1. Solve the hybrid lex MILP (the eps_e = eps_p = 0 special case).
  2. Sweep the ε-constraint MILP over a grid of (eps_e, eps_p)
     values, tracing the Pareto frontier between tier protection
     (Z1e, Z1p) and the Level-3 operational scalar L3.
  3. Report where the hybrid lex point sits on that frontier.

The key managerial finding this produces: the hybrid lex point
(eps = 0) is the strictest tier-protection corner of the frontier;
relaxing eps trades tier delay for operational improvement, and the
frontier quantifies that trade-off exactly.

USAGE
-----
Place in the pickup/ folder (alongside other run_*.py) and run:

    python run_me9_epsilon_benchmark.py > me9_results.txt 2>&1

Requires Gurobi. Each MILP solve on D1-D3 takes seconds to a few
minutes; the full sweep is roughly 10-20 minutes on D1-D3.
"""
from __future__ import annotations
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from ms_mdrp_tp.instance import generate_instance, SCENARIOS
from ms_mdrp_tp.milp_lex import solve_hybrid_lex_milp
from ms_mdrp_tp.milp_epsilon import solve_epsilon_milp
from ms_mdrp_tp.objective_lex import compute_lex_objective

# Level-3 weights — must match the hybrid lex experiments
BETA, GAMMA, DELTA = 0.5, 0.3, 0.1

# Instances to test (small enough for exact MILP)
INSTANCES = [
    ("D1", 10, 2, 3),
    ("D2", 15, 3, 4),
    ("D3", 20, 3, 5),
]

# ε grid (minutes). (0,0) is the hybrid lex corner.
EPS_GRID = [
    (0.0, 0.0),
    (0.5, 1.0),
    (1.0, 2.0),
    (2.0, 4.0),
    (5.0, 8.0),
]

TIME_LIMIT = 600   # seconds per MILP solve


def l3_of(obj):
    return -BETA * obj.z2 + GAMMA * obj.z3 + DELTA * obj.z1n


def main():
    print("=" * 70)
    print("  ME9 — ε-Constraint Pareto Frontier Benchmark")
    print("=" * 70)
    print(f"  Level-3 weights: beta={BETA}, gamma={GAMMA}, delta={DELTA}")
    print(f"  ε grid: {EPS_GRID}")
    print()

    for label, n_o, n_k, n_r in INSTANCES:
        print("\n" + "=" * 70)
        print(f"  Instance {label}: {n_o} orders, {n_k} couriers, "
              f"{n_r} restaurants")
        print("=" * 70)

        inst = generate_instance(
            n_orders=n_o, n_couriers=n_k, n_restaurants=n_r,
            tier_ratios=SCENARIOS["S2"], seed=42,
        )

        # ── Reference: hybrid lex MILP ────────────────────────────────────
        print(f"\n  [HYBRID LEX] solving full lexicographic MILP ...",
              flush=True)
        t0 = time.time()
        sol_lex, info_lex = solve_hybrid_lex_milp(
            inst, eps_e=0.0, eps_p=0.0,
            beta=BETA, gamma=GAMMA, delta=DELTA,
            time_limit_per_stage=TIME_LIMIT, verbose=False,
        )
        t_lex = time.time() - t0
        if info_lex["lex_obj"] is not None:
            o = info_lex["lex_obj"]
            print(f"  HLex: Z1e={o.z1e:.3f} Z1p={o.z1p:.3f} "
                  f"L3={l3_of(o):.3f}  status={info_lex['status']}  "
                  f"({t_lex:.1f}s)")
            hlex_l3 = l3_of(o)
        else:
            print(f"  HLex FAILED: {info_lex['status']}")
            hlex_l3 = None

        # ── ε-constraint sweep ────────────────────────────────────────────
        print(f"\n  [ε-CONSTRAINT SWEEP]")
        print(f"  {'eps_e':>6} {'eps_p':>6} | {'Z1e':>8} {'Z1p':>8} "
              f"{'Z2':>9} {'Z3':>8} {'L3':>9} | {'status':>10} {'CPU':>7}")
        print("  " + "-" * 78)

        frontier = []
        for eps_e, eps_p in EPS_GRID:
            sol, info = solve_epsilon_milp(
                inst, eps_e=eps_e, eps_p=eps_p,
                beta=BETA, gamma=GAMMA, delta=DELTA,
                time_limit=TIME_LIMIT, verbose=False,
            )
            if info["lex_obj"] is not None:
                o = info["lex_obj"]
                print(f"  {eps_e:>6.1f} {eps_p:>6.1f} | "
                      f"{o.z1e:>8.3f} {o.z1p:>8.3f} {o.z2:>9.3f} "
                      f"{o.z3:>8.3f} {info['l3']:>9.3f} | "
                      f"{info['status']:>10} {info['cpu']:>6.1f}s",
                      flush=True)
                frontier.append((eps_e, eps_p, o.z1e, o.z1p,
                                 info["l3"], info["status"]))
            else:
                print(f"  {eps_e:>6.1f} {eps_p:>6.1f} | "
                      f"{'---':>8} {'---':>8} {'---':>9} {'---':>8} "
                      f"{'---':>9} | {info['status']:>10} "
                      f"{info['cpu']:>6.1f}s", flush=True)

        # ── Locate hybrid lex on the frontier ─────────────────────────────
        print(f"\n  [INTERPRETATION]")
        if hlex_l3 is not None and frontier:
            eps0 = [f for f in frontier if f[0] == 0.0 and f[1] == 0.0]
            if eps0:
                e_l3 = eps0[0][4]
                print(f"  Hybrid lex L3 = {hlex_l3:.3f}")
                print(f"  ε=(0,0) L3    = {e_l3:.3f}")
                print(f"  → The two coincide (both are the strictest "
                      f"tier-protection corner): "
                      f"{'YES' if abs(hlex_l3 - e_l3) < 0.01 else 'NO'}")
            l3_best = min(f[4] for f in frontier)
            l3_at_0 = eps0[0][4] if eps0 else None
            if l3_at_0 is not None and l3_best < l3_at_0:
                improvement = (l3_at_0 - l3_best) / abs(l3_at_0) * 100
                print(f"  → Relaxing ε reduces L3 by up to "
                      f"{improvement:.1f}% (operational gain bought "
                      f"with tier-delay budget).")


if __name__ == "__main__":
    main()
