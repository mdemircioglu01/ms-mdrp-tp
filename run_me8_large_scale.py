"""
ME8 — Large-Scale Scalability Test (RUN ON LOCAL MACHINE)
==========================================================

Tests the lex-aware ALNS on instance sizes beyond the D1-D5 set
reported in the main paper. Goal: address Reviewer concern that
"50 orders is not large-scale for meal delivery platforms".

Configuration grid:
  D6:  75 orders,  10 couriers,  6 restaurants
  D7: 100 orders,  12 couriers,  8 restaurants
  D8: 200 orders,  20 couriers, 15 restaurants
  D9: 300 orders,  30 couriers, 20 restaurants
  D10: 500 orders, 50 couriers, 30 restaurants

For each instance:
  * 3 seeds (42, 43, 44)
  * ALNS iter = 500 (same as Wilcoxon experiments)
  * Reports: per-tier delay (Z1e, Z1p, Z1n), profit (Z2),
    workload imbalance (Z3), wall-clock time

USAGE:
    Place this file alongside other run_*.py scripts in the
    pickup\ folder (one level above ms_mdrp_tp\), then:

        python run_me8_large_scale.py 2>&1 | tee me8_results.txt

EXPECTED RUNTIME (rough estimate on a modern laptop with Gurobi):
    D6:   ~30 sec/seed   → 1-2 min total
    D7:   ~2 min/seed    → 6-8 min total
    D8:   ~8 min/seed    → 25-30 min total
    D9:   ~25 min/seed   → 1.5 hours total
    D10:  ~1 hour/seed   → 3 hours total
    GRAND TOTAL:         ~5-6 hours

If D9 or D10 take too long, kill the script — partial results are
still useful (the script prints incrementally).

If you want a SHORTER run, set RUN_D9 = False and RUN_D10 = False
at the top of main(); D6-D8 alone takes ~40 minutes.
"""
from __future__ import annotations
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
from ms_mdrp_tp.instance import generate_instance
from ms_mdrp_tp.alns_lex import run_alns_lex, ALNSLexParams
from ms_mdrp_tp.objective_lex import compute_lex_objective


def run_one(n_orders, n_couriers, n_restaurants, n_iter, seed,
            tier_ratios=(0.10, 0.30, 0.60)):
    """Run a single ALNS-lex on a synthetic instance."""
    # Scale planning horizon with instance size (preserves density).
    horizon = max(120.0, n_orders * 2.5)
    inst = generate_instance(
        n_orders=n_orders, n_couriers=n_couriers,
        n_restaurants=n_restaurants, tier_ratios=tier_ratios,
        planning_horizon=horizon, seed=seed,
    )
    params = ALNSLexParams(
        seed=seed, n_iter=n_iter,
        beta=0.5, gamma=0.3, delta=0.1,
        eps_e=0.0, eps_p=0.0,
    )
    t0 = time.time()
    sol, hist = run_alns_lex(inst, params=params)
    elapsed = time.time() - t0
    obj = compute_lex_objective(sol, inst)
    return obj, elapsed


def main():
    # ── Configurations ──────────────────────────────────────────
    # Format: (label, n_orders, n_couriers, n_restaurants)
    CONFIGS = [
        ("D6",   75, 10,  6),
        ("D7",  100, 12,  8),
        ("D8",  200, 20, 15),
        ("D9",  300, 30, 20),   # set RUN_LARGE = False to skip
        ("D10", 500, 50, 30),
    ]

    RUN_LARGE = True            # set False to skip D9, D10
    SEEDS = [42, 43, 44]
    N_ITER = 500

    if not RUN_LARGE:
        CONFIGS = CONFIGS[:3]   # D6-D8 only

    print("=" * 70)
    print("  ME8 — Large-Scale Scalability of Lex-Aware ALNS")
    print("=" * 70)
    print(f"  ALNS iter = {N_ITER}, seeds = {SEEDS}")
    print(f"  Configurations: {[c[0] for c in CONFIGS]}")
    print()

    all_results = {}

    for label, n_o, n_c, n_r in CONFIGS:
        print(f"\n=== {label}: {n_o} orders, {n_c} couriers, "
              f"{n_r} restaurants ===", flush=True)
        seed_results = []
        for s in SEEDS:
            obj, elapsed = run_one(n_o, n_c, n_r, N_ITER, s)
            seed_results.append((obj, elapsed))
            print(f"  seed {s}: t={elapsed:6.1f}s "
                  f"Z1e={obj.z1e:7.2f} Z1p={obj.z1p:7.2f} "
                  f"Z1n={obj.z1n:8.2f} Z2={obj.z2:7.2f}", flush=True)

        # Aggregate
        z1e = [r[0].z1e for r in seed_results]
        z1p = [r[0].z1p for r in seed_results]
        z1n = [r[0].z1n for r in seed_results]
        z2  = [r[0].z2  for r in seed_results]
        times = [r[1] for r in seed_results]
        print(f"  AVG: t={np.mean(times):.1f}±{np.std(times):.1f}s "
              f"Z1e={np.mean(z1e):.2f}±{np.std(z1e):.2f} "
              f"Z1p={np.mean(z1p):.2f}±{np.std(z1p):.2f} "
              f"Z1n={np.mean(z1n):.2f}±{np.std(z1n):.2f} "
              f"Z2={np.mean(z2):.2f}±{np.std(z2):.2f}")
        all_results[label] = {
            "n_orders": n_o, "n_couriers": n_c, "n_restaurants": n_r,
            "z1e": z1e, "z1p": z1p, "z1n": z1n, "z2": z2,
            "times": times,
        }

    # ── Final summary table (paper format) ──────────────────────
    print()
    print("=" * 80)
    print("  TABLE 11 — Large-scale scalability of lex-aware ALNS")
    print("=" * 80)
    print(f"  {'Instance':<10} {'|O|':>6} {'|K|':>5} {'CPU (s)':>14} "
          f"{'Z1e':>13} {'Z1p':>13} {'Z2':>12}")
    print("  " + "-" * 78)
    for label in [c[0] for c in CONFIGS]:
        if label not in all_results:
            continue
        r = all_results[label]
        cpu_m, cpu_s = np.mean(r["times"]), np.std(r["times"])
        z1e_m, z1e_s = np.mean(r["z1e"]), np.std(r["z1e"])
        z1p_m, z1p_s = np.mean(r["z1p"]), np.std(r["z1p"])
        z2_m,  z2_s  = np.mean(r["z2"]),  np.std(r["z2"])
        print(f"  {label:<10} {r['n_orders']:>6} {r['n_couriers']:>5} "
              f"{cpu_m:>7.1f} ± {cpu_s:4.1f}  "
              f"{z1e_m:>5.2f} ± {z1e_s:4.2f}  "
              f"{z1p_m:>5.2f} ± {z1p_s:4.2f}  "
              f"{z2_m:>5.2f} ± {z2_s:4.2f}")

    # ── Throughput metric ───────────────────────────────────────
    print()
    print("  THROUGHPUT (orders / second of CPU time):")
    for label in [c[0] for c in CONFIGS]:
        if label not in all_results:
            continue
        r = all_results[label]
        thru = r["n_orders"] / np.mean(r["times"])
        print(f"    {label}: {thru:.2f} orders/s = "
              f"{thru*3600:.0f} orders/hour throughput "
              f"(per-instance CPU)")


if __name__ == "__main__":
    main()
