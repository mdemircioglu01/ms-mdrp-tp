"""
ME7 — Penalty Weight Sensitivity (π^h ±50%)
============================================

Tests robustness of tier-protection conclusions to the calibration
of the relative tier penalty magnitudes π^e : π^p : π^n.

Baseline:  10 : 4 : 1   (paper default)
Lower:     10 : 2 : 0.5 (±50% downward)
Upper:     10 : 6 : 1.5 (±50% upward)

Note that π^e is anchored at 10 (Express is the protected tier);
we perturb the lower-tier penalties to test whether the relative
ordering matters for the lex-aware ALNS conclusions.

Runs HLex ALNS on D2 (15 orders, 3 couriers) under scenario S2
with 5 seeds for each calibration.

USAGE:
    python run_me7_penalty_sensitivity.py
"""
from __future__ import annotations
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
from ms_mdrp_tp.instance import generate_instance, assign_tiers
from ms_mdrp_tp.alns_lex import run_alns_lex, ALNSLexParams
from ms_mdrp_tp.objective_lex import compute_lex_objective
import ms_mdrp_tp.instance as instmod


def run_one(n_orders, n_couriers, n_restaurants, tier_ratios,
            penalty_e, penalty_p, penalty_n,
            seed, n_iter):
    """Run one HLex ALNS with given penalty weights."""
    # The penalty weights are stored as module-level dictionaries.
    # Override them temporarily for this run.
    saved = instmod.TIER_PENALTY.copy()
    instmod.TIER_PENALTY["express"] = penalty_e
    instmod.TIER_PENALTY["premium"] = penalty_p
    instmod.TIER_PENALTY["normal"]  = penalty_n
    try:
        inst = generate_instance(
            n_orders=n_orders, n_couriers=n_couriers,
            n_restaurants=n_restaurants, tier_ratios=tier_ratios,
            seed=seed,
        )
        params = ALNSLexParams(seed=seed, n_iter=n_iter,
                                beta=0.5, gamma=0.3, delta=0.1)
        sol, _ = run_alns_lex(inst, params=params)
        obj = compute_lex_objective(sol, inst)
        return obj
    finally:
        instmod.TIER_PENALTY.clear()
        instmod.TIER_PENALTY.update(saved)


def main():
    N_ORDERS, N_COURIERS, N_REST = 15, 3, 3
    TIER_RATIOS = (0.10, 0.30, 0.60)   # S2 baseline
    N_ITER = 200
    SEEDS = [42, 43, 44]

    CONFIGS = [
        ("Lower (−50%)",  10, 2, 0.5),
        ("Baseline",      10, 4, 1.0),
        ("Upper (+50%)",  10, 6, 1.5),
    ]

    print("=" * 65)
    print("  ME7 — Penalty Weight Sensitivity (π^h relative magnitudes)")
    print("=" * 65)
    print(f"  Instance: D2 ({N_ORDERS} orders, {N_COURIERS} couriers, "
          f"S2 ratios)")
    print(f"  ALNS iter = {N_ITER}, seeds = {SEEDS}")
    print()

    all_results = {}
    for label, pe, pp, pn in CONFIGS:
        print(f"--- {label}: (π^e, π^p, π^n) = ({pe}, {pp}, {pn}) ---")
        objs = []
        for s in SEEDS:
            obj = run_one(N_ORDERS, N_COURIERS, N_REST, TIER_RATIOS,
                          pe, pp, pn, s, N_ITER)
            objs.append(obj)
            print(f"  seed {s}: Z1e={obj.z1e:.3f} Z1p={obj.z1p:.3f} "
                  f"Z1n={obj.z1n:.3f} Z2={obj.z2:.3f}")
        z1e = [o.z1e for o in objs]
        z1p = [o.z1p for o in objs]
        z1n = [o.z1n for o in objs]
        z2  = [o.z2  for o in objs]
        print(f"  AVG: Z1e={np.mean(z1e):.3f}±{np.std(z1e):.3f} "
              f"Z1p={np.mean(z1p):.3f}±{np.std(z1p):.3f} "
              f"Z1n={np.mean(z1n):.3f}±{np.std(z1n):.3f} "
              f"Z2={np.mean(z2):.3f}±{np.std(z2):.3f}")
        all_results[label] = objs
        print()

    print("=" * 65)
    print("  SUMMARY — Table for paper")
    print("=" * 65)
    print(f"  {'Calibration':<18} {'Z1e':>14} {'Z1p':>14} "
          f"{'Z1n':>14} {'Z2':>14}")
    print("  " + "-" * 75)
    for label, _, _, _ in CONFIGS:
        objs = all_results[label]
        z1e = [o.z1e for o in objs]
        z1p = [o.z1p for o in objs]
        z1n = [o.z1n for o in objs]
        z2  = [o.z2  for o in objs]
        print(f"  {label:<18} "
              f"{np.mean(z1e):6.3f}±{np.std(z1e):.3f}  "
              f"{np.mean(z1p):6.3f}±{np.std(z1p):.3f}  "
              f"{np.mean(z1n):6.3f}±{np.std(z1n):.3f}  "
              f"{np.mean(z2):6.3f}±{np.std(z2):.3f}")


if __name__ == "__main__":
    main()
