"""
ME10 — Real-Instance Benchmark on Grubhub MDRP Library
========================================================

Reviewer-requested benchmark: validate the lex-aware ALNS on
real-world instances from the public Grubhub MDRP library
(Reyes et al. 2018) rather than on the synthetic instances used
for the main computational study.

PRE-REQUISITE
-------------
Clone the Grubhub library into a folder alongside this script:

    cd "C:\\Python Workspace"
    git clone https://github.com/grubhub/mdrplib.git

After cloning, the path
    C:\\Python Workspace\\mdrplib\\public_instances
should contain the 240 instance folders (e.g., 0o50s1t100p100).

USAGE
-----
    python run_me10_grubhub_benchmark.py > me10_results.txt 2>&1

What this script does
---------------------
1. Selects a small, representative subset of Grubhub instances
   (seeds 0-2, "o50" size reduction, "s1" historical schedule).
2. Loads each via the Grubhub loader and overlays a synthetic
   tier mix (scenario S2: 10/30/60).
3. Caps order count at 50 (matching D5 in the synthetic study) so
   runtime stays reasonable.
4. Runs the lex-aware ALNS with 500 iterations × 3 seeds.
5. Reports tier protection metrics, profit, and CPU time.

EXPECTED RUNTIME
----------------
Roughly 2-3 hours on a single core for 3 instances × 3 seeds.
If too slow, set N_ITER lower (e.g., 200) at the top of main().
"""
from __future__ import annotations
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np

from ms_mdrp_tp.instance_grubhub import load_grubhub_instance
from ms_mdrp_tp.alns_lex import run_alns_lex, ALNSLexParams
from ms_mdrp_tp.objective_lex import compute_lex_objective


# ── Configuration ────────────────────────────────────────────────────────
GRUBHUB_ROOT = r"C:\Python Workspace\mdrplib\public_instances"

# Instances to run. Each tuple is (label, folder name).
# We pick three different seeds at the o50 size reduction
# (sub-sampled order set) with historical schedule s1, original
# travel speed t100, and original prep times p100.
# Note: Grubhub folder names use order  <seed>o<size>t<travel>s<sched>p<prep>
# (t comes before s, despite the README listing them in s-then-t order).
INSTANCES = [
    ("G1_seed0", "0o50t75s1p100"),
    ("G2_seed1", "1o50t75s1p100"),
    ("G3_seed2", "2o50t75s1p100"),
]

MAX_ORDERS    = 50       # cap so runtime stays reasonable
MAX_COURIERS  = 10
TIER_RATIOS   = (0.10, 0.30, 0.60)   # S2 baseline
ALNS_SEEDS    = [42, 43, 44]
N_ITER        = 500


def run_one(label, folder, alns_seed):
    """Load a Grubhub instance and run ALNS once."""
    full_path = os.path.join(GRUBHUB_ROOT, folder)
    inst = load_grubhub_instance(
        full_path,
        tier_ratios=TIER_RATIOS,
        tier_seed=42,                   # tier assignment seed (same across ALNS seeds)
        max_orders=MAX_ORDERS,
        max_couriers=MAX_COURIERS,
    )
    params = ALNSLexParams(
        seed=alns_seed, n_iter=N_ITER,
        beta=0.5, gamma=0.3, delta=0.1,
        eps_e=0.0, eps_p=0.0,
    )
    t0 = time.time()
    sol, _ = run_alns_lex(inst, params=params)
    elapsed = time.time() - t0
    obj = compute_lex_objective(sol, inst)
    return inst, obj, elapsed


def main():
    print("=" * 70)
    print("  ME10 — Real-Instance Benchmark on Grubhub MDRP Library")
    print("=" * 70)
    print(f"  Tier ratios: {TIER_RATIOS}  (S2 baseline)")
    print(f"  Max orders:  {MAX_ORDERS}")
    print(f"  Max couriers: {MAX_COURIERS}")
    print(f"  ALNS:        {N_ITER} iter × {len(ALNS_SEEDS)} seeds")
    print()

    if not os.path.exists(GRUBHUB_ROOT):
        print(f"ERROR: Grubhub library not found at {GRUBHUB_ROOT}")
        print("Run:  git clone https://github.com/grubhub/mdrplib.git")
        print("      into the C:\\Python Workspace folder.")
        return

    all_results = {}

    for label, folder in INSTANCES:
        print(f"\n=== Instance {label}  ({folder}) ===", flush=True)
        seed_results = []
        for s in ALNS_SEEDS:
            try:
                inst, obj, t = run_one(label, folder, s)
            except FileNotFoundError as e:
                print(f"  seed {s}: SKIPPED — {e}", flush=True)
                continue
            except Exception as e:
                print(f"  seed {s}: ERROR — {type(e).__name__}: {e}",
                      flush=True)
                continue

            seed_results.append((obj, t))
            n_o = len(inst.orders)
            n_k = len(inst.couriers)
            print(f"  seed {s}: |O|={n_o} |K|={n_k}  t={t:6.1f}s  "
                  f"Z1e={obj.z1e:6.2f} Z1p={obj.z1p:6.2f} "
                  f"Z1n={obj.z1n:7.2f} Z2={obj.z2:7.2f}",
                  flush=True)

        if seed_results:
            z1e   = [r[0].z1e for r in seed_results]
            z1p   = [r[0].z1p for r in seed_results]
            z1n   = [r[0].z1n for r in seed_results]
            z2    = [r[0].z2  for r in seed_results]
            times = [r[1] for r in seed_results]
            print(f"  AVG: t={np.mean(times):.1f}±{np.std(times):.1f}s "
                  f"Z1e={np.mean(z1e):.2f}±{np.std(z1e):.2f} "
                  f"Z1p={np.mean(z1p):.2f}±{np.std(z1p):.2f} "
                  f"Z1n={np.mean(z1n):.2f}±{np.std(z1n):.2f} "
                  f"Z2={np.mean(z2):.2f}±{np.std(z2):.2f}")
            all_results[label] = dict(z1e=z1e, z1p=z1p, z1n=z1n,
                                       z2=z2, times=times)

    # ── Final summary table ─────────────────────────────────────────────
    print()
    print("=" * 75)
    print("  TABLE — Grubhub real-instance results (lex-aware ALNS)")
    print("=" * 75)
    print(f"  {'Inst.':<10} {'CPU (s)':>14} {'Z1e':>13} "
          f"{'Z1p':>13} {'Z2':>13}")
    print("  " + "-" * 73)
    for label, _ in INSTANCES:
        if label not in all_results:
            continue
        r = all_results[label]
        cpu_m, cpu_s = np.mean(r["times"]), np.std(r["times"])
        z1e_m, z1e_s = np.mean(r["z1e"]), np.std(r["z1e"])
        z1p_m, z1p_s = np.mean(r["z1p"]), np.std(r["z1p"])
        z2_m,  z2_s  = np.mean(r["z2"]),  np.std(r["z2"])
        print(f"  {label:<10} "
              f"{cpu_m:>7.1f} ± {cpu_s:4.1f}  "
              f"{z1e_m:>5.2f} ± {z1e_s:4.2f}  "
              f"{z1p_m:>5.2f} ± {z1p_s:4.2f}  "
              f"{z2_m:>5.2f} ± {z2_s:4.2f}")


if __name__ == "__main__":
    main()
