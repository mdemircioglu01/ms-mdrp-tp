"""
Test the HYBRID lexicographic MILP on dense instances.

Hybrid means:
  Stage 1: min Z1e                                  (strict)
  Stage 2: min Z1p   s.t. Z1e bound                 (strict)
  Stage 3: min -beta*Z2 + gamma*Z3 + delta*Z1n     (weighted aggregate)

This is far more numerically robust than the 5-stage strict lex.
"""
import sys, time
sys.path.insert(0, '/home/claude/proj_test')

from ms_mdrp_tp.instance import generate_instance, SCENARIOS
from ms_mdrp_tp.milp_lex import solve_hybrid_lex_milp
from ms_mdrp_tp.milp     import build_and_solve_milp
from ms_mdrp_tp.objective_lex import compute_lex_objective


DENSE_CONFIGS = [
    (10, 2, 3, "D1", 180),
    (15, 3, 4, "D2", 300),
    (20, 3, 5, "D3", 600),
    (30, 5, 6, "D4", 900),
]


def main():
    print(f"\n{'='*100}")
    print(f"{'Instance':<10}{'Method':<15}{'Z1e':>8}{'Z1p':>8}"
          f"{'Z2':>10}{'Z3':>10}{'Z1n':>10}{'CPU':>9}")
    print("="*100)

    for n_o, n_k, n_r, label, tl in DENSE_CONFIGS:
        inst = generate_instance(
            n_orders=n_o, n_couriers=n_k, n_restaurants=n_r,
            tier_ratios=SCENARIOS["S2"], seed=42,
        )
        tiers = {"express":0, "premium":0, "normal":0}
        for o in inst.orders:
            tiers[o.tier] += 1
        ratio = n_o / n_k
        print(f"\n--- {label}: {n_o}/{n_k}/{n_r} (ratio {ratio:.1f}:1)  "
              f"E={tiers['express']} P={tiers['premium']} N={tiers['normal']} ---")

        # ── Hybrid Lex MILP ─────────────────────────────────────────────────
        print(f"  Solving Hybrid Lex...", flush=True)
        t0 = time.time()
        sol, info = solve_hybrid_lex_milp(
            inst, eps_e=0.0, eps_p=0.0,
            beta=0.5, gamma=0.3, delta=0.1,
            capacity=3,
            time_limit_per_stage=tl,
            solver_name="GUROBI", verbose=False,
        )
        cpu = time.time() - t0
        if info["lex_obj"] is not None:
            l = info["lex_obj"]
            ss = ",".join(s["status"][:3] for s in info["stages"])
            print(f"  {'Hybrid':<13}[{ss}]  "
                  f"{l.z1e:8.3f}{l.z1p:8.3f}{l.z2:10.3f}"
                  f"{l.z3:10.3f}{l.z1n:10.3f}{cpu:8.1f}s")

            # Also verify physical
            l_phys = compute_lex_objective(sol, inst)
            mismatches = []
            for fld in ("z1e", "z1p", "z2_neg", "z3", "z1n"):
                if abs(getattr(l, fld) - getattr(l_phys, fld)) > 0.01:
                    mismatches.append(fld)
            if mismatches:
                print(f"  ⚠ Mismatches: {mismatches}")
                print(f"  Phys: {l_phys}")
            else:
                print(f"  Physical match: ✓")
        else:
            print(f"  Hybrid FAILED: {info['status']}")

        # ── Weighted-sum MILP (comparison) ─────────────────────────────────
        print(f"  Solving Weighted-sum...", flush=True)
        t0 = time.time()
        sol_w, info_w = build_and_solve_milp(
            inst, alpha=1.0, beta=0.5, gamma=0.3, capacity=3,
            time_limit=tl, solver_name="GUROBI", verbose=False,
        )
        cpu_w = time.time() - t0
        if sol_w is not None:
            lw = compute_lex_objective(sol_w, inst)
            print(f"  {'Weighted':<13}[{info_w['status'][:3]}]      "
                  f"{lw.z1e:8.3f}{lw.z1p:8.3f}{lw.z2:10.3f}"
                  f"{lw.z3:10.3f}{lw.z1n:10.3f}{cpu_w:8.1f}s")
        else:
            print(f"  Weighted FAILED: {info_w['status']}")


if __name__ == "__main__":
    main()
