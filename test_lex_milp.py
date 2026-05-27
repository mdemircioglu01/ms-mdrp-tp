"""
Test the lexicographic MILP on small instances.
Verify that each stage produces a valid lex objective and the recovered
solution matches the computed physical objective.
"""
import sys
sys.path.insert(0, '/home/claude/proj_test')

from ms_mdrp_tp.instance import generate_instance, SCENARIOS
from ms_mdrp_tp.milp_lex import solve_lex_milp
from ms_mdrp_tp.objective_lex import compute_lex_objective, lex_compare

INSTANCES = [
    (4, 2, 2, "T1"),
    (6, 2, 3, "T2"),
    (8, 3, 4, "T3"),
]

EPSILONS = [
    (0.0, 0.0, "ε=0/0 (pure lex)"),
]

for n_o, n_k, n_r, label in INSTANCES:
    inst = generate_instance(n_orders=n_o, n_couriers=n_k, n_restaurants=n_r,
                              tier_ratios=SCENARIOS["S2"], seed=42)

    for eps_e, eps_p, eps_label in EPSILONS:
        print(f"\n=== {label}: {n_o}/{n_k}/{n_r}  |  {eps_label} ===")

        sol, info = solve_lex_milp(
            inst,
            eps_e=eps_e, eps_p=eps_p,
            capacity=3,
            time_limit_per_stage=120,
            solver_name="GUROBI",
            verbose=False,
        )

        print(f"  Overall status: {info['status']}")
        print(f"  Total CPU: {info['total_cpu']:.1f}s")
        print(f"  Stage breakdown:")
        for s in info["stages"]:
            obj_str = f"{s['obj']:.4f}" if s['obj'] is not None else "None"
            print(f"    {s['name']:5s}: {s['status']:10s} obj={obj_str:>10s}  CPU={s['cpu']:.1f}s")

        if sol is not None:
            lex_milp = info["lex_obj"]
            lex_phys = compute_lex_objective(sol, inst)
            print(f"  MILP lex obj: {lex_milp}")
            print(f"  Physical lex: {lex_phys}")
            # Check match component by component
            tol = 0.01
            mismatches = []
            if abs(lex_milp.z1e - lex_phys.z1e) > tol:
                mismatches.append(f"Z1e ({lex_milp.z1e:.3f} vs {lex_phys.z1e:.3f})")
            if abs(lex_milp.z1p - lex_phys.z1p) > tol:
                mismatches.append(f"Z1p ({lex_milp.z1p:.3f} vs {lex_phys.z1p:.3f})")
            if abs(lex_milp.z2_neg - lex_phys.z2_neg) > tol:
                mismatches.append(f"Z2 ({lex_milp.z2:.3f} vs {lex_phys.z2:.3f})")
            if abs(lex_milp.z3 - lex_phys.z3) > tol:
                mismatches.append(f"Z3 ({lex_milp.z3:.3f} vs {lex_phys.z3:.3f})")
            if abs(lex_milp.z1n - lex_phys.z1n) > tol:
                mismatches.append(f"Z1n ({lex_milp.z1n:.3f} vs {lex_phys.z1n:.3f})")
            if not mismatches:
                print(f"  All 5 levels match: ✓")
            else:
                print(f"  Mismatches: {mismatches}")
            print(f"  Routes:")
            for k, stops in sol.routes.items():
                seq = [f"{'P' if s.stop_type=='pickup' else 'D'}{s.order_id}"
                        for s in stops]
                print(f"    Courier {k}: {' -> '.join(seq) if seq else '(empty)'}")
