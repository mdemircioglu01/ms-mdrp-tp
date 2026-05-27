"""
Epsilon (tolerance) ablation for the hybrid lexicographic formulation.

For each instance and each (eps_e, eps_p) pair, solve the hybrid lex MILP
and observe the trade-off:
  - Strict ε=0:  Z1e and Z1p locked to minimum possible
  - Larger ε:    Z1e and Z1p allowed to grow up to ε; gain freedom for
                  better profit / balance / Normal-delay

Expected pattern:
  - Z1e and Z1p stay 0 in instances where SLA is comfortable (ε irrelevant)
  - In tight instances (D2, D3): Z1e and Z1p may rise with ε,
    Z2 improves (less negative), Z3 and Z1n drop
"""
import sys, time
sys.path.insert(0, '/home/claude/proj_test')

import pandas as pd
from ms_mdrp_tp.instance import generate_instance, SCENARIOS
from ms_mdrp_tp.milp_lex import solve_hybrid_lex_milp


# Use D2 (where Z1e=0.145 was non-zero — sensitive instance)
# and D3 (boundary), plus D1 as baseline.
INSTANCES = [
    (10, 2, 3, "D1", 180),
    (15, 3, 4, "D2", 300),
    (20, 3, 5, "D3", 600),
]

# Tolerance values in MINUTES. Express deadline=30 min, so:
# eps=0.5 is 1.7% relaxation, eps=2 is 6.7%, eps=5 is 16.7%.
EPS_VALUES = [
    (0.0, 0.0,  "strict (ε=0)"),
    (0.5, 0.5,  "ε=0.5 min"),
    (1.0, 1.0,  "ε=1 min"),
    (2.0, 2.0,  "ε=2 min"),
    (5.0, 5.0,  "ε=5 min"),
]

BETA, GAMMA, DELTA = 0.5, 0.3, 0.1


def main():
    rows = []
    for (n_o, n_k, n_r, label, tl) in INSTANCES:
        print(f"\n{'='*80}")
        print(f"=== {label}: {n_o} orders / {n_k} couriers ===")
        print(f"{'='*80}")

        inst = generate_instance(
            n_orders=n_o, n_couriers=n_k, n_restaurants=n_r,
            tier_ratios=SCENARIOS["S2"], seed=42,
        )

        print(f"{'eps':<18} {'status':<10} {'Z1e':>7} {'Z1p':>7} "
              f"{'Z2':>9} {'Z3':>9} {'Z1n':>9} {'L3':>9} {'CPU':>7}")
        print("-"*80)

        for eps_e, eps_p, lbl in EPS_VALUES:
            t0 = time.time()
            sol, info = solve_hybrid_lex_milp(
                inst, eps_e=eps_e, eps_p=eps_p,
                beta=BETA, gamma=GAMMA, delta=DELTA,
                capacity=3, time_limit_per_stage=tl,
                solver_name="GUROBI", verbose=False,
            )
            cpu = time.time() - t0

            if info["lex_obj"] is not None:
                l = info["lex_obj"]
                l3 = -BETA * l.z2 + GAMMA * l.z3 + DELTA * l.z1n
                print(f"{lbl:<18} {info['status']:<10} {l.z1e:7.3f} {l.z1p:7.3f} "
                      f"{l.z2:9.3f} {l.z3:9.3f} {l.z1n:9.3f} {l3:9.3f} {cpu:6.1f}s")
                rows.append({
                    "instance": label, "size": f"{n_o}/{n_k}/{n_r}",
                    "eps_e": eps_e, "eps_p": eps_p,
                    "status": info["status"],
                    "Z1e": round(l.z1e, 3), "Z1p": round(l.z1p, 3),
                    "Z2":  round(l.z2,  3), "Z3":  round(l.z3,  3),
                    "Z1n": round(l.z1n, 3),
                    "L3":  round(l3, 3),
                    "cpu": round(cpu, 1),
                })
            else:
                print(f"{lbl:<18} FAILED")

    print(f"\n{'='*80}")
    print("FINAL TABLE — Epsilon Tolerance Trade-off")
    print(f"{'='*80}")
    df = pd.DataFrame(rows)
    print(df.to_string(index=False))
    df.to_csv("epsilon_ablation.csv", index=False)
    print(f"\nSaved to epsilon_ablation.csv")


if __name__ == "__main__":
    main()
