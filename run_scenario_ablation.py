"""
run_scenario_ablation.py
-------------------------
Tier-mix scenario ablation: S1 (low) / S2 (base) / S3 (high SLA stress).

For each (instance, scenario) pair we run:
  - Hybrid Lex MILP
  - Weighted-Sum MILP
  - Hybrid Lex ALNS (5 seeds)
  - Weighted-Sum ALNS (5 seeds)

Goal: show that the hybrid lex formulation's advantage is most pronounced
under HIGH SLA stress (S3), where more Express/Premium orders are present
and the weighted-sum is forced to trade tier violations against profit.

Output: a long-format table with rows = (instance, scenario, algorithm)
         and columns = Z1e, Z1p, Z2, Z3, Z1n, L3, cpu
"""
import sys, time, statistics
sys.path.insert(0, '/home/claude/proj_test')

import pandas as pd
from ms_mdrp_tp.instance     import generate_instance, SCENARIOS
from ms_mdrp_tp.milp_lex     import solve_hybrid_lex_milp
from ms_mdrp_tp.milp         import build_and_solve_milp
from ms_mdrp_tp.alns_lex     import run_alns_lex, ALNSLexParams
from ms_mdrp_tp.alns         import run_alns, ALNSParams
from ms_mdrp_tp.objective_lex import compute_lex_objective


# ── Instance configurations ─────────────────────────────────────────────────
INSTANCES = [
    # (n_orders, n_couriers, n_restaurants, label, milp_time_limit)
    (10, 2, 3, "D1", 180),
    (15, 3, 4, "D2", 300),
    (20, 3, 5, "D3", 600),
]

SCENARIO_LABELS = ["S1", "S2", "S3"]

BETA, GAMMA, DELTA = 0.5, 0.3, 0.1
EPS_E, EPS_P       = 0.0, 0.0
N_SEEDS            = 5
N_ITER             = 500


def L3(obj):
    return -BETA * obj.z2 + GAMMA * obj.z3 + DELTA * obj.z1n


def avg_lex_obj(objs):
    from ms_mdrp_tp.objective_lex import LexObjective
    n = len(objs)
    return LexObjective(
        z1e    = sum(o.z1e    for o in objs) / n,
        z1p    = sum(o.z1p    for o in objs) / n,
        z2_neg = sum(o.z2_neg for o in objs) / n,
        z3     = sum(o.z3     for o in objs) / n,
        z1n    = sum(o.z1n    for o in objs) / n,
    )


def append_row(rows, instance, scenario, algorithm, status,
                  obj, cpu, std=None, l3_best=None):
    rows.append({
        "instance":  instance,
        "scenario":  scenario,
        "algorithm": algorithm,
        "status":    status,
        "Z1e":       round(obj.z1e, 3)        if obj else None,
        "Z1p":       round(obj.z1p, 3)        if obj else None,
        "Z2":        round(obj.z2,  3)        if obj else None,
        "Z3":        round(obj.z3,  3)        if obj else None,
        "Z1n":       round(obj.z1n, 3)        if obj else None,
        "L3":        round(L3(obj), 3)        if obj else None,
        "L3_std":    round(std, 3)            if std is not None else None,
        "L3_best":   round(l3_best, 3)        if l3_best is not None else None,
        "cpu":       round(cpu, 1),
    })


def main():
    rows = []

    for (n_o, n_k, n_r, lab, tl) in INSTANCES:
        for scen in SCENARIO_LABELS:
            print(f"\n{'='*78}")
            print(f"=== {lab} ({n_o}/{n_k}/{n_r}) × {scen} ({SCENARIOS[scen]}) ===")
            print(f"{'='*78}")
            inst = generate_instance(
                n_orders=n_o, n_couriers=n_k, n_restaurants=n_r,
                tier_ratios=SCENARIOS[scen], seed=42,
            )
            tiers = {"express":0, "premium":0, "normal":0}
            for o in inst.orders: tiers[o.tier] += 1
            print(f"  Tiers: E={tiers['express']}, P={tiers['premium']}, N={tiers['normal']}")

            # ── Hybrid Lex MILP ────────────────────────────────────────────
            print(f"  [HLex MILP] ...", flush=True)
            t0 = time.time()
            sol, info = solve_hybrid_lex_milp(
                inst, eps_e=EPS_E, eps_p=EPS_P,
                beta=BETA, gamma=GAMMA, delta=DELTA,
                capacity=3, time_limit_per_stage=tl,
                solver_name="GUROBI", verbose=False,
            )
            cpu = time.time() - t0
            if info["lex_obj"] is not None:
                obj = info["lex_obj"]
                print(f"    {info['status']:10s} Z1e={obj.z1e:.3f} Z1p={obj.z1p:.3f} "
                      f"Z2={obj.z2:.3f} Z3={obj.z3:.3f} Z1n={obj.z1n:.3f} L3={L3(obj):.3f}  "
                      f"cpu={cpu:.1f}s")
                append_row(rows, lab, scen, "HLex_MILP", info["status"], obj, cpu)
            else:
                print(f"    FAILED ({info['status']})  cpu={cpu:.1f}s")
                append_row(rows, lab, scen, "HLex_MILP", info["status"], None, cpu)

            # ── Weighted-Sum MILP ──────────────────────────────────────────
            print(f"  [WSum MILP] ...", flush=True)
            t0 = time.time()
            sol_w, info_w = build_and_solve_milp(
                inst, alpha=1.0, beta=BETA, gamma=GAMMA, capacity=3,
                time_limit=tl, solver_name="GUROBI", verbose=False,
            )
            cpu = time.time() - t0
            if sol_w is not None:
                obj = compute_lex_objective(sol_w, inst)
                print(f"    {info_w['status']:10s} Z1e={obj.z1e:.3f} Z1p={obj.z1p:.3f} "
                      f"Z2={obj.z2:.3f} Z3={obj.z3:.3f} Z1n={obj.z1n:.3f} L3={L3(obj):.3f}  "
                      f"cpu={cpu:.1f}s")
                append_row(rows, lab, scen, "WSum_MILP", info_w["status"], obj, cpu)
            else:
                print(f"    FAILED ({info_w['status']})  cpu={cpu:.1f}s")
                append_row(rows, lab, scen, "WSum_MILP", info_w["status"], None, cpu)

            # ── Hybrid Lex ALNS ────────────────────────────────────────────
            print(f"  [HLex ALNS] {N_SEEDS} seeds...", flush=True)
            t0 = time.time()
            objs, l3s = [], []
            for s in range(N_SEEDS):
                sol_l, _ = run_alns_lex(
                    inst, ALNSLexParams(n_iter=N_ITER, seed=s,
                                          beta=BETA, gamma=GAMMA, delta=DELTA,
                                          eps_e=EPS_E, eps_p=EPS_P),
                )
                o = compute_lex_objective(sol_l, inst)
                objs.append(o); l3s.append(L3(o))
            cpu = (time.time() - t0) / N_SEEDS
            avg = avg_lex_obj(objs)
            std = statistics.stdev(l3s) if N_SEEDS > 1 else 0.0
            print(f"    mean: Z1e={avg.z1e:.3f} Z1p={avg.z1p:.3f} Z2={avg.z2:.3f} "
                  f"Z3={avg.z3:.3f} Z1n={avg.z1n:.3f}  L3={statistics.mean(l3s):.3f}±{std:.3f}  "
                  f"best={min(l3s):.3f}  cpu={cpu:.1f}s/seed")
            append_row(rows, lab, scen, "HLex_ALNS", "5-seed mean",
                          avg, cpu, std=std, l3_best=min(l3s))

            # ── Weighted-Sum ALNS ─────────────────────────────────────────
            print(f"  [WSum ALNS] {N_SEEDS} seeds...", flush=True)
            t0 = time.time()
            objs, l3s = [], []
            for s in range(N_SEEDS):
                sol_w2, _ = run_alns(
                    inst, ALNSParams(n_iter=N_ITER, seed=s,
                                       alpha=1.0, beta=BETA, gamma=GAMMA),
                    enabled_destroy=["D1","D2","D4","D5"],
                    enabled_repair=["R1","R3"],
                )
                o = compute_lex_objective(sol_w2, inst)
                objs.append(o); l3s.append(L3(o))
            cpu = (time.time() - t0) / N_SEEDS
            avg = avg_lex_obj(objs)
            std = statistics.stdev(l3s) if N_SEEDS > 1 else 0.0
            print(f"    mean: Z1e={avg.z1e:.3f} Z1p={avg.z1p:.3f} Z2={avg.z2:.3f} "
                  f"Z3={avg.z3:.3f} Z1n={avg.z1n:.3f}  L3={statistics.mean(l3s):.3f}±{std:.3f}  "
                  f"best={min(l3s):.3f}  cpu={cpu:.1f}s/seed")
            append_row(rows, lab, scen, "WSum_ALNS", "5-seed mean",
                          avg, cpu, std=std, l3_best=min(l3s))

            # Save incrementally (in case of interruption)
            pd.DataFrame(rows).to_csv("scenario_ablation.csv", index=False)

    # ── Summary table ────────────────────────────────────────────────────
    df = pd.DataFrame(rows)
    print(f"\n\n{'='*78}")
    print("SUMMARY — Z1e (Express delay) by instance × scenario × algorithm")
    print(f"{'='*78}")
    pvt = df.pivot_table(index=["instance","scenario"], columns="algorithm",
                            values="Z1e", aggfunc="first")
    print(pvt.to_string())

    print(f"\n{'='*78}")
    print("SUMMARY — L3 by instance × scenario × algorithm")
    print(f"{'='*78}")
    pvt2 = df.pivot_table(index=["instance","scenario"], columns="algorithm",
                            values="L3", aggfunc="first")
    print(pvt2.to_string())

    print(f"\nFull data saved to scenario_ablation.csv")


if __name__ == "__main__":
    main()
