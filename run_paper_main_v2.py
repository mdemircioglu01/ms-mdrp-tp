"""
run_paper_main_v2.py
---------------------
Paper's main comparison table: Hybrid Lex vs Weighted-Sum formulation.

For each instance:
  - Hybrid Lex MILP  (Gurobi, 3-stage)
  - Weighted-Sum MILP (Gurobi, single-stage)
  - Hybrid Lex ALNS  (5 seeds, mean ± std)
  - Weighted-Sum ALNS (5 seeds, mean ± std)

For EACH algorithm, report all 5 components separately:
  Z1e, Z1p, Z2, Z3, Z1n
  + L3 (the Stage 3 scalar) as a summary
  + CPU time

Beyond a certain instance size MILP becomes intractable; we report
that fact and proceed with ALNS-only comparisons.

This is the BACKBONE of paper Section 5.
"""
import sys, time, statistics
sys.path.insert(0, '/home/claude/proj_test')

import pandas as pd
from ms_mdrp_tp.instance import generate_instance, SCENARIOS
from ms_mdrp_tp.milp_lex   import solve_hybrid_lex_milp
from ms_mdrp_tp.milp       import build_and_solve_milp
from ms_mdrp_tp.alns_lex   import run_alns_lex, ALNSLexParams
from ms_mdrp_tp.alns       import run_alns, ALNSParams
from ms_mdrp_tp.objective_lex import compute_lex_objective


# ── Instance configurations ─────────────────────────────────────────────────
INSTANCES = [
    # (n_orders, n_couriers, n_restaurants, label, milp_time_limit, run_milp)
    (10, 2, 3, "D1", 180, True),
    (15, 3, 4, "D2", 300, True),
    (20, 3, 5, "D3", 600, True),
    (30, 5, 6, "D4", 600, True),   # MILP likely Failed/Feasible, will be reported
    (50, 8, 8, "D5", 600, False),  # MILP-only too slow → ALNS only
]

# Algorithm parameters
BETA, GAMMA, DELTA = 0.5, 0.3, 0.1
EPS_E, EPS_P       = 0.0, 0.0
N_SEEDS            = 5
N_ITER             = 500


def L3(obj):
    return -BETA * obj.z2 + GAMMA * obj.z3 + DELTA * obj.z1n


def fmt(x, decimals=3):
    """Format a numeric or None nicely."""
    if x is None:
        return "    --"
    return f"{x:>+8.{decimals}f}" if isinstance(x, float) else f"{x:>8}"


def obj_to_row(prefix, status, obj, cpu, std=None):
    """Convert a result into a single dict for tabular output."""
    if obj is None:
        return {
            f"{prefix}_status": status,
            f"{prefix}_Z1e": None,
            f"{prefix}_Z1p": None,
            f"{prefix}_Z2":  None,
            f"{prefix}_Z3":  None,
            f"{prefix}_Z1n": None,
            f"{prefix}_L3":  None,
            f"{prefix}_cpu": round(cpu, 1),
        }
    return {
        f"{prefix}_status": status,
        f"{prefix}_Z1e": round(obj.z1e, 3),
        f"{prefix}_Z1p": round(obj.z1p, 3),
        f"{prefix}_Z2":  round(obj.z2,  3),
        f"{prefix}_Z3":  round(obj.z3,  3),
        f"{prefix}_Z1n": round(obj.z1n, 3),
        f"{prefix}_L3":  round(L3(obj), 3),
        f"{prefix}_cpu": round(cpu, 1),
        f"{prefix}_std": round(std, 3) if std is not None else None,
    }


def alns_lex_run(inst, seed):
    sol, _ = run_alns_lex(
        inst, ALNSLexParams(n_iter=N_ITER, seed=seed,
                              beta=BETA, gamma=GAMMA, delta=DELTA,
                              eps_e=EPS_E, eps_p=EPS_P),
    )
    return compute_lex_objective(sol, inst)


def alns_weighted_run(inst, seed):
    """Run the weighted-sum ALNS with STANDARD operators (D1,D2,D4,D5/R1,R3)."""
    sol, _ = run_alns(
        inst, ALNSParams(n_iter=N_ITER, seed=seed,
                          alpha=1.0, beta=BETA, gamma=GAMMA),
        enabled_destroy=["D1", "D2", "D4", "D5"],
        enabled_repair=["R1", "R3"],
    )
    return compute_lex_objective(sol, inst)


def avg_lex_obj(objs):
    """Compute element-wise mean LexObjective from a list."""
    from ms_mdrp_tp.objective_lex import LexObjective
    n = len(objs)
    return LexObjective(
        z1e    = sum(o.z1e    for o in objs) / n,
        z1p    = sum(o.z1p    for o in objs) / n,
        z2_neg = sum(o.z2_neg for o in objs) / n,
        z3     = sum(o.z3     for o in objs) / n,
        z1n    = sum(o.z1n    for o in objs) / n,
    )


def main():
    rows = []

    for (n_o, n_k, n_r, label, tl, run_milp) in INSTANCES:
        print(f"\n{'='*78}")
        print(f"=== {label}: {n_o} orders / {n_k} couriers / {n_r} restaurants ===")
        print(f"{'='*78}")
        inst = generate_instance(
            n_orders=n_o, n_couriers=n_k, n_restaurants=n_r,
            tier_ratios=SCENARIOS["S2"], seed=42,
        )
        tiers = {"express":0, "premium":0, "normal":0}
        for o in inst.orders:
            tiers[o.tier] += 1
        print(f"  Tiers: E={tiers['express']}, P={tiers['premium']}, N={tiers['normal']}")

        row = {"instance": label, "size": f"{n_o}/{n_k}/{n_r}"}

        # ── 1. Hybrid Lex MILP ───────────────────────────────────────────
        if run_milp:
            print(f"\n  [Hybrid Lex MILP] ...", flush=True)
            t0 = time.time()
            sol_hl, info_hl = solve_hybrid_lex_milp(
                inst, eps_e=EPS_E, eps_p=EPS_P,
                beta=BETA, gamma=GAMMA, delta=DELTA,
                capacity=3, time_limit_per_stage=tl,
                solver_name="GUROBI", verbose=False,
            )
            cpu_hl = time.time() - t0
            if info_hl["lex_obj"] is not None:
                obj_hl = info_hl["lex_obj"]
                print(f"    status={info_hl['status']:10s} "
                      f"Z1e={obj_hl.z1e:.3f} Z1p={obj_hl.z1p:.3f} Z2={obj_hl.z2:.3f} "
                      f"Z3={obj_hl.z3:.3f} Z1n={obj_hl.z1n:.3f} L3={L3(obj_hl):.3f}  "
                      f"cpu={cpu_hl:.1f}s")
                row.update(obj_to_row("HLex_MILP", info_hl["status"], obj_hl, cpu_hl))
            else:
                print(f"    {info_hl['status']}  cpu={cpu_hl:.1f}s")
                row.update(obj_to_row("HLex_MILP", info_hl["status"], None, cpu_hl))
        else:
            print(f"\n  [Hybrid Lex MILP] SKIPPED (instance too large for MILP)")
            row.update(obj_to_row("HLex_MILP", "Skipped", None, 0))

        # ── 2. Weighted-Sum MILP ─────────────────────────────────────────
        if run_milp:
            print(f"  [Weighted-Sum MILP] ...", flush=True)
            t0 = time.time()
            sol_w, info_w = build_and_solve_milp(
                inst, alpha=1.0, beta=BETA, gamma=GAMMA, capacity=3,
                time_limit=tl, solver_name="GUROBI", verbose=False,
            )
            cpu_w = time.time() - t0
            if sol_w is not None:
                obj_w = compute_lex_objective(sol_w, inst)
                print(f"    status={info_w['status']:10s} "
                      f"Z1e={obj_w.z1e:.3f} Z1p={obj_w.z1p:.3f} Z2={obj_w.z2:.3f} "
                      f"Z3={obj_w.z3:.3f} Z1n={obj_w.z1n:.3f} L3={L3(obj_w):.3f}  "
                      f"cpu={cpu_w:.1f}s")
                row.update(obj_to_row("WSum_MILP", info_w["status"], obj_w, cpu_w))
            else:
                print(f"    {info_w['status']}  cpu={cpu_w:.1f}s")
                row.update(obj_to_row("WSum_MILP", info_w["status"], None, cpu_w))
        else:
            print(f"  [Weighted-Sum MILP] SKIPPED")
            row.update(obj_to_row("WSum_MILP", "Skipped", None, 0))

        # ── 3. Hybrid Lex ALNS (5 seeds) ─────────────────────────────────
        print(f"  [Hybrid Lex ALNS]   {N_SEEDS} seeds...", flush=True)
        t0 = time.time()
        hlex_objs, hlex_l3s = [], []
        for s in range(N_SEEDS):
            obj = alns_lex_run(inst, seed=s)
            hlex_objs.append(obj)
            hlex_l3s.append(L3(obj))
        cpu_alns_hlex = (time.time() - t0) / N_SEEDS  # per-seed average
        avg_hlex = avg_lex_obj(hlex_objs)
        std_hlex = statistics.stdev(hlex_l3s) if N_SEEDS > 1 else 0.0
        print(f"    mean: Z1e={avg_hlex.z1e:.3f} Z1p={avg_hlex.z1p:.3f} "
              f"Z2={avg_hlex.z2:.3f} Z3={avg_hlex.z3:.3f} Z1n={avg_hlex.z1n:.3f}")
        print(f"    L3 mean={statistics.mean(hlex_l3s):.3f} ± {std_hlex:.3f}  "
              f"best={min(hlex_l3s):.3f}  cpu={cpu_alns_hlex:.1f}s/seed")
        row.update(obj_to_row("HLex_ALNS", "5-seed mean",
                                avg_hlex, cpu_alns_hlex, std=std_hlex))
        row["HLex_ALNS_L3_best"] = round(min(hlex_l3s), 3)

        # ── 4. Weighted-Sum ALNS (5 seeds) ───────────────────────────────
        print(f"  [Weighted-Sum ALNS] {N_SEEDS} seeds...", flush=True)
        t0 = time.time()
        wsum_objs, wsum_l3s = [], []
        for s in range(N_SEEDS):
            obj = alns_weighted_run(inst, seed=s)
            wsum_objs.append(obj)
            wsum_l3s.append(L3(obj))
        cpu_alns_w = (time.time() - t0) / N_SEEDS
        avg_w = avg_lex_obj(wsum_objs)
        std_w = statistics.stdev(wsum_l3s) if N_SEEDS > 1 else 0.0
        print(f"    mean: Z1e={avg_w.z1e:.3f} Z1p={avg_w.z1p:.3f} "
              f"Z2={avg_w.z2:.3f} Z3={avg_w.z3:.3f} Z1n={avg_w.z1n:.3f}")
        print(f"    L3 mean={statistics.mean(wsum_l3s):.3f} ± {std_w:.3f}  "
              f"best={min(wsum_l3s):.3f}  cpu={cpu_alns_w:.1f}s/seed")
        row.update(obj_to_row("WSum_ALNS", "5-seed mean",
                                avg_w, cpu_alns_w, std=std_w))
        row["WSum_ALNS_L3_best"] = round(min(wsum_l3s), 3)

        rows.append(row)

    # ── Save and summarize ─────────────────────────────────────────────────
    df = pd.DataFrame(rows)
    df.to_csv("paper_main_v2.csv", index=False)

    print(f"\n\n{'='*78}")
    print("SUMMARY — Z1e (Express delay) and L3 comparison")
    print(f"{'='*78}")
    print(f"{'instance':<10}{'size':<10}"
          f"{'HLex MILP Z1e':>15}{'WSum MILP Z1e':>15}"
          f"{'HLex ALNS Z1e':>15}{'WSum ALNS Z1e':>15}")
    for r in rows:
        print(f"{r['instance']:<10}{r['size']:<10}"
              f"{fmt(r.get('HLex_MILP_Z1e')):>15}{fmt(r.get('WSum_MILP_Z1e')):>15}"
              f"{fmt(r.get('HLex_ALNS_Z1e')):>15}{fmt(r.get('WSum_ALNS_Z1e')):>15}")

    print(f"\nFull table saved to paper_main_v2.csv")
    print(f"\nColumns: HLex_MILP_*, WSum_MILP_*, HLex_ALNS_*, WSum_ALNS_*")
    print(f"Components: Z1e, Z1p, Z2, Z3, Z1n, L3, cpu, std (for ALNS)")


if __name__ == "__main__":
    main()
