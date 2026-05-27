"""
run_wilcoxon_hlex_vs_wsum.py
-----------------------------
20-seed Wilcoxon signed-rank test: Hybrid Lex ALNS vs Weighted-Sum ALNS.

For each instance and each of 20 seeds, run BOTH algorithms (same seed)
and collect the resulting Z1e, Z1p, Z2, Z3, Z1n, L3 values. Then apply
Wilcoxon test on each metric.

This is the statistical backbone of paper Section 5.5.

Key questions:
  - Is HLex significantly better than WSum on Z1e (Express delay)?
  - Is WSum significantly better than HLex on Z2 (profit)?
  - How do they compare on Z3 (balance) and Z1n (Normal delay)?
  - What's the overall L3 picture?

Effect sizes (Cohen's d) are reported alongside p-values.
"""
import sys, time, statistics
sys.path.insert(0, '/home/claude/proj_test')

import pandas as pd
from scipy import stats
from ms_mdrp_tp.instance     import generate_instance, SCENARIOS
from ms_mdrp_tp.alns_lex     import run_alns_lex, ALNSLexParams
from ms_mdrp_tp.alns         import run_alns, ALNSParams
from ms_mdrp_tp.objective_lex import compute_lex_objective


INSTANCES = [
    (10, 2, 3, "D1"),
    (15, 3, 4, "D2"),
    (20, 3, 5, "D3"),
    (30, 5, 6, "D4"),
]

N_SEEDS = 20
N_ITER  = 500

BETA, GAMMA, DELTA = 0.5, 0.3, 0.1
EPS_E, EPS_P       = 0.0, 0.0


def L3(obj):
    return -BETA * obj.z2 + GAMMA * obj.z3 + DELTA * obj.z1n


def run_hlex(inst, seed):
    sol, _ = run_alns_lex(
        inst, ALNSLexParams(n_iter=N_ITER, seed=seed,
                              beta=BETA, gamma=GAMMA, delta=DELTA,
                              eps_e=EPS_E, eps_p=EPS_P),
    )
    return compute_lex_objective(sol, inst)


def run_wsum(inst, seed):
    sol, _ = run_alns(
        inst, ALNSParams(n_iter=N_ITER, seed=seed,
                          alpha=1.0, beta=BETA, gamma=GAMMA),
        enabled_destroy=["D1","D2","D4","D5"],
        enabled_repair=["R1","R3"],
    )
    return compute_lex_objective(sol, inst)


def cohens_d_paired(diffs):
    if len(diffs) < 2:
        return float("nan")
    m = statistics.mean(diffs)
    sd = statistics.stdev(diffs)
    if sd < 1e-12:
        return float("inf") if abs(m) > 0 else 0.0
    return m / sd


def wilcoxon_safe(a, b):
    diffs = [x - y for x, y in zip(a, b)]
    nonzero = [d for d in diffs if abs(d) > 1e-9]
    if len(nonzero) < 3:
        return None, None
    try:
        w, p = stats.wilcoxon(a, b, alternative="two-sided",
                                 zero_method="wilcox")
        return w, p
    except ValueError:
        return None, None


def sig_marker(p):
    if p is None: return "  "
    if p < 0.001: return "***"
    if p < 0.01:  return "** "
    if p < 0.05:  return "*  "
    return "n.s"


def main():
    rows = []

    for (n_o, n_k, n_r, label) in INSTANCES:
        print(f"\n{'='*78}")
        print(f"=== {label}: {n_o}/{n_k}/{n_r}  ({N_SEEDS} seeds × 2 algos × {N_ITER} iter) ===")
        print(f"{'='*78}")
        inst = generate_instance(
            n_orders=n_o, n_couriers=n_k, n_restaurants=n_r,
            tier_ratios=SCENARIOS["S2"], seed=42,
        )

        hlex_data = {"Z1e":[], "Z1p":[], "Z2":[], "Z3":[], "Z1n":[], "L3":[]}
        wsum_data = {"Z1e":[], "Z1p":[], "Z2":[], "Z3":[], "Z1n":[], "L3":[]}

        t0 = time.time()
        for s in range(N_SEEDS):
            ho = run_hlex(inst, s)
            wo = run_wsum(inst, s)
            for key, attr in [("Z1e","z1e"),("Z1p","z1p"),("Z2","z2"),
                                ("Z3","z3"),("Z1n","z1n")]:
                hlex_data[key].append(getattr(ho, attr))
                wsum_data[key].append(getattr(wo, attr))
            hlex_data["L3"].append(L3(ho))
            wsum_data["L3"].append(L3(wo))
            if (s+1) % 5 == 0:
                elapsed = time.time() - t0
                print(f"  seed {s+1}/{N_SEEDS} done. Elapsed: {elapsed:.0f}s", flush=True)

        # Per-metric statistical analysis
        print(f"\n  {'Metric':<6} {'HLex (mu+-sd)':<22} {'WSum (mu+-sd)':<22} "
              f"{'D(H-W)':<10} {'p':<8} {'d':<7} {'sig'}")
        print(f"  {'-'*82}")

        for metric in ["Z1e", "Z1p", "Z2", "Z3", "Z1n", "L3"]:
            h_vals = hlex_data[metric]
            w_vals = wsum_data[metric]
            h_m, h_s = statistics.mean(h_vals), statistics.stdev(h_vals)
            w_m, w_s = statistics.mean(w_vals), statistics.stdev(w_vals)
            diffs = [h - w for h, w in zip(h_vals, w_vals)]
            d_m = statistics.mean(diffs)
            _, p = wilcoxon_safe(h_vals, w_vals)
            d_eff = cohens_d_paired(diffs)
            sig = sig_marker(p)
            p_str = f"{p:.4f}" if p is not None else "  n/a "
            print(f"  {metric:<6} {h_m:>9.3f}+-{h_s:>6.3f}   {w_m:>9.3f}+-{w_s:>6.3f}   "
                  f"{d_m:+7.3f}   {p_str}  {d_eff:+5.2f}   {sig}")

            rows.append({
                "instance":  label,
                "size":      f"{n_o}/{n_k}/{n_r}",
                "metric":    metric,
                "HLex_mean": round(h_m, 3),
                "HLex_std":  round(h_s, 3),
                "WSum_mean": round(w_m, 3),
                "WSum_std":  round(w_s, 3),
                "diff_HW":   round(d_m, 3),
                "p_value":   round(p, 4) if p is not None else None,
                "cohens_d":  round(d_eff, 3),
                "sig":       sig.strip(),
            })

        # Interpretive summary
        print(f"\n  Interpretation:")
        h_z1e_m = statistics.mean(hlex_data["Z1e"])
        w_z1e_m = statistics.mean(wsum_data["Z1e"])
        if abs(h_z1e_m - w_z1e_m) < 0.01:
            print(f"    Z1e: Both formulations achieve same Express protection")
        elif h_z1e_m < w_z1e_m:
            print(f"    Z1e: HLex protects Express better ({h_z1e_m:.3f} vs {w_z1e_m:.3f})")
        else:
            print(f"    Z1e: WSum protects Express better ({w_z1e_m:.3f} vs {h_z1e_m:.3f})")
        h_z2_m = statistics.mean(hlex_data["Z2"])
        w_z2_m = statistics.mean(wsum_data["Z2"])
        if w_z2_m > h_z2_m + 0.5:
            print(f"    Z2:  WSum gives higher profit ({w_z2_m:.3f} vs {h_z2_m:.3f})")
        elif h_z2_m > w_z2_m + 0.5:
            print(f"    Z2:  HLex gives higher profit ({h_z2_m:.3f} vs {w_z2_m:.3f})")
        else:
            print(f"    Z2:  Profit comparable ({h_z2_m:.3f} vs {w_z2_m:.3f})")

        pd.DataFrame(rows).to_csv("wilcoxon_hlex_vs_wsum.csv", index=False)

    df = pd.DataFrame(rows)
    print(f"\n\n{'='*78}")
    print("SIGNIFICANT DIFFERENCES (p < 0.05)")
    print(f"{'='*78}")
    sig_df = df[df["p_value"].notna() & (df["p_value"] < 0.05)]
    if len(sig_df) > 0:
        print(sig_df[["instance","metric","HLex_mean","WSum_mean","diff_HW",
                        "p_value","sig"]].to_string(index=False))
    else:
        print("  No significant differences found at p < 0.05")

    print(f"\nFull table saved to wilcoxon_hlex_vs_wsum.csv")


if __name__ == "__main__":
    main()
