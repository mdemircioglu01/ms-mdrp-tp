# MS-MDRP-TP

**Multi-Stakeholder Meal Delivery Routing Problem with Tiered Priority**

Replication code for the paper:

> Demircioğlu, M. (2026). Multi-Stakeholder Meal Delivery Routing with Tiered
> Priority: A Hybrid Lexicographic Formulation and Lex-Aware ALNS.

A dynamic vehicle routing problem in which orders arrive stochastically and are
dispatched through a rolling-horizon policy to a fleet of couriers under tiered
service-level agreements (Express, Premium, Normal), with strict
non-substitutable delay obligations between tiers.

This repository contains the Python implementation of:

- A hybrid three-level lexicographic MILP formulation (`milp_lex.py`)
- A classical ε-constraint MILP baseline (`milp_epsilon.py`)
- A lex-aware Adaptive Large Neighbourhood Search metaheuristic (`alns_lex.py`)
- A loader for the public Grubhub MDRP library (`instance_grubhub.py`)
- Reproducibility scripts for every paper table


## Requirements

- Python 3.9+
- `numpy`, `scipy`, `pandas`
- `pulp` (MILP modelling)
- **Gurobi 11+** with a valid licence (academic licences work)
  — used for all MILP experiments (sections 5.2, 5.4, 5.5)
- Optional: `matplotlib` for figure regeneration

Install:

```
pip install numpy scipy pandas pulp matplotlib
```

Gurobi must be installed and licensed separately; see https://www.gurobi.com.


## Repository Layout

```
ms_mdrp_tp/                       core package
├── instance.py                   synthetic instance generator + S1/S2/S3 scenarios
├── instance_grubhub.py           loader for the public Grubhub MDRP library
├── solution.py                   solution data structure
├── objective.py                  weighted-sum objective
├── objective_lex.py              hybrid lex objective (LexObjective, level-aware compare)
├── initial.py                    greedy initial construction
├── initial_lex.py                tier-aware greedy construction
├── alns.py                       standard ALNS (weighted-sum baseline)
├── alns_lex.py                   lex-aware ALNS (level-aware acceptance)
├── milp.py                       weighted-sum MILP
├── milp_lex.py                   hybrid lex 3-stage MILP
├── milp_epsilon.py               ε-constraint MILP baseline (Section 5.5)
├── benchmarks.py                 B1 greedy / B3 priority-only baselines
├── metrics.py                    Z1e, Z1p, Z1n, Z2, Z3, L3 computations
└── operators/
    ├── destroy.py                destroy operators (see mapping below)
    ├── repair.py                 repair operators (weighted-sum baseline)
    └── repair_lex.py             lex-aware repair operators

NOTE — operator identifiers: the code labels differ from the paper.
Code D1, D2, D4, D5 / R1, R3 = paper D1 (random), D2 (worst-delay),
D3 (Shaw/related), D4 (courier-overload) / R1 (greedy), R2 (regret-k).
Code D3 and code R2 are experimental slack-aware operators, disabled
by default and unused in all paper experiments.

Reproducibility scripts (top-level):
run_paper_main_v2.py              Table 6  — main HLex vs WSum comparison
run_scenario_ablation.py          Tables 8, 9 — S1/S2/S3 sensitivity
run_epsilon_ablation.py           Table 10 — ε tolerance sensitivity
run_wilcoxon_hlex_vs_wsum.py      Table 12 — Wilcoxon paired analysis
run_me5.py                        Table 13 — dynamic stress test
run_me7_penalty_sensitivity.py    Table 5 — penalty-weight sensitivity
run_me8_large_scale.py            Table 14 — D6–D7 large-scale scalability
run_me9_epsilon_benchmark.py      Table 11 — ε-constraint Pareto frontier
run_me10_grubhub_benchmark.py     Table 15 — real-instance validation on Grubhub
test_hybrid_lex.py                correctness test for hybrid lex MILP
test_lex_milp.py                  MILP solver smoke test
diagnose_grubhub.py               diagnostic for Grubhub instance folders
```


## Quick Start

```python
from ms_mdrp_tp.instance import generate_instance, SCENARIOS
from ms_mdrp_tp.alns_lex import run_alns_lex, ALNSLexParams
from ms_mdrp_tp.objective_lex import compute_lex_objective

# Generate a synthetic instance
inst = generate_instance(
    n_orders=20, n_couriers=3, n_restaurants=5,
    tier_ratios=SCENARIOS["S2"], seed=42,
)

# Run the lex-aware ALNS
params = ALNSLexParams(
    seed=42, n_iter=500,
    beta=0.5, gamma=0.3, delta=0.1,
    eps_e=0.0, eps_p=0.0,
)
sol, _ = run_alns_lex(inst, params=params)
obj = compute_lex_objective(sol, inst)
print(f"Z1e={obj.z1e:.3f}  Z1p={obj.z1p:.3f}  L3={obj.l3:.3f}")
```


## Reproducing the Paper Tables

Each script regenerates the data for one or more tables. Total runtime is
roughly **8-12 hours** on a single core; some scripts can be parallelised
by hand (different seeds, different scenarios).

| Script | Reproduces | Approx. runtime |
|---|---|---|
| `run_paper_main_v2.py` | Table 6 (main comparison) | ~1 h |
| `run_scenario_ablation.py` | Tables 8, 9 | ~1.5 h |
| `run_epsilon_ablation.py` | Table 10 | ~30 min |
| `run_wilcoxon_hlex_vs_wsum.py` | Table 12 | ~2 h |
| `run_me5.py` | Table 13 (dynamic) | ~30 min |
| `run_me7_penalty_sensitivity.py` | Table 5 | ~20 min |
| `run_me8_large_scale.py` | Table 14 | ~2-3 h |
| `run_me9_epsilon_benchmark.py` | Table 11 (ε-constraint) | ~30-60 min |
| `run_me10_grubhub_benchmark.py` | Table 15 (Grubhub) | ~30-60 min |

Each script writes its raw output to stdout; pipe it to a file
(`> me9_results.txt 2>&1`) for archival.


## Using the Grubhub Real-Instance Loader

To run `run_me10_grubhub_benchmark.py` you first need a local clone of the
Grubhub MDRP library:

```
cd ..
git clone https://github.com/grubhub/mdrplib.git
```

The loader (`ms_mdrp_tp/instance_grubhub.py`) reads the four columnar text
files of each Grubhub instance (`instance_parameters.txt`, `restaurants.txt`,
`orders.txt`, `couriers.txt`) and converts them into the `Instance` object
used by the rest of the package. The Grubhub library does not carry tier
information; the loader overlays a synthetic tier mix with a fixed seed, as
discussed in Section 5.9 of the paper.

To inspect a Grubhub folder before loading:

```
python diagnose_grubhub.py
```


## ε-Constraint Baseline

The classical ε-constraint MILP (`milp_epsilon.py`) treats the tier delays as
constraints and minimises the Level-3 operational scalar:

```
min   L3  =  -beta*Z2 + gamma*Z3 + delta*Z1n
s.t.  Z1e <= eps_e
      Z1p <= eps_p
      (all C1-C12 structural constraints)
```

The hybrid lex solution is the special case `eps_e = eps_p = 0`. Sweeping
`(eps_e, eps_p)` traces the Pareto frontier; see `run_me9_epsilon_benchmark.py`.


## Licence

MIT License.


## Citation

```
@article{Demircioglu2026MSMDRPTP,
  title   = {Multi-Stakeholder Meal Delivery Routing with Tiered Priority:
             A Hybrid Lexicographic Formulation and Lex-Aware ALNS},
  author  = {Demircio\u{g}lu, Mert},
  journal = {(under review)},
  year    = {2026},
}
```


## Contact

Mert Demircioğlu — `mertdemircioglu0@gmail.com` (placeholder; update with your actual contact)
