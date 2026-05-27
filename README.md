# MS-MDRP-TP

**Multi-Stakeholder Meal Delivery Routing Problem with Tiered Priority**

Replication code and computational experiments for the paper:

> Mert Demircioğlu (2026). *Multi-Stakeholder Meal Delivery Routing
> with Tiered Priority: A Hybrid Lexicographic Formulation and
> Lex-Aware ALNS.* Manuscript submitted to [Journal Name].

This repository contains a Python implementation of MS-MDRP-TP, a
dynamic meal delivery routing problem with three customer service
tiers (Express / Premium / Normal). The framework includes:

- A hybrid three-level lexicographic MILP formulation (Gurobi)
- A lex-aware Adaptive Large Neighbourhood Search (ALNS)
  metaheuristic with a level-aware acceptance criterion
- A rolling-horizon policy for online dispatch under Poisson order
  arrivals
- Eight reproducibility scripts that regenerate every table and
  figure in the paper

## Repository Layout

```
.
├── ms_mdrp_tp/                    Core Python package
│   ├── __init__.py
│   ├── instance.py                Synthetic instance generation, SCENARIOS dict
│   ├── solution.py                Solution data structure, arrival-time computation
│   ├── objective.py               Weighted-sum objective
│   ├── objective_lex.py           Hybrid lex objective
│   ├── initial.py                 Greedy initial solution
│   ├── initial_lex.py             Lex-aware initial solution
│   ├── alns.py                    Standard ALNS (weighted-sum)
│   ├── alns_lex.py                Lex-aware ALNS (level-aware acceptance)
│   ├── milp.py                    Weighted-sum MILP (Gurobi)
│   ├── milp_lex.py                3-stage hybrid lex MILP (Gurobi)
│   ├── benchmarks.py              B1 Greedy, B3 Priority-only baselines
│   ├── metrics.py                 Z1e, Z1p, Z1n, Z2, Z3 computations
│   └── operators/
│       ├── destroy.py             D1-D5 destroy operators
│       └── repair.py              R1-R3 repair operators
│
├── run_paper_main_v2.py           Section 5.2 main comparison
├── run_scenario_ablation.py       Section 5.3 (S1/S2/S3 × D1/D2/D3)
├── run_epsilon_ablation.py        Section 5.4 ε tolerance sensitivity
├── run_wilcoxon_hlex_vs_wsum.py   Section 5.5 paired Wilcoxon analysis
├── run_me5.py                     Section 5.6 dynamic stress test (Poisson)
├── run_me7_penalty_sensitivity.py Section 5.1.3 π^h ±50% sensitivity
├── run_me8_large_scale.py         Section 5.7 large-scale scalability
├── smoke_test_optimized.py        Optional verification script
├── test_hybrid_lex.py             Correctness tests
├── test_lex_milp.py               MILP solver tests
└── README.md                      This file
```

## Requirements

- **Python 3.10+** (tested on 3.11, 3.12)
- **Gurobi 11+** with a valid licence (academic WLS licence
  recommended; the package uses `gurobipy`)
- **NumPy**, **SciPy** (for Wilcoxon and statistics)
- **PuLP** (only required if running the alternative CBC backend
  for the MILP — Gurobi is the primary solver)

Install:

```bash
pip install numpy scipy gurobipy pulp
```

For Gurobi licence setup, see <https://www.gurobi.com/academia/academic-program-and-licenses/>.

## Quick Start

```bash
# Clone
git clone https://github.com/[user]/ms-mdrp-tp.git
cd ms-mdrp-tp

# Verify the toolchain (Gurobi + Python + package imports)
python -c "from ms_mdrp_tp.alns_lex import run_alns_lex; print('OK')"
python -c "import gurobipy; m = gurobipy.Model(); print('Gurobi OK')"

# Run the correctness tests
python test_hybrid_lex.py
python test_lex_milp.py

# Reproduce one paper table (smallest, ~5 minutes)
python run_me7_penalty_sensitivity.py
```

## Reproducing Paper Tables

Each `run_*.py` script reproduces a specific table or figure in the
paper. Output goes to the console; redirect to a file with
`> results.txt` for archival.

| Script | Reproduces | Approximate runtime |
|---|---|---|
| `run_paper_main_v2.py` | Tables 6, 7 (main MILP+ALNS comparison) | 2–3 hours |
| `run_scenario_ablation.py` | Tables 8, 9 (S1/S2/S3 scenarios) | 4–6 hours |
| `run_epsilon_ablation.py` | Table 10 (ε tolerance sensitivity) | 1–2 hours |
| `run_wilcoxon_hlex_vs_wsum.py` | Table 11 (20-seed Wilcoxon analysis) | 6–8 hours |
| `run_me5.py` | Table 12 (dynamic stress test, ME5) | 5–7 minutes |
| `run_me7_penalty_sensitivity.py` | Table 5 (π^h ±50% sensitivity) | 5–10 minutes |
| `run_me8_large_scale.py` | Table 13 (large-scale D6–D7) | 7+ hours; D8 onwards is computationally infeasible without further engineering — see Section 5.7 |

The CPU times above are wall-clock on a single core of an Intel
Core i7 with 16 GB RAM. Gurobi MILP times depend strongly on
licence tier and core count.

## Reproducibility Notes

1. **All experiments use a fixed random seed for instance
   generation** (`seed=42` for Wilcoxon, scenario ablation; per-seed
   loops where noted). ALNS outputs are deterministic given a fixed
   seed and a fixed package version.

2. **MILP solutions are not strictly bit-for-bit reproducible**
   across re-runs when Gurobi returns a feasible-but-not-optimal
   solution within the per-stage time budget (Stage 3 of the
   hybrid lex on `D_3`–`D_4`, weighted-sum on `D_3`–`D_4`). See the
   paragraph "A note on MILP solution reproducibility" in Section
   5.2 of the paper for details. The qualitative comparisons we
   draw are robust to this variation.

3. **`smoke_test_optimized.py`** is an optional script that
   re-verifies the ALNS code against a small `D_2` canary case
   and the `D_6`/`D_7` configurations used in `run_me8_large_scale.py`.
   It is useful as a fast sanity check after dependency upgrades.

4. **The synthetic instance generator** (`ms_mdrp_tp/instance.py`)
   uses uniform-random coordinates and tier-balanced sampling. The
   public Grubhub MDRP instance library was not used in this paper;
   that comparison is left to future work.

## Key Implementation Choices

- **Lex-aware acceptance criterion** (in `alns_lex.py`): the
  `lex_accept` function rejects worsenings at Levels 1 and 2
  unconditionally and applies a classical Metropolis test only at
  Level 3.
- **Three-stage MILP** (in `milp_lex.py`): each stage's optimal
  value is fixed as an upper-bound constraint for the next stage.
- **Standard ALNS operator pool**: D1 Random Removal, D2 Worst-Delay
  Removal, D4 Shaw Related Removal, D5 Courier Overload Removal,
  R1 Greedy Insertion, R3 Regret-k Insertion. Tier-aware operators
  D3 and R2 were experimented with but did not improve performance
  in the hybrid lex framework (Section 5.4 of the paper).
- **Rolling-horizon trigger** (in `alns_lex.py`): re-optimisation
  fires when either a new Express order arrives or W minutes have
  elapsed since the last epoch.

## Citation

If you use this code or these results in academic work, please
cite:

```bibtex
@unpublished{[LastName]2026MSMDRPTP,
  author = {[LastName], Mert},
  title  = {Multi-Stakeholder Meal Delivery Routing with Tiered
            Priority: A Hybrid Lexicographic Formulation and
            Lex-Aware ALNS},
  year   = {2026},
  note   = {Manuscript submitted to [Journal Name]},
}
```

## Contact

For questions or bug reports, please open an issue or email
[email address].

## Licence

MIT License. See `LICENSE` file for details.
