"""
ms_mdrp_tp/alns.py
-------------------
Main ALNS algorithm for MS-MDRP-TP.

Implements:
  - Roulette-wheel operator selection
  - Adaptive weight update (segment-end)
  - Simulated-annealing acceptance criterion
  - Score table:  sigma1=9, sigma2=5, sigma3=2, sigma4=0
"""

from __future__ import annotations
import math
import random
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

from .instance import Instance
from .solution import Solution
from .objective import compute_objective
from .initial import priority_greedy_init
from .operators.destroy import DESTROY_OPERATORS
from .operators.repair  import REPAIR_OPERATORS


# ── Parameters ────────────────────────────────────────────────────────────────

@dataclass
class ALNSParams:
    n_iter:         int   = 1000
    q_min:          int   = 3
    q_max:          int   = 12
    lam:            float = 0.85       # D3 risk threshold
    eta:            float = 0.20       # adaptive weight reaction factor
    segment_size:   int   = 100        # iterations per weight-update segment
    cooling:        float = 0.995      # SA cooling rate per iteration
    initial_T_pct:  float = 0.05       # T0 set so 50%-acceptance of a 5% worse
    sigma:          Tuple[int, int, int, int] = (9, 5, 2, 0)
    alpha:          float = 1.0        # Z1 weight
    beta:           float = 0.5        # Z2 weight
    gamma:          float = 0.3        # Z3 weight
    penalty_phi:    float = 1e6
    seed:           int   = 42
    verbose:        bool  = False


# ── Stats tracking ────────────────────────────────────────────────────────────

@dataclass
class OperatorStats:
    weight: float = 1.0
    score:  float = 0.0
    used:   int   = 0


@dataclass
class ALNSHistory:
    best_obj:    List[float] = field(default_factory=list)
    current_obj: List[float] = field(default_factory=list)
    temperature: List[float] = field(default_factory=list)
    destroy_used: List[str]  = field(default_factory=list)
    repair_used:  List[str]  = field(default_factory=list)


# ── Roulette wheel ────────────────────────────────────────────────────────────

def _roulette(stats: Dict[str, OperatorStats], rng: random.Random) -> str:
    total = sum(s.weight for s in stats.values())
    r = rng.uniform(0, total)
    cum = 0.0
    for name, st in stats.items():
        cum += st.weight
        if r <= cum:
            return name
    return list(stats.keys())[-1]


# ── Main ALNS ─────────────────────────────────────────────────────────────────

def run_alns(
    inst: Instance,
    params: ALNSParams = ALNSParams(),
    initial_solution: Optional[Solution] = None,
    enabled_destroy: Optional[List[str]] = None,
    enabled_repair:  Optional[List[str]] = None,
) -> Tuple[Solution, ALNSHistory]:
    """
    Run the ALNS algorithm and return (best_solution, history).

    Parameters
    ----------
    enabled_destroy / enabled_repair :
        If specified, only these operators participate. Used for the
        ablation study (B2 = Standard ALNS disables D3 and R2).
    """
    rng = random.Random(params.seed)

    # ── initial solution ──────────────────────────────────────────────────────
    if initial_solution is None:
        s = priority_greedy_init(
            inst, rng=rng,
            alpha=params.alpha, beta=params.beta, gamma=params.gamma,
            penalty_phi=params.penalty_phi,
        )
    else:
        s = initial_solution.copy()

    z_curr, _, _, _ = compute_objective(s, inst,
                                        params.alpha, params.beta, params.gamma)
    s_best = s.copy()
    z_best = z_curr

    # ── operator pools ────────────────────────────────────────────────────────
    d_names = list(enabled_destroy) if enabled_destroy else list(DESTROY_OPERATORS.keys())
    r_names = list(enabled_repair)  if enabled_repair  else list(REPAIR_OPERATORS.keys())

    destroy_stats = {n: OperatorStats() for n in d_names}
    repair_stats  = {n: OperatorStats() for n in r_names}

    # ── SA initial temperature ────────────────────────────────────────────────
    # T0 such that a 5% worse solution is accepted with probability 50%
    delta0 = abs(z_curr) * params.initial_T_pct + 1.0
    T = -delta0 / math.log(0.5)

    sigma1, sigma2, sigma3, sigma4 = params.sigma
    history = ALNSHistory()

    # ── main loop ────────────────────────────────────────────────────────────
    for it in range(1, params.n_iter + 1):

        d_name = _roulette(destroy_stats, rng)
        r_name = _roulette(repair_stats,  rng)
        q = rng.randint(params.q_min, params.q_max)

        s_candidate = s.copy()

        # destroy
        d_op = DESTROY_OPERATORS[d_name]
        if d_name == "D3":
            removed = d_op(s_candidate, inst, q, rng, lam=params.lam)
        else:
            removed = d_op(s_candidate, inst, q, rng)

        # repair  (signature: sol, inst, removed_ids, rng, ...)
        r_op = REPAIR_OPERATORS[r_name]
        if r_name == "R2":
            r_op(s_candidate, inst, removed, rng,
                 alpha=params.alpha, beta=params.beta, gamma=params.gamma,
                 penalty_phi=params.penalty_phi)
        else:
            r_op(s_candidate, inst, removed, rng,
                 alpha=params.alpha, beta=params.beta, gamma=params.gamma)

        # evaluate
        z_cand, _, _, _ = compute_objective(s_candidate, inst,
                                            params.alpha, params.beta,
                                            params.gamma)

        # ── score update ──────────────────────────────────────────────────────
        accepted = False
        if z_cand < z_best:
            score = sigma1
            s_best = s_candidate.copy()
            z_best = z_cand
            s = s_candidate
            z_curr = z_cand
            accepted = True
        elif z_cand < z_curr:
            score = sigma2
            s = s_candidate
            z_curr = z_cand
            accepted = True
        else:
            # SA acceptance
            delta = z_cand - z_curr
            if T > 1e-12 and rng.random() < math.exp(-delta / T):
                score = sigma3
                s = s_candidate
                z_curr = z_cand
                accepted = True
            else:
                score = sigma4

        destroy_stats[d_name].score += score
        destroy_stats[d_name].used  += 1
        repair_stats[r_name].score  += score
        repair_stats[r_name].used   += 1

        # ── cooling ───────────────────────────────────────────────────────────
        T *= params.cooling

        # ── segment-end weight update ─────────────────────────────────────────
        if it % params.segment_size == 0:
            for st in destroy_stats.values():
                if st.used > 0:
                    avg = st.score / st.used
                    st.weight = (1 - params.eta) * st.weight + params.eta * avg
                st.score, st.used = 0.0, 0
            for st in repair_stats.values():
                if st.used > 0:
                    avg = st.score / st.used
                    st.weight = (1 - params.eta) * st.weight + params.eta * avg
                st.score, st.used = 0.0, 0

        # ── history ──────────────────────────────────────────────────────────
        history.best_obj.append(z_best)
        history.current_obj.append(z_curr)
        history.temperature.append(T)
        history.destroy_used.append(d_name)
        history.repair_used.append(r_name)

        if params.verbose and it % max(1, params.n_iter // 10) == 0:
            print(f"iter {it:5d}  z_curr={z_curr:9.2f}  z_best={z_best:9.2f}"
                  f"  T={T:7.3f}  d={d_name} r={r_name} q={q}")

    return s_best, history
