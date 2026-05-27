"""
ms_mdrp_tp/alns_lex.py
-----------------------
ALNS for MS-MDRP-TP under the HYBRID LEXICOGRAPHIC objective.

Comparison rule:
  Level 1: Z1e   (Express delay)    — strict, with optional eps_e tolerance
  Level 2: Z1p   (Premium delay)    — strict, with optional eps_p tolerance
  Level 3: weighted scalar
           = -beta*Z2 + gamma*Z3 + delta*Z1n

Two key changes from the weighted-sum ALNS:
  1) "better" / "worse" use lex_compare instead of scalar comparison.
  2) SA acceptance is applied ONLY when deterioration occurs at Level 3.
     Deteriorations at Level 1 or Level 2 are rejected outright — the
     lex hierarchy is sacred for customer SLA tiers.

Score table is identical:
  sigma1 = 9 (new global best)
  sigma2 = 5 (better than current)
  sigma3 = 2 (accepted via SA at level 3)
  sigma4 = 0 (rejected)
"""

from __future__ import annotations
import math
import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from .instance import Instance
from .solution import Solution
from .objective_lex import (
    LexObjective, compute_lex_objective,
    lex_compare, lex_deterioration,
    hybrid_lex_compare, hybrid_lex_deterioration,
)
from .initial_lex import priority_greedy_init_lex
from .operators.destroy import DESTROY_OPERATORS
from .operators.repair_lex import REPAIR_LEX_OPERATORS


# ── Parameters ────────────────────────────────────────────────────────────────

@dataclass
class ALNSLexParams:
    n_iter:         int   = 1000
    q_min:          int   = 3
    q_max:          int   = 12
    lam:            float = 0.85       # D3 risk threshold
    eta:            float = 0.20       # adaptive weight reaction factor
    segment_size:   int   = 100        # iterations per weight-update segment
    cooling:        float = 0.995      # SA cooling rate per iteration
    initial_T_pct:  float = 0.05       # T0 calibrated relative to level-3 scale

    # Lex parameters
    eps_e:          float = 0.0        # Express tolerance
    eps_p:          float = 0.0        # Premium tolerance
    beta:           float = 0.5        # Z2 weight at level 3
    gamma:          float = 0.3        # Z3 weight at level 3
    delta:          float = 0.1        # Z1n weight at level 3
    penalty_phi:    float = 1e6        # repair operator hard penalty

    sigma:          Tuple[int, int, int, int] = (9, 5, 2, 0)
    seed:           int   = 42
    verbose:        bool  = False


# ── Stats and history ────────────────────────────────────────────────────────

@dataclass
class OperatorStats:
    weight: float = 1.0
    score:  float = 0.0
    used:   int   = 0


@dataclass
class ALNSLexHistory:
    best_obj:     List[LexObjective] = field(default_factory=list)
    current_obj:  List[LexObjective] = field(default_factory=list)
    level3_scalar_best:    List[float] = field(default_factory=list)
    level3_scalar_current: List[float] = field(default_factory=list)
    temperature:  List[float] = field(default_factory=list)
    destroy_used: List[str]   = field(default_factory=list)
    repair_used:  List[str]   = field(default_factory=list)
    accepted:     List[bool]  = field(default_factory=list)


# ── Helpers ──────────────────────────────────────────────────────────────────

def _level3_scalar(obj: LexObjective, beta: float, gamma: float,
                    delta: float) -> float:
    """Compute the Level-3 scalar (-beta*Z2 + gamma*Z3 + delta*Z1n)."""
    return -beta * obj.z2 + gamma * obj.z3 + delta * obj.z1n


def _roulette(stats: Dict[str, OperatorStats], rng: random.Random) -> str:
    total = sum(s.weight for s in stats.values())
    r = rng.uniform(0, total)
    cum = 0.0
    for name, st in stats.items():
        cum += st.weight
        if r <= cum:
            return name
    return list(stats.keys())[-1]


# ── Main ALNS-Lex ────────────────────────────────────────────────────────────

def run_alns_lex(
    inst: Instance,
    params: ALNSLexParams = ALNSLexParams(),
    initial_solution: Optional[Solution] = None,
    enabled_destroy: Optional[List[str]] = None,
    enabled_repair:  Optional[List[str]] = None,
) -> Tuple[Solution, ALNSLexHistory]:
    """
    Run the hybrid-lexicographic ALNS and return (best_solution, history).

    enabled_destroy / enabled_repair :
        If specified, only these operators are used. Useful for ablation
        (e.g. disable D3 to test the contribution of priority-violation
        removal).
    """
    rng = random.Random(params.seed)

    # ── Initial solution ──────────────────────────────────────────────────
    if initial_solution is None:
        s = priority_greedy_init_lex(
            inst, rng=rng,
            beta=params.beta, gamma=params.gamma, delta=params.delta,
            eps_e=params.eps_e, eps_p=params.eps_p,
            penalty_phi=params.penalty_phi,
        )
    else:
        s = initial_solution.copy()

    z_curr = compute_lex_objective(s, inst)
    s_best = s.copy()
    z_best = z_curr

    # ── Operator pools ────────────────────────────────────────────────────
    # By default, use the STANDARD operator pool (D1, D2, D4, D5 / R1, R3).
    # The proposed operators D3 (slack-aware) and R2 (slack-aware insertion)
    # are available in the codebase but disabled by default — Wilcoxon
    # testing on dense instances showed they do not provide significant
    # improvement under the hybrid lex framework (the lex hierarchy
    # already encodes tier priority sufficiently).
    if enabled_destroy is None:
        enabled_destroy = ["D1", "D2", "D4", "D5"]
    if enabled_repair is None:
        enabled_repair = ["R1", "R3"]

    d_names = list(enabled_destroy)
    r_names = list(enabled_repair)

    destroy_stats = {n: OperatorStats() for n in d_names}
    repair_stats  = {n: OperatorStats() for n in r_names}

    # ── SA initial temperature ────────────────────────────────────────────
    # T0 is calibrated so that a 5%-worse Level 3 scalar is accepted with
    # ~50% probability initially. Level 1/2 worsenings are never SA-accepted.
    z_curr_l3 = _level3_scalar(z_curr, params.beta, params.gamma, params.delta)
    delta0 = abs(z_curr_l3) * params.initial_T_pct + 1.0
    T = -delta0 / math.log(0.5)

    sigma1, sigma2, sigma3, sigma4 = params.sigma
    history = ALNSLexHistory()

    # ── Main loop ─────────────────────────────────────────────────────────
    for it in range(1, params.n_iter + 1):

        d_name = _roulette(destroy_stats, rng)
        r_name = _roulette(repair_stats,  rng)
        q = rng.randint(params.q_min, params.q_max)

        s_cand = s.copy()

        # destroy
        d_op = DESTROY_OPERATORS[d_name]
        if d_name == "D3":
            removed = d_op(s_cand, inst, q, rng, lam=params.lam)
        else:
            removed = d_op(s_cand, inst, q, rng)

        # repair (lex-aware versions)
        r_op = REPAIR_LEX_OPERATORS[r_name]
        r_op(s_cand, inst, removed, rng,
              beta=params.beta, gamma=params.gamma, delta=params.delta,
              eps_e=params.eps_e, eps_p=params.eps_p,
              penalty_phi=params.penalty_phi)

        z_cand = compute_lex_objective(s_cand, inst)

        # ── Score and acceptance decision ─────────────────────────────────
        accepted = False
        score = sigma4

        cmp_best = hybrid_lex_compare(z_cand, z_best,
                                          params.beta, params.gamma, params.delta,
                                          params.eps_e, params.eps_p)
        cmp_curr = hybrid_lex_compare(z_cand, z_curr,
                                          params.beta, params.gamma, params.delta,
                                          params.eps_e, params.eps_p)

        if cmp_best < 0:
            # New global best
            score = sigma1
            s_best = s_cand.copy()
            z_best = z_cand
            s = s_cand
            z_curr = z_cand
            accepted = True
        elif cmp_curr < 0:
            # Better than current (but not new global best)
            score = sigma2
            s = s_cand
            z_curr = z_cand
            accepted = True
        else:
            # cand is worse than or equal to curr. Decide via lex_deterioration.
            det = hybrid_lex_deterioration(z_cand, z_curr,
                                              params.beta, params.gamma, params.delta,
                                              params.eps_e, params.eps_p)
            if det is None:
                # Tied at all levels — accept (no progress but no regression)
                score = sigma3
                s = s_cand
                z_curr = z_cand
                accepted = True
            else:
                level, _delta_at_level = det
                if level in (1, 2):
                    # Deterioration at strict tier level — REJECT (lex law)
                    score = sigma4
                    accepted = False
                else:
                    # level == 3: weighted scalar got worse — try SA
                    l3_cand = _level3_scalar(z_cand, params.beta,
                                              params.gamma, params.delta)
                    l3_curr = _level3_scalar(z_curr, params.beta,
                                              params.gamma, params.delta)
                    delta_l3 = l3_cand - l3_curr
                    if T > 1e-12 and rng.random() < math.exp(-delta_l3 / T):
                        score = sigma3
                        s = s_cand
                        z_curr = z_cand
                        accepted = True

        destroy_stats[d_name].score += score
        destroy_stats[d_name].used  += 1
        repair_stats[r_name].score  += score
        repair_stats[r_name].used   += 1

        # ── Cooling ───────────────────────────────────────────────────────
        T *= params.cooling

        # ── Segment-end weight update ─────────────────────────────────────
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

        # ── History tracking ──────────────────────────────────────────────
        history.best_obj.append(z_best)
        history.current_obj.append(z_curr)
        history.level3_scalar_best.append(
            _level3_scalar(z_best, params.beta, params.gamma, params.delta))
        history.level3_scalar_current.append(
            _level3_scalar(z_curr, params.beta, params.gamma, params.delta))
        history.temperature.append(T)
        history.destroy_used.append(d_name)
        history.repair_used.append(r_name)
        history.accepted.append(accepted)

        if params.verbose and it % max(1, params.n_iter // 10) == 0:
            print(f"iter {it:5d}  z_curr={z_curr}  z_best={z_best}  "
                  f"T={T:7.3f}  d={d_name} r={r_name} q={q}")

    return s_best, history
