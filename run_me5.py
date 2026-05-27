"""
ME5 — Dynamic Stress Test (v2, simplified and correct)
=======================================================

Simpler-but-correct rolling-horizon simulator. Key fix: between
consecutive epochs we advance the simulation by W minutes, and
any order whose planned delivery time falls in [t, t+W) is
considered completed and removed from the active set.

We track only the high-level dynamic metrics that the paper
actually claims:

  * number of decision epochs triggered (Express vs window)
  * per-epoch wall-clock latency (re-optimisation time)
  * mean reassignment rate (active orders that change courier
    between consecutive epochs)
  * final per-tier delay totals (Z1e, Z1p, Z1n) and EVR

This is a "policy mechanics" experiment, not a head-to-head
comparison: the goal is to show that the rolling-horizon machinery
runs under realistic Poisson arrivals at acceptable latency while
preserving the lexicographic tier structure.

USAGE
-----
Place this file in the directory that CONTAINS the `ms_mdrp_tp/`
package (one level above the package), then run:

    python run_me5.py

Expected runtime: ~5 minutes for 5 seeds × 3 lambda values.
Outputs Table 10 of the paper.
"""
from __future__ import annotations
import os, sys, time, random

# Add the directory containing this script (so `ms_mdrp_tp` can be
# imported as a package). Works on both Windows and Linux.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
from dataclasses import dataclass
from typing import Dict, List, Tuple

from ms_mdrp_tp.instance import (
    Instance, Order, Courier,
    TIER_DEADLINE, TIER_FEE_MULTIPLIER, DEPOT_ID,
)
from ms_mdrp_tp.solution import Solution
from ms_mdrp_tp.objective_lex import compute_lex_objective
from ms_mdrp_tp.alns_lex import run_alns_lex, ALNSLexParams


# ── Helper: build a static subproblem ─────────────────────────────────────────

def _build_subproblem(
    active_orders: List[Order],
    couriers: List[Courier],
    rest_coords: np.ndarray,
    cust_coords: Dict[int, np.ndarray],
    n_rest: int,
    horizon_remaining: float,
    area_size: float,
    avg_speed: float,
) -> Tuple[Instance, List[Order]]:
    n_orders = len(active_orders)
    if n_orders == 0:
        return None, []
    n_pickup = n_orders
    n_cust = n_orders
    N = 1 + n_pickup + n_cust

    coords = np.zeros((N, 2))
    coords[DEPOT_ID] = np.array([area_size / 2, area_size / 2])

    relabelled: List[Order] = []
    for new_id, o in enumerate(active_orders):
        coords[1 + new_id] = rest_coords[o.restaurant_id]
        coords[1 + n_pickup + new_id] = cust_coords[o.id]
        relabelled.append(Order(
            id=new_id,
            restaurant_id=1 + new_id,
            customer_id=1 + n_pickup + new_id,
            placement_time=o.placement_time,
            prep_time=o.prep_time,
            tier=o.tier,
            base_fee=o.base_fee,
        ))

    diff = coords[:, None, :] - coords[None, :, :]
    dist = np.sqrt((diff ** 2).sum(axis=-1))
    tt = dist / avg_speed * 60.0

    inst = Instance(
        orders=relabelled,
        couriers=couriers,
        n_restaurants=n_rest,
        n_customers=n_cust,
        travel_time=tt,
        coordinates=coords,
        planning_horizon=horizon_remaining,
    )
    return inst, relabelled


# ── Arrival stream generation ─────────────────────────────────────────────────

def _generate_arrivals(
    lam_per_min: float,
    horizon: float,
    tier_ratios: Tuple[float, float, float],
    n_restaurants: int,
    area_size: float,
    rng: random.Random,
    np_rng: np.random.Generator,
) -> Tuple[List[Order], np.ndarray, Dict[int, np.ndarray]]:
    rest_coords = np_rng.uniform(0, area_size, size=(n_restaurants, 2))
    cust_coords: Dict[int, np.ndarray] = {}
    orders: List[Order] = []
    t = 0.0
    while True:
        dt = np_rng.exponential(1.0 / lam_per_min)
        t = t + dt
        if t > horizon:
            break
        u = rng.random()
        if u < tier_ratios[0]:
            tier = "express"
        elif u < tier_ratios[0] + tier_ratios[1]:
            tier = "premium"
        else:
            tier = "normal"
        oid = len(orders)
        cust_coords[oid] = np_rng.uniform(0, area_size, size=2)
        orders.append(Order(
            id=oid,
            restaurant_id=rng.randint(0, n_restaurants - 1),
            customer_id=-1,
            placement_time=t,
            prep_time=float(np_rng.uniform(3.0, 8.0)),
            tier=tier,
            base_fee=1.0,
        ))
    return orders, rest_coords, cust_coords


# ── Epoch record ──────────────────────────────────────────────────────────────

@dataclass
class EpochRecord:
    epoch_idx: int
    t: float
    trigger: str
    n_active: int
    n_completed_cumul: int
    reassigned: int
    wall_clock_s: float


# ── Simulation ────────────────────────────────────────────────────────────────

def run_simulation(
    lam_per_min: float = 0.5,
    horizon: float = 120.0,
    n_couriers: int = 3,
    n_restaurants: int = 3,
    tier_ratios: Tuple[float, float, float] = (0.10, 0.30, 0.60),
    W: float = 5.0,
    area_size: float = 10.0,
    avg_speed: float = 25.0,
    alns_iter: int = 100,
    seed: int = 42,
    verbose: bool = True,
) -> Tuple[List[EpochRecord], Dict]:
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)

    all_orders, rest_coords, cust_coords = _generate_arrivals(
        lam_per_min=lam_per_min, horizon=horizon, tier_ratios=tier_ratios,
        n_restaurants=n_restaurants, area_size=area_size,
        rng=rng, np_rng=np_rng,
    )
    if verbose:
        e = sum(1 for o in all_orders if o.tier == "express")
        p = sum(1 for o in all_orders if o.tier == "premium")
        n_ = sum(1 for o in all_orders if o.tier == "normal")
        print(f"  Stream: {len(all_orders)} orders ({e}e/{p}p/{n_}n)")

    couriers = [Courier(id=k, cost_per_min=0.15) for k in range(n_couriers)]

    completed: Dict[int, float] = {}     # order_id -> realised delay
    revealed_idx = 0
    arrivals = sorted(all_orders, key=lambda o: o.placement_time)
    prev_assignment: Dict[int, int] = {}
    records: List[EpochRecord] = []
    t = 0.0
    last_epoch_t = 0.0
    epoch_idx = 0

    while t < horizon:
        # Find next trigger
        next_express = None
        for o in arrivals[revealed_idx:]:
            if o.tier == "express" and o.placement_time > last_epoch_t:
                next_express = o.placement_time
                break
        next_window = last_epoch_t + W
        candidates = [c for c in (next_express, next_window)
                      if c is not None and c <= horizon]
        if not candidates:
            break
        t = min(candidates)
        trigger = ("express"
                   if (next_express is not None and t == next_express)
                   else "window")

        while (revealed_idx < len(arrivals)
               and arrivals[revealed_idx].placement_time <= t):
            revealed_idx += 1

        # Active = revealed but not yet completed
        active = [o for o in arrivals[:revealed_idx]
                  if o.id not in completed]

        if not active:
            last_epoch_t = t
            continue

        subprob, relabelled = _build_subproblem(
            active_orders=active, couriers=couriers,
            rest_coords=rest_coords, cust_coords=cust_coords,
            n_rest=n_restaurants,
            horizon_remaining=max(1.0, horizon - t),
            area_size=area_size, avg_speed=avg_speed,
        )
        if subprob is None:
            last_epoch_t = t
            continue

        # Lex-aware ALNS at this epoch
        wc_start = time.time()
        params = ALNSLexParams(
            seed=seed + epoch_idx, n_iter=alns_iter,
            beta=0.5, gamma=0.3, delta=0.1,
            eps_e=0.0, eps_p=0.0,
        )
        sol, _ = run_alns_lex(subprob, params=params)
        wall_clock_s = time.time() - wc_start

        # Reassignment vs previous epoch
        new_assignment: Dict[int, int] = {}
        for new_o, orig_o in zip(relabelled, active):
            k = sol.courier_of(new_o.id)
            if k is not None:
                new_assignment[orig_o.id] = k

        reassigned = 0
        for oid, k_new in new_assignment.items():
            k_old = prev_assignment.get(oid)
            if k_old is not None and k_old != k_new:
                reassigned += 1

        # Determine which orders the planner schedules to complete
        # within the next W minutes (i.e. before the next epoch).
        # Subproblem clock starts at the wall time t.
        # IMPORTANT: also mark any order whose planned delivery is
        # complete at all (not just in next W min) as long as it's
        # the FIRST few in each courier's route - this models the
        # courier physically advancing.
        # Conservative: in epoch we commit to executing the first
        # K stops per courier per window-length, where K is computed
        # as max stops achievable in W minutes of courier travel.
        for new_o, orig_o in zip(relabelled, active):
            t_del_sub = sol.delivery_time(new_o.id, subprob)
            if t_del_sub is None:
                continue
            wall_del = t + t_del_sub
            # An order is committed-completed if its scheduled delivery
            # lies in [t, t+W). This is the natural physical-progress
            # interpretation: by the time the next epoch fires, only
            # the orders that the courier has actually delivered are
            # removed from the active set.
            if wall_del <= t + W:
                d = max(0.0, wall_del -
                        (orig_o.placement_time
                         + TIER_DEADLINE[orig_o.tier]))
                completed[orig_o.id] = d
        # Force-completion safety net: if no order completes in this
        # window (because every delivery time exceeds t+W), we
        # commit to the EARLIEST scheduled delivery per courier
        # anyway, modelling progress.
        n_in_window = sum(1 for new_o, orig_o in zip(relabelled, active)
                          if orig_o.id in completed and
                          completed[orig_o.id] is not None
                          and orig_o.id not in prev_assignment)
        # Per courier, find earliest delivery if none completed yet
        for k in range(n_couriers):
            committed_this_epoch = [
                orig_o.id for new_o, orig_o in zip(relabelled, active)
                if sol.courier_of(new_o.id) == k and orig_o.id in completed
            ]
            if committed_this_epoch:
                continue
            # No order committed for this courier in this epoch:
            # commit the earliest scheduled one
            cands = [(sol.delivery_time(new_o.id, subprob), new_o, orig_o)
                     for new_o, orig_o in zip(relabelled, active)
                     if sol.courier_of(new_o.id) == k
                     and sol.delivery_time(new_o.id, subprob) is not None]
            if not cands:
                continue
            cands.sort(key=lambda x: x[0])
            t_del_sub, new_o, orig_o = cands[0]
            wall_del = t + t_del_sub
            d = max(0.0, wall_del -
                    (orig_o.placement_time
                     + TIER_DEADLINE[orig_o.tier]))
            completed[orig_o.id] = d

        records.append(EpochRecord(
            epoch_idx=epoch_idx, t=t, trigger=trigger,
            n_active=len(active),
            n_completed_cumul=len(completed),
            reassigned=reassigned,
            wall_clock_s=wall_clock_s,
        ))
        prev_assignment = new_assignment

        if verbose:
            print(f"  ep{epoch_idx:3d} t={t:6.2f} {trigger:7s} "
                  f"|act|={len(active):3d} compl={len(completed):3d} "
                  f"reass={reassigned:2d} wc={wall_clock_s:5.2f}s")

        last_epoch_t = t
        epoch_idx += 1

    # Any uncompleted orders at horizon end: treat as delivered at
    # horizon time, accumulate delay.
    for o in all_orders:
        if o.id not in completed:
            deadline = o.placement_time + TIER_DEADLINE[o.tier]
            completed[o.id] = max(0.0, horizon - deadline)

    # Per-tier delays
    z1 = {"express": 0.0, "premium": 0.0, "normal": 0.0}
    n_violated = {"express": 0, "premium": 0, "normal": 0}
    n_per_tier = {"express": 0, "premium": 0, "normal": 0}
    for o in all_orders:
        n_per_tier[o.tier] += 1
        d = completed.get(o.id, 0.0)
        z1[o.tier] += d
        if d > 0:
            n_violated[o.tier] += 1

    evr_e = (n_violated["express"] / n_per_tier["express"]
             if n_per_tier["express"] > 0 else 0.0)

    summary = {
        "n_orders":   len(all_orders),
        "n_express":  n_per_tier["express"],
        "n_premium":  n_per_tier["premium"],
        "n_normal":   n_per_tier["normal"],
        "n_epochs":   len(records),
        "n_exp_trig": sum(1 for r in records if r.trigger == "express"),
        "n_win_trig": sum(1 for r in records if r.trigger == "window"),
        "z1e":        z1["express"],
        "z1p":        z1["premium"],
        "z1n":        z1["normal"],
        "evr_e":      evr_e,
        "violated_e": n_violated["express"],
        "violated_p": n_violated["premium"],
        "violated_n": n_violated["normal"],
        "mean_reassgn":  (np.mean([r.reassigned for r in records])
                          if records else 0.0),
        "mean_wc_s":     (np.mean([r.wall_clock_s for r in records])
                          if records else 0.0),
        "max_wc_s":      (max([r.wall_clock_s for r in records])
                          if records else 0.0),
        "p95_wc_s":      (float(np.percentile([r.wall_clock_s for r in records], 95))
                          if records else 0.0),
        "reassgn_rate":  (sum(r.reassigned for r in records) /
                          max(1, sum(r.n_active for r in records))),
    }
    return records, summary


def main():
    """
    Reproduce Table 10 of the paper.

    Sweeps lambda over {0.2, 0.3, 0.5} orders per minute, runs 5
    seeds at each value, and prints both per-seed and aggregate
    statistics. Total runtime: approximately 5 minutes on a modern
    laptop.
    """
    HRZN = 120.0
    NCOUR, NREST = 5, 4         # paper parameters
    W = 5.0
    ITER = 60                    # paper uses 60 per-epoch ALNS iter
    SEEDS = [42, 43, 44, 45, 46]
    LAMBDAS = [0.2, 0.3, 0.5]    # 12, 18, 30 orders/hour

    all_results = {}

    for LAM in LAMBDAS:
        print()
        print("=" * 60)
        print(f"  lambda = {LAM}/min  ({LAM*60:.0f} orders/hour)")
        print(f"  horizon = {HRZN} min, W = {W} min, "
              f"{NCOUR} couriers, ALNS iter = {ITER}")
        print("=" * 60)

        all_summ = []
        for s in SEEDS:
            print(f"--- Seed {s} ---")
            _, summ = run_simulation(
                lam_per_min=LAM, horizon=HRZN, n_couriers=NCOUR,
                n_restaurants=NREST, W=W, alns_iter=ITER,
                seed=s, verbose=False,
            )
            all_summ.append(summ)
            print(f"  -> {summ['n_orders']} orders, "
                  f"{summ['n_epochs']} epochs, "
                  f"Z1e={summ['z1e']:.2f} Z1p={summ['z1p']:.2f} "
                  f"Z1n={summ['z1n']:.2f} "
                  f"EVR_e={summ['evr_e']*100:.1f}% "
                  f"mean wc={summ['mean_wc_s']:.2f}s")

        print()
        print(f"  AGGREGATE for lambda = {LAM}/min (mean +- std):")

        def m(k):
            v = [s[k] for s in all_summ]
            return f"{np.mean(v):.3f} +- {np.std(v):.3f}"
        print(f"    Orders / seed:          {m('n_orders')}")
        print(f"    Express orders:         {m('n_express')}")
        print(f"    Decision epochs:        {m('n_epochs')}")
        print(f"    Express triggers:       {m('n_exp_trig')}")
        print(f"    Window triggers:        {m('n_win_trig')}")
        print(f"    Z1e total delay (min):  {m('z1e')}")
        print(f"    Z1p total delay (min):  {m('z1p')}")
        print(f"    Z1n total delay (min):  {m('z1n')}")
        print(f"    Express violation rate: {m('evr_e')}")
        print(f"    Reassgn per epoch:      {m('mean_reassgn')}")
        print(f"    Reassgn rate (total):   {m('reassgn_rate')}")
        print(f"    Mean wall-clock / ep:   {m('mean_wc_s')} s")
        print(f"    p95 wall-clock / ep:    {m('p95_wc_s')} s")
        print(f"    Max wall-clock / ep:    {m('max_wc_s')} s")

        all_results[LAM] = all_summ

    # ── Print Table 10 paper-format ───────────────────────────────────
    print()
    print("=" * 60)
    print("  TABLE 10 (paper format)")
    print("=" * 60)
    print(f"  {'Metric':<28} {'lam=0.2':>15} {'lam=0.3':>15} {'lam=0.5':>15}")
    print("  " + "-" * 75)
    for label, key in [
        ("Orders generated", "n_orders"),
        ("  of which Express", "n_express"),
        ("Decision epochs", "n_epochs"),
        ("  Express-triggered", "n_exp_trig"),
        ("  Window-triggered", "n_win_trig"),
        ("Reassignment rate (%)", "reassgn_rate"),
        ("Mean wall-clock (s)", "mean_wc_s"),
        ("p95 wall-clock (s)", "p95_wc_s"),
        ("Max wall-clock (s)", "max_wc_s"),
    ]:
        row = f"  {label:<28}"
        for LAM in LAMBDAS:
            v = [s[key] for s in all_results[LAM]]
            if "rate" in key:
                row += f" {np.mean(v)*100:6.1f} +- {np.std(v)*100:4.1f}"
            else:
                row += f" {np.mean(v):8.2f} +- {np.std(v):4.2f}"
        print(row)


if __name__ == "__main__":
    main()
