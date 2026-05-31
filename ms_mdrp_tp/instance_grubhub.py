"""
Grubhub MDRP Instance Loader
=============================

Loads instances from the public Grubhub MDRP library
(https://github.com/grubhub/mdrplib, Reyes et al. 2018) and converts
them into the MS-MDRP-TP Instance format used by the rest of the
package.

Real file format (verified on 0o50t75s1p100):

    instance_parameters.txt
        Single TSV row with the columns:
        meters_per_minute  pickup_service_min  dropoff_service_min
        target_click_to_door  max_click_to_door  pay_per_order
        guaranteed_pay_per_hour

    restaurants.txt
        Header row, then rows of:  restaurant_id (str, e.g. "r1")  x  y

    orders.txt
        Header row, then rows of:
        order_id  x  y  placement_time  restaurant_id  ready_time
        where restaurant_id is a string like "r1".

    couriers.txt
        Header row, then rows of:
        courier_id  x  y  on_time  off_time

    instance_characteristics.txt  (informational; not parsed)
    instance_summary.pdf          (informational; not parsed)

Tier overlay
------------
The Grubhub library does not assign service tiers (all customers are
treated symmetrically — exactly the gap MS-MDRP-TP addresses). We
overlay tiers synthetically using a fixed seed (default 42) so the
assignment is reproducible.

USAGE
-----
    from ms_mdrp_tp.instance_grubhub import load_grubhub_instance
    inst = load_grubhub_instance(
        r"C:\\Python Workspace\\mdrplib\\public_instances\\0o50t75s1p100",
        tier_ratios=(0.10, 0.30, 0.60),
        max_orders=50, max_couriers=10,
    )
"""
from __future__ import annotations
import os
import math
from typing import Tuple, Optional, List, Dict

import numpy as np

from .instance import Instance, Order, Courier


# ── File parsing helpers ────────────────────────────────────────────────


def _read_rows(path: str) -> List[List[str]]:
    """Read a whitespace-separated file, discard the header line and
    any blank/comment lines, return rows as lists of strings."""
    rows: List[List[str]] = []
    with open(path, "r") as f:
        _header = f.readline()
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            rows.append(line.split())
    return rows


def _read_parameters(path: str) -> Dict[str, float]:
    """Parse the single-row TSV file with global parameters.

    The Grubhub format puts the column names on line 1 and the values
    on line 2, separated by whitespace/tabs. We zip them together.
    """
    with open(path, "r") as f:
        lines = [l.strip() for l in f if l.strip()]
    if len(lines) < 2:
        return {}
    keys = lines[0].split()
    vals = lines[1].split()
    out: Dict[str, float] = {}
    for k, v in zip(keys, vals):
        try:
            out[k] = float(v)
        except ValueError:
            pass
    return out


def _euclidean(x1: float, y1: float, x2: float, y2: float) -> float:
    """Euclidean distance in the instance coordinate system (metres)."""
    return math.hypot(x2 - x1, y2 - y1)


def _resolve_files(instance_dir: str) -> Dict[str, str]:
    """Find the four .txt files we need by name substring."""
    if not os.path.isdir(instance_dir):
        raise FileNotFoundError(
            f"Grubhub instance folder not found: {instance_dir}")
    files_in_dir = [f for f in os.listdir(instance_dir)
                    if f.lower().endswith(".txt")]

    def _find(must_have: List[str], avoid: List[str] = []) -> Optional[str]:
        for fn in files_in_dir:
            lname = fn.lower()
            if any(av in lname for av in avoid):
                continue
            if all(kw in lname for kw in must_have):
                return os.path.join(instance_dir, fn)
        return None

    paths = {
        # avoid matching "instance_characteristics" by excluding "char"
        "params":    _find(["parameter"]),
        "rest":      _find(["restaurant"]),
        "orders":    _find(["order"]),
        "couriers":  _find(["courier"]) or _find(["driver"]),
    }
    missing = [k for k, v in paths.items() if v is None]
    if missing:
        raise FileNotFoundError(
            f"Could not find files for {missing} in {instance_dir}. "
            f"Found: {files_in_dir}")
    return paths


# ── Main loader ────────────────────────────────────────────────────────


def load_grubhub_instance(
    instance_dir: str,
    tier_ratios: Tuple[float, float, float] = (0.10, 0.30, 0.60),
    tier_seed: int = 42,
    courier_cost_per_min: float = 0.15,
    max_couriers: Optional[int] = None,
    max_orders: Optional[int] = None,
) -> Instance:
    """
    Load one Grubhub instance, optionally sub-sampling for tractability.

    Parameters
    ----------
    instance_dir : path to a folder like "0o50t75s1p100".
    tier_ratios  : (express, premium, normal) shares; must sum to 1.
    tier_seed    : seed for the tier overlay assignment.
    courier_cost_per_min : operating cost rate (currency / min).
    max_orders, max_couriers : optional caps for sub-sampling. Sub-
        sampling is deterministic: the orders are taken in placement-
        time order (the earliest k), and couriers in on-time order.
    """
    rng = np.random.RandomState(tier_seed)
    paths = _resolve_files(instance_dir)

    # ── 1) Global parameters ──────────────────────────────────────────────
    params = _read_parameters(paths["params"])
    meters_per_minute = params.get("meters_per_minute", 1.0)
    pickup_service    = params.get("pickup",  4.0)   # fallback 4 min
    # The Grubhub header is "pickup service minutes" but our parser
    # splits on whitespace so the key is just "pickup". Same for dropoff.
    if "pickup" not in params:
        # try alternative spellings
        for k in params:
            if "pickup" in k.lower():
                pickup_service = params[k]; break
    dropoff_service = params.get("dropoff", 4.0)
    if "dropoff" not in params:
        for k in params:
            if "dropoff" in k.lower():
                dropoff_service = params[k]; break

    # ── 2) Restaurants ────────────────────────────────────────────────────
    # Columns: restaurant_id (str), x (m), y (m)
    rest_rows = _read_rows(paths["rest"])
    rest_id_to_idx: Dict[str, int] = {}
    rest_coords: List[Tuple[float, float]] = []
    for row in rest_rows:
        if len(row) < 3:
            continue
        rid_str = row[0]
        try:
            x = float(row[1]); y = float(row[2])
        except ValueError:
            continue
        rest_id_to_idx[rid_str] = len(rest_id_to_idx) + 1  # 1-based
        rest_coords.append((x, y))
    n_restaurants = len(rest_coords)

    # ── 3) Orders ─────────────────────────────────────────────────────────
    # Columns: order_id (str), x, y, placement_time, restaurant_id (str),
    #          ready_time
    raw_orders: List[Tuple[str, float, float, float, str, float]] = []
    for row in _read_rows(paths["orders"]):
        if len(row) < 6:
            continue
        try:
            oid     = row[0]
            x       = float(row[1])
            y       = float(row[2])
            placed  = float(row[3])
            rest_id = row[4]
            ready   = float(row[5])
        except ValueError:
            continue
        raw_orders.append((oid, x, y, placed, rest_id, ready))

    # Sub-sample by placement time if requested.
    raw_orders.sort(key=lambda r: r[3])
    if max_orders is not None and len(raw_orders) > max_orders:
        raw_orders = raw_orders[:max_orders]

    # Restrict to orders whose restaurant we recognise.
    raw_orders = [r for r in raw_orders if r[4] in rest_id_to_idx]
    n_orders = len(raw_orders)

    # Synthetic tier overlay: shuffle a multiset matching the target.
    target = np.array(tier_ratios, dtype=float)
    target = target / target.sum()
    counts = np.zeros(3, dtype=int)
    counts[0] = round(n_orders * target[0])
    counts[1] = round(n_orders * target[1])
    counts[2] = n_orders - counts[0] - counts[1]
    tier_pool = (["express"] * counts[0] +
                 ["premium"] * counts[1] +
                 ["normal"]  * counts[2])
    rng.shuffle(tier_pool)

    # Build Order objects and customer coords list.
    # Customer nodes occupy indices  n_rest+1 .. n_rest+n_orders.
    orders: List[Order] = []
    customer_coords: List[Tuple[float, float]] = []
    for i, (oid, x, y, placed, rest_id, ready) in enumerate(raw_orders):
        cust_idx = n_restaurants + 1 + i
        rest_idx = rest_id_to_idx[rest_id]
        prep_time = max(0.0, ready - placed)
        orders.append(Order(
            id=i,
            restaurant_id=rest_idx,
            customer_id=cust_idx,
            placement_time=placed,
            prep_time=prep_time,
            tier=tier_pool[i],
        ))
        customer_coords.append((x, y))

    n_customers = len(customer_coords)

    # ── 4) Couriers ───────────────────────────────────────────────────────
    # Columns: courier_id (str), x, y, on_time, off_time
    raw_couriers: List[Tuple[float, float, float, float]] = []
    for row in _read_rows(paths["couriers"]):
        if len(row) < 5:
            continue
        try:
            x      = float(row[1]); y = float(row[2])
            on_t   = float(row[3]); off_t = float(row[4])
        except ValueError:
            continue
        raw_couriers.append((x, y, on_t, off_t))

    raw_couriers.sort(key=lambda r: r[2])  # by on_time
    if max_couriers is not None and len(raw_couriers) > max_couriers:
        raw_couriers = raw_couriers[:max_couriers]
    n_couriers = len(raw_couriers)

    couriers = [Courier(id=k, cost_per_min=courier_cost_per_min)
                for k in range(n_couriers)]

    # ── 5) Build coordinate & travel-time arrays ──────────────────────────
    # Node layout: depot (0), restaurants (1..R), customers (R+1..R+C).
    # Depot = centroid of courier start positions.
    courier_starts = np.array([(r[0], r[1]) for r in raw_couriers])
    depot_xy = courier_starts.mean(axis=0) if n_couriers > 0 \
                else np.array([0.0, 0.0])
    N = 1 + n_restaurants + n_customers
    coords = np.zeros((N, 2))
    coords[0]                   = depot_xy
    coords[1:1 + n_restaurants] = rest_coords
    coords[1 + n_restaurants:N] = customer_coords

    # Travel time = distance (m) / speed (m/min)
    travel_time = np.zeros((N, N))
    for i in range(N):
        for j in range(N):
            if i == j:
                continue
            d_m = _euclidean(coords[i, 0], coords[i, 1],
                             coords[j, 0], coords[j, 1])
            travel_time[i, j] = d_m / meters_per_minute

    # ── 6) Planning horizon ──────────────────────────────────────────────
    if raw_orders:
        earliest = min(r[3] for r in raw_orders)
    else:
        earliest = 0.0
    if raw_couriers:
        latest = max(r[3] for r in raw_couriers)
    else:
        latest = earliest + 240.0
    horizon = max(120.0, latest - earliest + 60.0)

    return Instance(
        orders=orders,
        couriers=couriers,
        n_restaurants=n_restaurants,
        n_customers=n_customers,
        travel_time=travel_time,
        coordinates=coords,
        planning_horizon=horizon,
    )
