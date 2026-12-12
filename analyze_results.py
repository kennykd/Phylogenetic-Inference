#!/usr/bin/env python3
"""Summarize results/<run_id>/trials.csv into the tables for the report. numpy + csv only.

  python analyze_results.py results/monday_01
  python analyze_results.py results/monday_real results/monday_syn     (merges several runs)
  python analyze_results.py results/<run_id> --rows                     (one line per run, no aggregation)

Writes summary_accuracy.csv, summary_speed.csv, summary_strategy.csv next to trials.csv (single run) or into
results/combined (several runs) and prints them.

Conventions (state them in the report):
  * headline accuracy = recovery of the resolvable true splits (synthetic) or of the reference splits (real)
  * accuracy statistics use SUCCESS runs only; the success rate is reported next to them (survivor bias)
  * synthetic: average the runs inside each replicate first, then average over replicates;
    the 95 percent interval is a bootstrap over replicates and is shown only with at least 4 replicates
  * speedups use medians; baseline = median of the same algorithm on the same dataset
  * nothing here is a significance test; use the words "consistent with", not "proven"
"""
import csv
import math
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

NUMERIC = [
    "t_dm", "t_tree", "t_partition", "t_wait", "t_merge",
    "n_taxa", "replicate", "k_nominal", "effective_k", "seed", "trial", "T_pipeline", "T_spawn", "T_end_to_end",
    "recovery_vs_resolvable", "nrf_vs_resolvable", "recovery_vs_truth", "nrf_vs_truth", "recovery_vs_ref",
    "nrf_vs_ref", "n_shared_ref", "n_splits_ref", "nrf_vs_baseline", "recovery_vs_baseline",
]


def load(path: Path) -> List[Dict[str, Any]]:
    rows = []
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            for c in NUMERIC:
                v = r.get(c, "")
                r[c] = float(v) if v not in ("", None) else math.nan
            rows.append(r)
    return rows


def headline(r: Dict[str, Any]) -> float:
    return r["recovery_vs_resolvable"] if r["family"] == "synthetic" else r["recovery_vs_ref"]


def nrf_headline(r: Dict[str, Any]) -> float:
    return r["nrf_vs_resolvable"] if r["family"] == "synthetic" else r["nrf_vs_ref"]


def wilson(k: int, n: int, z: float = 1.96) -> Tuple[float, float]:
    if n == 0:
        return (math.nan, math.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def boot_ci(vals: List[float], n_boot: int = 2000, seed: int = 0) -> Tuple[float, float]:
    v = np.array([x for x in vals if not math.isnan(x)])
    if len(v) < 4:
        return (math.nan, math.nan)
    rng = np.random.default_rng(seed)
    means = [rng.choice(v, size=len(v), replace=True).mean() for _ in range(n_boot)]
    return (float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5)))


def fmt(x: Any, d: int = 3) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "-"
    return f"{x:.{d}f}" if isinstance(x, float) else str(x)


def med(vals: List[float]) -> float:
    v = [x for x in vals if not math.isnan(x)]
    return float(median(v)) if v else math.nan


def mean(vals: List[float]) -> float:
    v = [x for x in vals if not math.isnan(x)]
    return float(np.mean(v)) if v else math.nan


def analyze(rows: List[Dict[str, Any]]):
    base: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    cells: Dict[Tuple, Dict[str, List[Dict[str, Any]]]] = defaultdict(lambda: {"parallel": [], "serial": []})
    for r in rows:
        if r["kind"] == "baseline":
            base[(r["dataset_id"], r["algorithm"])].append(r)
        else:
            key = (r["family"], int(r["n_taxa"]), r["algorithm"], r["strategy"], int(r["k_nominal"]))
            cells[key][r["kind"]].append(r)

    base_time = {k: med([x["T_pipeline"] for x in v if x["status"] == "SUCCESS"]) for k, v in base.items()}
    base_acc = {k: med([headline(x) for x in v if x["status"] == "SUCCESS"]) for k, v in base.items()}

    acc_rows, speed_rows = [], []
    for key in sorted(cells):
        fam, n, algo, strat, k = key
        par, ser = cells[key]["parallel"], cells[key]["serial"]
        ok = [r for r in par if r["status"] == "SUCCESS"]
        lo, hi = wilson(len(ok), len(par))
        by_ds: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for r in ok:
            by_ds[r["dataset_id"]].append(r)
        per_ds_rec, per_ds_delta, per_ds_nrf, per_ds_base = [], [], [], []
        for ds, rs in by_ds.items():
            m = mean([headline(r) for r in rs])
            per_ds_rec.append(m)
            b = base_acc.get((ds, algo), math.nan)
            per_ds_base.append(b)
            per_ds_delta.append(m - b if not math.isnan(b) else math.nan)
            per_ds_nrf.append(mean([r["nrf_vs_baseline"] for r in rs]))
        if fam == "real":
            vals = [headline(r) for r in ok]
            center = med(vals) if len(vals) >= 1 else math.nan   # runs of one partition are identical; read with the "ok" column
            ci = (math.nan, math.nan)
        else:
            center, ci = mean(per_ds_rec), boot_ci(per_ds_rec)
        acc_rows.append({
            "family": fam, "n_taxa": n, "algorithm": algo, "strategy": strat, "k_nominal": k,
            "runs": len(par), "n_success": len(ok), "success_rate": len(ok) / len(par) if par else math.nan,
            "success_ci_lo": lo, "success_ci_hi": hi, "datasets_with_success": len(by_ds),
            "recovery": center, "recovery_ci_lo": ci[0], "recovery_ci_hi": ci[1],
            "baseline_recovery": mean(per_ds_base),
            "delta_vs_baseline": mean(per_ds_delta), "nrf_vs_baseline": mean(per_ds_nrf),
            "effective_k_median": med([r["effective_k"] for r in ok]),
        })

        sp_total, sp_dec, sp_par, sp_total_sp = [], [], [], []
        ds_all = sorted({r["dataset_id"] for r in par})
        for ds in ds_all:
            bt = base_time.get((ds, algo), math.nan)
            pt = med([r["T_pipeline"] for r in par if r["dataset_id"] == ds and r["status"] == "SUCCESS"])
            e2e = med([r["T_end_to_end"] for r in par if r["dataset_id"] == ds and r["status"] == "SUCCESS"])
            st = med([r["T_pipeline"] for r in ser if r["dataset_id"] == ds and r["status"] == "SUCCESS"])
            sp_total.append(bt / pt if pt > 0 else math.nan)
            sp_total_sp.append(bt / e2e if e2e > 0 else math.nan)
            sp_dec.append(bt / st if st > 0 else math.nan)
            sp_par.append(st / pt if pt > 0 else math.nan)
        speed_rows.append({
            "family": fam, "n_taxa": n, "algorithm": algo, "strategy": strat, "k_nominal": k,
            "T_pipeline_median": med([r["T_pipeline"] for r in ok]),
            "T_fail_median": med([r["T_pipeline"] for r in par if r["status"] != "SUCCESS"]),
            "n_failed": sum(1 for r in par if r["status"] != "SUCCESS"),
            "T_spawn_median": med([r["T_spawn"] for r in ok]),
            "baseline_median": med([base_time.get((ds, algo), math.nan) for ds in ds_all]),
            "total_speedup": med(sp_total), "total_speedup_with_spawn": med(sp_total_sp),
            "decomposition_speedup": med(sp_dec), "parallelism_speedup": med(sp_par),
            "datasets": len(ds_all),
        })

    # strategy comparison: agglomerative minus random, per algorithm and k
    strat_rows = []
    keyed = {(r["family"], r["n_taxa"], r["algorithm"], r["strategy"], r["k_nominal"]): r for r in acc_rows}
    signs: Dict[Tuple, Dict[str, float]] = defaultdict(dict)
    for (fam, n, algo, strat, k), r in sorted(keyed.items()):
        if strat != "agglomerative":
            continue
        rnd = keyed.get((fam, n, algo, "random", k))
        if rnd is None:
            continue
        d = r["recovery"] - rnd["recovery"]
        strat_rows.append({
            "family": fam, "n_taxa": n, "algorithm": algo, "k_nominal": k,
            "recovery_random": rnd["recovery"], "recovery_agglomerative": r["recovery"],
            "agg_minus_random": d, "random_success_rate": rnd["success_rate"],
            "agglomerative_success_rate": r["success_rate"],
        })
        signs[(fam, n, k)][algo] = d
    agree = []
    for key, dd in sorted(signs.items()):
        if "NJ" in dd and "BME" in dd and not (math.isnan(dd["NJ"]) or math.isnan(dd["BME"])):
            agree.append((key, np.sign(dd["NJ"]) == np.sign(dd["BME"])))
    return acc_rows, speed_rows, strat_rows, agree


def write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def table(title: str, rows: List[Dict[str, Any]], cols: List[Tuple[str, str]]) -> None:
    print(f"\n=== {title} ===")
    print(" | ".join(h for _, h in cols))
    for r in rows:
        print(" | ".join(fmt(r.get(c)) for c, _ in cols))


def print_rows(path: Path) -> None:
    rows = load(path / "trials.csv")
    cols = ["job_id", "status", "T_pipeline", "t_dm", "t_tree", "t_wait", "t_merge", "effective_k",
            "recovery_vs_ref", "nrf_vs_ref", "n_shared_ref", "n_splits_ref", "recovery_vs_resolvable", "nrf_vs_baseline"]
    print(" | ".join(cols))
    for r in rows:
        print(" | ".join(fmt(r.get(c), 3) if not isinstance(r.get(c), str) else r.get(c) for c in cols))


def main() -> None:
    if "--rows" in sys.argv:
        print_rows(Path([a for a in sys.argv[1:] if a != "--rows"][0]))
        return
    if len(sys.argv) < 2:
        raise SystemExit("usage: python analyze_results.py results/<run_id> [more run dirs]")
    dirs = [Path(p) for p in sys.argv[1:]]
    rows: List[Dict[str, Any]] = []
    for dd in dirs:
        rows.extend(load(dd / "trials.csv"))
    if len(dirs) == 1:
        d = dirs[0]
    else:
        d = dirs[0].parent / "combined"
        d.mkdir(parents=True, exist_ok=True)
    acc, spd, strat, agree = analyze(rows)
    write_csv(d / "summary_accuracy.csv", acc)
    write_csv(d / "summary_speed.csv", spd)
    write_csv(d / "summary_strategy.csv", strat)
    table("ACCURACY (success runs only; recovery = headline metric)", acc, [
        ("family", "data"), ("n_taxa", "n"), ("algorithm", "algo"), ("strategy", "strategy"), ("k_nominal", "k"),
        ("effective_k_median", "eff_k"), ("n_success", "ok"), ("runs", "runs"), ("success_rate", "succ_rate"),
        ("recovery", "recovery"), ("baseline_recovery", "base_rec"), ("recovery_ci_lo", "ci_lo"),
        ("recovery_ci_hi", "ci_hi"), ("delta_vs_baseline", "d_vs_base"), ("nrf_vs_baseline", "nRF_to_base")])
    table("SPEED (medians; speedup = baseline / run)", spd, [
        ("family", "data"), ("n_taxa", "n"), ("algorithm", "algo"), ("strategy", "strategy"), ("k_nominal", "k"),
        ("baseline_median", "base_s"), ("T_pipeline_median", "T_s"), ("n_failed", "n_fail"),
        ("T_fail_median", "T_fail_s"), ("T_spawn_median", "spawn_s"),
        ("total_speedup", "total"), ("total_speedup_with_spawn", "total+spawn"),
        ("decomposition_speedup", "decomp"), ("parallelism_speedup", "parallel")])
    table("STRATEGY: agglomerative minus random (recovery)", strat, [
        ("family", "data"), ("n_taxa", "n"), ("algorithm", "algo"), ("k_nominal", "k"),
        ("recovery_random", "random"), ("recovery_agglomerative", "agglom"), ("agg_minus_random", "diff"),
        ("random_success_rate", "rand_succ"), ("agglomerative_success_rate", "agg_succ")])
    if agree:
        n_ag = sum(1 for _, a in agree if a)
        print(f"\nSign of (agglomerative minus random) agrees between NJ and BME in {n_ag} of {len(agree)} settings "
              f"(descriptive only, consistent with algorithm-independence, not a proof).")
    print(f"\nwrote summary_accuracy.csv, summary_speed.csv, summary_strategy.csv in {d}")


if __name__ == "__main__":
    main()