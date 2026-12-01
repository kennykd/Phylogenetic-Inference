"""
Full Distributed Phylogenetic Inference Experiment Grid & Trial Repeat Protocol (Round 2).

Implements:
  - Unlogged warm-up iterations per configuration (--warmup 1).
  - Strategy-aware trial counts (--random-trials 10, --ahc-trials 5, --baseline-trials 5)
    with deterministic per-trial seeding (base_seed + trial_index).
  - Round-robin trial interleaving across baselines AND distributed cells
    (--interleave-trials, default ON) with `trial_order_index` logging (R2).
  - Pure Python + NumPy NJ and BME engines (Addendum A & B), shared fast matmul DM
    kernel, parallel or serial DM (--dm-modes), NJMerge or graft (--merges),
    parallel vs. serial-subsets execution (--execution) for speedup decomposition (R6),
    and controlled BLAS threads (--blas-threads 1) verified via threadpoolctl.
  - BME convergence tracking (`bme_nni_passes`, `bme_nni_swaps`, `bme_converged`,
    `bme_nni_pass_cap`, `--allow-unconverged`, `bme_converged_fraction`) (R1).
  - Effective partition diagnostics (`effective_k`, `idle_workers`, `cluster_sizes_premerge`,
    `cluster_size_min`, `cluster_size_max`, `size_imbalance`, `n_clusters_merged_by_min_size`) (R4).
  - Failure-aware statistics with Wilson 95% CIs and `n_success<3` guarding (R5).
  - Cross-baseline context columns (`rf_to_nj_baseline`, `rf_to_bme_baseline`,
    `time_vs_nj_baseline_ratio`) (R7) and optional oracle `nj-centroid` strategy (R8).
  - Optional scikit-bio reference_baseline mode (--include-reference-baselines), run
    AFTER all distributed cells so `skbio` is never loaded during timed benchmark paths.
"""

import thread_env  # noqa: F401  # Must precede numpy import (Part 7.1)

import argparse
import csv
from dataclasses import asdict, dataclass, field
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import subprocess
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from coordinator import run_distributed_pipeline, run_serial_subsets_pipeline
from nj_core import InvalidOutputError, TreeStruct, from_newick
from reconstruction import (
    align_fasta_with_mafft,
    compute_distance_matrix,
    configure_blas_threads,
    count_sequence_duplicates,
    reconstruct_tree_from_sequences,
)
from reference_baselines import run_reference_baseline
from thread_env import (
    get_cpu_topology,
    get_threadpool_info,
    get_usable_cpu_count,
    verify_thread_limit,
)
from tree_methods import DEFAULT_BME_MAX_NNI_PASSES, robinson_foulds


# =====================================================================
# 1. CONFIGURATION & CSV/JSON SCHEMAS (PRESERVING ALL EXISTING COLUMNS)
# =====================================================================

TRIAL_CSV_FIELDS = [
    # Existing columns (preserved in order/meaning)
    "dataset",
    "dataset_type",
    "n_taxa",
    "seq_length",
    "mode",
    "reconstruction_algorithm",
    "partition_strategy",
    "partition_count",
    "trial_index",
    "seed",
    "distance_model",
    "status",
    "error_message",
    "global_dm_sec",
    "partition_slice_sec",
    "workers_wall_sec",
    "max_worker_sec",
    "merge_sec",
    "wall_clock_seconds",
    "speedup_vs_baseline",
    "robinson_foulds_raw",
    "robinson_foulds_distance",
    "robinson_foulds_reference",
    "n_tips_output",
    "output_tree_path",
    # Round 1 additions (Item 6, A6, B3, Parts 4/8/9)
    "spawn_ready_sec",
    "wall_clock_with_spawn_sec",
    "speedup_with_spawn",
    "dm_parallel_sec",
    "tree_dispatch_sec",
    "tree_compute_sec",
    "tree_serialize_sec",
    "tree_parse_sec",
    "merge_core_sec",
    "bytes_sent",
    "bytes_received",
    "merge_method",
    "dm_mode",
    "dm_kernel",
    "cluster_sizes",
    "largest_cluster_fraction",
    "n_unique_sequences",
    "n_duplicate_sequences",
    "cpu_count",
    "blas_threads",
    "oversubscribed",
    "partition_sec",
    "bme_nni_passes",
    "njmerge_proposals_examined",
    "njmerge_rule1_rejections",
    "njmerge_rule2_rejections",
    "njmerge_compat_checks",
    "rf_reference_dropped_tips",
    # Round 2 additions (R1, R2, R4, R6, R7, R8, R9)
    "trial_order_index",
    "execution_mode",
    "oversubscribed_physical",
    "effective_k",
    "idle_workers",
    "cluster_sizes_premerge",
    "cluster_size_min",
    "cluster_size_max",
    "size_imbalance",
    "n_clusters_merged_by_min_size",
    "worker_build_sum_sec",
    "worker_build_max_sec",
    "load_imbalance",
    "parallel_efficiency",
    "bme_nni_swaps",
    "bme_converged",
    "bme_nni_pass_cap",
    "rf_to_nj_baseline",
    "rf_to_bme_baseline",
    "time_vs_nj_baseline_ratio",
    "partition_oracle",
]

SUMMARY_CSV_FIELDS = [
    # Existing columns (preserved)
    "dataset",
    "dataset_type",
    "mode",
    "execution_mode",
    "reconstruction_algorithm",
    "partition_strategy",
    "partition_oracle",
    "partition_count",
    "effective_k",
    "merge_method",
    "dm_mode",
    "dm_kernel",
    "oversubscribed",
    "oversubscribed_physical",
    "n_trials_total",
    "n_trials_success",
    "n_success",
    "n_trials_merge_failed",
    "n_trials_invalid_output",
    "n_trials_error",
    "merge_failure_rate",
    "success_rate",
    "success_rate_wilson_lo",
    "success_rate_wilson_hi",
    "bme_converged_fraction",
    "n_bme_unconverged",
    "time_mean_sec",
    "time_std_sec",
    "time_median_sec",
    "time_iqr_sec",
    "time_with_spawn_median_sec",
    "rf_mean",
    "rf_std",
    "rf_median",
    "rf_median_given_success",
    "rf_iqr",
    "rf_ref_mean",
    "rf_ref_median",
    "rf_to_nj_baseline_median",
    "rf_to_bme_baseline_median",
    "time_vs_nj_baseline_ratio_median",
    "speedup_median",
    "speedup_with_spawn_median",
    "decomposition_speedup",
    "parallelism_speedup",
    "total_speedup",
    "parallel_efficiency_median",
    "load_imbalance_median",
    "time_vs_reference_ratio",
    "stats_note",
    # Per-stage medians (Addendum B4)
    "dm_median_sec",
    "partition_median_sec",
    "worker_build_median_sec",
    "merge_core_median_sec",
    "serialize_median_sec",
    "parse_median_sec",
    "time_unstable",
    "rf_unstable",
    "needs_more_trials",
    "stability_flag",
]


@dataclass(frozen=True)
class ExperimentConfig:
    datasets: List[Tuple[str, str, str]]  # (fasta_path, dataset_name, dataset_type)
    algorithms: List[str] = field(default_factory=lambda: ["NJ", "BME"])
    strategies: List[str] = field(default_factory=lambda: ["random", "agglomerative"])
    k_values: List[int] = field(default_factory=lambda: [2, 4, 8])
    merges: List[str] = field(default_factory=lambda: ["njmerge"])
    dm_modes: List[str] = field(default_factory=lambda: ["parallel"])
    executions: List[str] = field(default_factory=lambda: ["parallel"])
    dm_kernel: str = "matmul"
    min_cluster_size: int = 3
    blas_threads: int = 1
    bme_max_nni_passes: Optional[int] = None
    allow_unconverged: bool = False
    interleave_trials: bool = True
    base_seed: int = 42
    random_trials: int = 10
    ahc_trials: int = 5
    baseline_trials: int = 5
    warmup: int = 1
    distance_model: str = "jc69"
    reference_trees: Dict[str, str] = field(default_factory=dict)
    include_reference_baselines: bool = False
    time_iqr_threshold: float = 0.25
    rf_iqr_threshold: float = 0.05
    base_port: int = 5565
    output_csv: str = "experiment_results.csv"
    output_jsonl: str = "experiment_results.jsonl"
    summary_csv: str = "experiment_summary.csv"
    summary_json: str = "experiment_summary.json"
    metadata_json: Optional[str] = None
    trees_dir: str = "experiment_trees"
    max_taxa: int = 2000
    allow_large: bool = False
    calibrate: bool = False
    dry_run: bool = False
    mock: bool = False
    allow_overwrite: bool = False


# =====================================================================
# 2. METADATA, GUARDRAILS & STATISTICAL HELPERS
# =====================================================================

def _sha256_file(path: str) -> Optional[str]:
    if not os.path.exists(path):
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _git_commit_hash() -> Optional[str]:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or None
    except Exception:
        return None


def _pkg_version(name: str) -> Optional[str]:
    try:
        return importlib.metadata.version(name)
    except Exception:
        return None


def write_run_metadata(
    cfg: ExperimentConfig,
    worker_thread_info: Optional[Dict[str, Any]] = None,
) -> str:
    """
    Writes reproducible run metadata JSON next to `cfg.output_csv` (or to
    `cfg.metadata_json` when specified), including CPU topology (`cpu_model`,
    `physical_cores`, `logical_cores`, `smt_enabled`) and runtime BLAS
    threadpool info for coordinator and workers.
    """
    out_dir = os.path.dirname(os.path.abspath(cfg.output_csv))
    os.makedirs(out_dir, exist_ok=True)
    stem = os.path.splitext(os.path.basename(cfg.output_csv))[0]
    stem_meta_path = os.path.join(out_dir, f"{stem}_run_metadata.json")
    default_meta_path = os.path.join(out_dir, "run_metadata.json")

    coord_tp = get_threadpool_info()
    verify_thread_limit(cfg.blas_threads, coord_tp)
    topo = get_cpu_topology()

    fasta_hashes = {
        fasta_path: _sha256_file(fasta_path) for fasta_path, _, _ in cfg.datasets
    }
    metadata = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": _git_commit_hash(),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "cpu_count": topo["logical_cores"],
        "cpu_model": topo["cpu_model"],
        "physical_cores": topo["physical_cores"],
        "logical_cores": topo["logical_cores"],
        "smt_enabled": topo["smt_enabled"],
        "blas_threads": cfg.blas_threads,
        "interleave_trials": cfg.interleave_trials,
        "executions": list(cfg.executions),
        "thread_info": {
            "coordinator": coord_tp,
            "workers": worker_thread_info or {},
        },
        "packages": {
            "numpy": _pkg_version("numpy"),
            "scipy": _pkg_version("scipy"),
            "scikit-bio": _pkg_version("scikit-bio"),
            "pyzmq": _pkg_version("pyzmq"),
            "msgpack": _pkg_version("msgpack"),
            "biopython": _pkg_version("biopython"),
            "dendropy": _pkg_version("dendropy"),
            "threadpoolctl": _pkg_version("threadpoolctl"),
        },
        "command_line": sys.argv,
        "base_seed": cfg.base_seed,
        "input_fasta_sha256": fasta_hashes,
        "config": asdict(cfg),
    }

    if cfg.metadata_json:
        os.makedirs(os.path.dirname(os.path.abspath(cfg.metadata_json)), exist_ok=True)
        with open(cfg.metadata_json, "w") as f:
            json.dump(metadata, f, indent=2)
        return cfg.metadata_json

    with open(stem_meta_path, "w") as f:
        json.dump(metadata, f, indent=2)
    with open(default_meta_path, "w") as f:
        json.dump(metadata, f, indent=2)
    return default_meta_path


def ensure_no_overwrite(paths: List[str], allow_overwrite: bool) -> None:
    """Refuses to overwrite existing result files unless --allow-overwrite is set."""
    if allow_overwrite:
        return
    existing = [p for p in paths if p and os.path.exists(p) and os.path.getsize(p) > 0]
    if existing:
        raise FileExistsError(
            "Refusing to overwrite existing result file(s): "
            + ", ".join(existing)
            + ". Choose new output filenames or pass --allow-overwrite."
        )


def infer_dataset_type(fasta_path: str, explicit_type: Optional[str] = None) -> str:
    if explicit_type:
        return explicit_type
    name = os.path.basename(fasta_path).lower()
    if any(tok in name for tok in ("synth", "sim", "dendropy", "seqgen")):
        return "synthetic"
    return "real_h3n2"


def trials_for_strategy(strategy: str, cfg: ExperimentConfig) -> int:
    s = strategy.lower()
    if s == "none":
        return cfg.baseline_trials
    if s == "random":
        return cfg.random_trials
    return cfg.ahc_trials


def wilson_ci_95(k_success: int, n_total: int) -> Tuple[Optional[float], Optional[float]]:
    """Computes the exact Wilson score 95% confidence interval for a binomial proportion (R5)."""
    if n_total <= 0:
        return None, None
    z = 1.959963984540054
    z2 = z * z
    p = k_success / float(n_total)
    denom = 1.0 + z2 / n_total
    center = (p + z2 / (2.0 * n_total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n_total)) / n_total)) / denom
    lo = max(0.0, center - half)
    hi = min(1.0, center + half)
    return round(lo, 6), round(hi, 6)


def compute_spread_stats(values: List[float]) -> Dict[str, Optional[float]]:
    if not values:
        return {"mean": None, "std": None, "median": None, "iqr": None}
    arr = np.asarray(values, dtype=np.float64)
    mean_v = float(np.mean(arr))
    std_v = float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0
    q25, med_v, q75 = np.percentile(arr, [25, 50, 75])
    return {
        "mean": mean_v,
        "std": std_v,
        "median": float(med_v),
        "iqr": float(q75 - q25),
    }


def evaluate_stability(
    time_iqr: Optional[float],
    rf_iqr: Optional[float],
    time_iqr_threshold: float,
    rf_iqr_threshold: float,
) -> Tuple[bool, bool, bool, str]:
    time_unstable = time_iqr is not None and time_iqr > time_iqr_threshold
    rf_unstable = rf_iqr is not None and rf_iqr > rf_iqr_threshold
    needs_more = time_unstable or rf_unstable

    if time_unstable and rf_unstable:
        flag = "FLAGGED: HIGH_TIME_AND_RF_IQR"
    elif time_unstable:
        flag = "FLAGGED: HIGH_TIME_IQR"
    elif rf_unstable:
        flag = "FLAGGED: HIGH_RF_IQR"
    else:
        flag = "OK"

    return time_unstable, rf_unstable, needs_more, flag


def aggregate_and_check_stability(
    records: List[Dict[str, Any]],
    time_iqr_threshold: float,
    rf_iqr_threshold: float,
) -> List[Dict[str, Any]]:
    """
    Aggregates per-trial logs into grouped summaries with:
      - Failure-aware Wilson 95% CI and `n_success<3` guard (R5)
      - BME convergence fraction & exclusion of unconverged rows from headline stats (R1)
      - Decomposition, parallelism, and total speedups (R6)
      - Cross-baseline RF and NJ-ratio medians (R7)
      - Per-stage medians and `time_vs_reference_ratio`
    """
    grouped: Dict[Tuple[Any, ...], List[Dict[str, Any]]] = defaultdict(list)
    for rec in records:
        key = (
            rec["dataset"],
            rec["dataset_type"],
            rec["mode"],
            rec.get("execution_mode", "parallel" if rec["mode"] == "distributed" else "serial"),
            rec["reconstruction_algorithm"],
            rec["partition_strategy"],
            int(rec["partition_count"]),
            rec.get("merge_method", "none"),
            rec.get("dm_mode", "serial"),
            rec.get("dm_kernel", "matmul"),
        )
        grouped[key].append(rec)

    def _is_valid_headline(r: Dict[str, Any], algo: str) -> bool:
        if r.get("status") != "SUCCESS":
            return False
        if algo == "BME" and r.get("bme_converged") is False:
            return False
        return True

    # Collect baseline, reference_baseline, and serial-subsets medians for R6 & B3
    baseline_medians: Dict[Tuple[str, str, str], float] = {}
    ref_medians: Dict[Tuple[str, str, str], float] = {}
    serial_subset_medians: Dict[Tuple[str, str, str, int, str, str], float] = {}

    for key, group in grouped.items():
        dataset, _, mode, exec_mode, algo, strat, k, merge_m, _, dm_kernel = key
        valid = [r for r in group if _is_valid_headline(r, algo)]
        times = [float(r["wall_clock_seconds"]) for r in valid if r.get("wall_clock_seconds") is not None]
        if not times:
            continue
        med_t = float(np.median(times))
        if mode == "baseline":
            baseline_medians[(dataset, algo, dm_kernel)] = med_t
        elif mode == "reference_baseline":
            ref_medians[(dataset, algo, dm_kernel)] = med_t
        elif mode == "distributed" and exec_mode == "serial-subsets" and len(valid) >= 3:
            serial_subset_medians[(dataset, algo, strat, k, merge_m, dm_kernel)] = med_t

    summaries: List[Dict[str, Any]] = []
    for key, group in grouped.items():
        (
            dataset,
            dataset_type,
            mode,
            exec_mode,
            algo,
            strategy,
            k,
            merge_method,
            dm_mode,
            dm_kernel,
        ) = key

        ok_runs = [r for r in group if r.get("status") == "SUCCESS"]
        mf_runs = [r for r in group if r.get("status") == "MERGE_FAILED"]
        inv_runs = [r for r in group if r.get("status") == "INVALID_OUTPUT"]
        err_runs = [r for r in group if r.get("status") == "ERROR"]

        # R1: BME convergence filtering
        if algo == "BME" and ok_runs:
            conv_runs = [r for r in ok_runs if r.get("bme_converged", True) is not False]
            n_bme_unconv = len(ok_runs) - len(conv_runs)
            bme_conv_frac: Optional[float] = round(len(conv_runs) / float(len(ok_runs)), 6)
        else:
            conv_runs = ok_runs
            n_bme_unconv = 0
            bme_conv_frac = 1.0 if (algo == "BME" and ok_runs) else None

        n_total = len(group)
        n_success = len(ok_runs)
        n_valid = len(conv_runs)
        merge_failure_rate = len(mf_runs) / float(n_total) if n_total > 0 else 0.0
        success_rate = n_success / float(n_total) if n_total > 0 else 0.0
        w_lo, w_hi = wilson_ci_95(n_success, n_total)

        def _vals(col: str, rows_src: List[Dict[str, Any]] = conv_runs) -> List[float]:
            out = []
            for r in rows_src:
                v = r.get(col)
                if v is not None and v != "":
                    fv = float(v)
                    if not math.isnan(fv):
                        out.append(fv)
            return out

        enough_successes = n_valid >= 3
        stats_note = "" if enough_successes else "n_success<3"

        t_stats = compute_spread_stats(_vals("wall_clock_seconds")) if enough_successes else {"mean": None, "std": None, "median": None, "iqr": None}
        t_spawn_stats = compute_spread_stats(_vals("wall_clock_with_spawn_sec")) if enough_successes else {"mean": None, "std": None, "median": None, "iqr": None}
        rf_stats = compute_spread_stats(_vals("robinson_foulds_distance")) if enough_successes else {"mean": None, "std": None, "median": None, "iqr": None}
        ref_stats = compute_spread_stats(_vals("robinson_foulds_reference")) if enough_successes else {"mean": None, "std": None, "median": None, "iqr": None}
        sp_stats = compute_spread_stats(_vals("speedup_vs_baseline")) if enough_successes else {"mean": None, "std": None, "median": None, "iqr": None}
        sp_spawn_stats = compute_spread_stats(_vals("speedup_with_spawn")) if enough_successes else {"mean": None, "std": None, "median": None, "iqr": None}

        rf_nj_med = compute_spread_stats(_vals("rf_to_nj_baseline"))["median"] if enough_successes else None
        rf_bme_med = compute_spread_stats(_vals("rf_to_bme_baseline"))["median"] if enough_successes else None
        t_vs_nj_med = compute_spread_stats(_vals("time_vs_nj_baseline_ratio"))["median"] if enough_successes else None
        peff_med = compute_spread_stats(_vals("parallel_efficiency"))["median"] if enough_successes else None
        limb_med = compute_spread_stats(_vals("load_imbalance"))["median"] if enough_successes else None

        # Per-stage medians (Addendum B4)
        dm_med = compute_spread_stats(_vals("global_dm_sec"))["median"] if enough_successes else None
        part_med = compute_spread_stats(_vals("partition_sec"))["median"] if enough_successes else None
        build_med = compute_spread_stats(_vals("tree_compute_sec"))["median"] if enough_successes else None
        mcore_med = compute_spread_stats(_vals("merge_core_sec"))["median"] if enough_successes else None
        ser_med = compute_spread_stats(_vals("tree_serialize_sec"))["median"] if enough_successes else None
        parse_med = compute_spread_stats(_vals("tree_parse_sec"))["median"] if enough_successes else None

        # R6: Speedup decomposition
        decomp_sp: Optional[float] = None
        par_sp: Optional[float] = None
        tot_sp: Optional[float] = None
        if mode == "distributed" and enough_successes and t_stats["median"] and t_stats["median"] > 0:
            b_med = baseline_medians.get((dataset, algo, dm_kernel))
            ss_med = serial_subset_medians.get((dataset, algo, strategy, k, merge_method, dm_kernel))
            if exec_mode == "parallel":
                if b_med:
                    tot_sp = round(b_med / t_stats["median"], 6)
                if b_med and ss_med and ss_med > 0:
                    decomp_sp = round(b_med / ss_med, 6)
                if ss_med and t_stats["median"] > 0:
                    par_sp = round(ss_med / t_stats["median"], 6)
            elif exec_mode == "serial-subsets":
                if b_med:
                    decomp_sp = round(b_med / t_stats["median"], 6)
                    tot_sp = decomp_sp
                par_sp = 1.0

        # time_vs_reference_ratio for own-engine baseline rows (Addendum B3)
        time_vs_ref: Optional[float] = None
        if mode == "baseline" and t_stats["median"] is not None:
            ref_m = ref_medians.get((dataset, algo, dm_kernel))
            if ref_m and ref_m > 0:
                time_vs_ref = round(t_stats["median"] / ref_m, 6)

        time_unstable, rf_unstable, needs_more, flag = evaluate_stability(
            time_iqr=t_stats["iqr"],
            rf_iqr=rf_stats["iqr"],
            time_iqr_threshold=time_iqr_threshold,
            rf_iqr_threshold=rf_iqr_threshold,
        )

        eff_ks = [int(r["effective_k"]) for r in group if r.get("effective_k") is not None]
        eff_k_val = int(round(float(np.median(eff_ks)))) if eff_ks else k
        oversub = any(bool(r.get("oversubscribed")) for r in group)
        oversub_phys_vals = [r.get("oversubscribed_physical") for r in group if r.get("oversubscribed_physical") is not None]
        oversub_phys: Optional[bool] = any(bool(v) for v in oversub_phys_vals) if oversub_phys_vals else None
        part_oracle = any(bool(r.get("partition_oracle")) for r in group)

        summaries.append(
            {
                "dataset": dataset,
                "dataset_type": dataset_type,
                "mode": mode,
                "execution_mode": exec_mode,
                "reconstruction_algorithm": algo,
                "partition_strategy": strategy,
                "partition_oracle": part_oracle,
                "partition_count": k,
                "effective_k": eff_k_val,
                "merge_method": merge_method,
                "dm_mode": dm_mode,
                "dm_kernel": dm_kernel,
                "oversubscribed": oversub,
                "oversubscribed_physical": oversub_phys,
                "n_trials_total": n_total,
                "n_trials_success": n_success,
                "n_success": n_success,
                "n_trials_merge_failed": len(mf_runs),
                "n_trials_invalid_output": len(inv_runs),
                "n_trials_error": len(err_runs),
                "merge_failure_rate": round(merge_failure_rate, 6),
                "success_rate": round(success_rate, 6),
                "success_rate_wilson_lo": w_lo,
                "success_rate_wilson_hi": w_hi,
                "bme_converged_fraction": bme_conv_frac,
                "n_bme_unconverged": n_bme_unconv,
                "time_mean_sec": t_stats["mean"],
                "time_std_sec": t_stats["std"],
                "time_median_sec": t_stats["median"],
                "time_iqr_sec": t_stats["iqr"],
                "time_with_spawn_median_sec": t_spawn_stats["median"],
                "rf_mean": rf_stats["mean"],
                "rf_std": rf_stats["std"],
                "rf_median": rf_stats["median"],
                "rf_median_given_success": rf_stats["median"] if enough_successes else float("nan"),
                "rf_iqr": rf_stats["iqr"],
                "rf_ref_mean": ref_stats["mean"],
                "rf_ref_median": ref_stats["median"],
                "rf_to_nj_baseline_median": rf_nj_med,
                "rf_to_bme_baseline_median": rf_bme_med,
                "time_vs_nj_baseline_ratio_median": t_vs_nj_med,
                "speedup_median": None if mode == "reference_baseline" else sp_stats["median"],
                "speedup_with_spawn_median": (
                    None if mode == "reference_baseline" else sp_spawn_stats["median"]
                ),
                "decomposition_speedup": decomp_sp,
                "parallelism_speedup": par_sp,
                "total_speedup": tot_sp,
                "parallel_efficiency_median": peff_med,
                "load_imbalance_median": limb_med,
                "time_vs_reference_ratio": time_vs_ref,
                "stats_note": stats_note,
                "dm_median_sec": dm_med,
                "partition_median_sec": part_med,
                "worker_build_median_sec": build_med,
                "merge_core_median_sec": mcore_med,
                "serialize_median_sec": ser_med,
                "parse_median_sec": parse_med,
                "time_unstable": time_unstable,
                "rf_unstable": rf_unstable,
                "needs_more_trials": needs_more,
                "stability_flag": flag,
            }
        )

    return summaries


# =====================================================================
# 3. MOCK EXECUTION ENGINE (EMITS ALL ROUND 2 COLUMNS)
# =====================================================================

def _mock_execute_trial(
    mode: str,
    exec_mode: str,
    algorithm: str,
    strategy: str,
    k: int,
    merge_method: str,
    dm_mode: str,
    dm_kernel: str,
    seed: int,
    n_taxa: int,
    blas_threads: int,
    has_ref_tree: bool,
    trial_order_index: int,
) -> Dict[str, Any]:
    rng = np.random.default_rng(
        seed
        + k * 997
        + (13 if algorithm == "BME" else 7)
        + (31 if merge_method == "njmerge" else 17)
        + (53 if mode == "reference_baseline" else 0)
        + (71 if exec_mode == "serial-subsets" else 0)
    )
    topo = get_cpu_topology()
    cpu_cnt = int(topo["logical_cores"])
    phys_cnt = topo["physical_cores"]
    oversub = k > cpu_cnt and exec_mode == "parallel"
    oversub_phys = (
        bool(k > phys_cnt) if (isinstance(phys_cnt, int) and exec_mode == "parallel") else False
    )
    dm_base = 0.08 if dm_kernel == "matmul" else 0.90

    if mode in ("baseline", "reference_baseline"):
        dm_t = max(0.005, dm_base + rng.normal(0.0, 0.005))
        if mode == "reference_baseline":
            comp_t = (0.07 if algorithm == "NJ" else 0.12) + rng.normal(0.0, 0.005)
        else:
            comp_t = (0.30 if algorithm == "NJ" else 2.60) + rng.normal(0.0, 0.03)
        comp_t = max(0.005, comp_t)
        ser_t = max(0.0005, 0.002 + rng.normal(0.0, 0.0003))
        total_t = dm_t + comp_t + ser_t
        return {
            "status": "SUCCESS",
            "error_message": "",
            "execution_mode": "serial",
            "trial_order_index": trial_order_index,
            "global_dm_sec": round(dm_t, 6),
            "partition_slice_sec": 0.0,
            "partition_sec": 0.0,
            "workers_wall_sec": round(comp_t + ser_t, 6),
            "max_worker_sec": round(comp_t + ser_t, 6),
            "merge_sec": 0.0,
            "wall_clock_seconds": round(total_t, 6),
            "spawn_ready_sec": 0.0,
            "wall_clock_with_spawn_sec": round(total_t, 6),
            "dm_parallel_sec": 0.0,
            "tree_dispatch_sec": round(comp_t + ser_t, 6),
            "tree_compute_sec": round(comp_t, 6),
            "worker_build_sum_sec": round(comp_t, 6),
            "worker_build_max_sec": round(comp_t, 6),
            "load_imbalance": 1.0,
            "parallel_efficiency": 1.0,
            "tree_serialize_sec": round(ser_t, 6),
            "tree_parse_sec": 0.0,
            "merge_core_sec": 0.0,
            "bytes_sent": 0,
            "bytes_received": 0,
            "merge_method": "none",
            "dm_mode": "serial",
            "dm_kernel": dm_kernel,
            "effective_k": 1,
            "idle_workers": 0,
            "cluster_sizes": json.dumps([n_taxa]),
            "cluster_sizes_premerge": json.dumps([n_taxa]),
            "cluster_size_min": n_taxa,
            "cluster_size_max": n_taxa,
            "size_imbalance": 1.0,
            "n_clusters_merged_by_min_size": 0,
            "largest_cluster_fraction": 1.0,
            "n_unique_sequences": int(n_taxa * 0.9),
            "n_duplicate_sequences": n_taxa - int(n_taxa * 0.9),
            "cpu_count": cpu_cnt,
            "blas_threads": blas_threads,
            "oversubscribed": False,
            "oversubscribed_physical": False,
            "bme_nni_passes": 6 if algorithm == "BME" else 0,
            "bme_nni_swaps": 180 if algorithm == "BME" else 0,
            "bme_converged": True,
            "bme_nni_pass_cap": DEFAULT_BME_MAX_NNI_PASSES if algorithm == "BME" else 0,
            "njmerge_proposals_examined": 0,
            "njmerge_rule1_rejections": 0,
            "njmerge_rule2_rejections": 0,
            "njmerge_compat_checks": 0,
            "robinson_foulds_raw": 0.0,
            "robinson_foulds_distance": 0.0,
            "robinson_foulds_reference": 0.08 if has_ref_tree else None,
            "rf_to_nj_baseline": 0.0 if algorithm == "NJ" else 0.14,
            "rf_to_bme_baseline": 0.14 if algorithm == "NJ" else 0.0,
            "time_vs_nj_baseline_ratio": None,
            "rf_reference_dropped_tips": 0 if has_ref_tree else None,
            "partition_oracle": False,
            "n_tips_output": n_taxa,
            "output_tree_path": "MOCK_TREE",
        }

    is_serial_sub = exec_mode == "serial-subsets"
    spawn_t = 0.0 if is_serial_sub else max(0.05, 0.12 * k + rng.normal(0.0, 0.01))
    dm_t = max(0.005, (dm_base if is_serial_sub or dm_mode == "serial" else dm_base / max(1.0, k * 0.6)) + rng.normal(0.0, 0.004))
    part_t = 0.003 if strategy == "random" else 0.010
    per_sub_t = max(0.01, (0.30 if algorithm == "NJ" else 2.60) / (k ** 1.6) + rng.normal(0.0, 0.005))
    sum_build_t = per_sub_t * k
    max_build_t = per_sub_t * 1.15
    comp_t = sum_build_t if is_serial_sub else max_build_t
    ser_t = max(0.0005, 0.0015 + rng.normal(0.0, 0.0002))
    disp_t = comp_t + ser_t + (0.0 if is_serial_sub else 0.005)
    parse_t = 0.004
    mcore_t = max(0.01, (0.25 if merge_method == "njmerge" else 0.03) + rng.normal(0.0, 0.01))
    merge_t = parse_t + mcore_t + ser_t
    total_t = dm_t + part_t + disp_t + merge_t

    base_sz = n_taxa // k
    sizes = [base_sz + (1 if i < (n_taxa % k) else 0) for i in range(k)]

    if strategy == "random":
        base_rf = 0.35 + 0.05 * k if merge_method == "njmerge" else min(0.98, 0.75 + 0.03 * k)
        rf_norm = float(np.clip(base_rf + rng.normal(0.0, 0.045), 0.0, 1.0))
    else:
        rf_norm = float(np.clip((0.08 if algorithm == "BME" else 0.12) + 0.02 * k, 0.0, 1.0))

    max_splits = max(1, 2 * (n_taxa - 3))
    rf_raw = round(rf_norm * max_splits, 1)
    rf_ref = float(np.clip(rf_norm + 0.04, 0.0, 1.0)) if has_ref_tree else None

    return {
        "status": "SUCCESS",
        "error_message": "",
        "execution_mode": exec_mode,
        "trial_order_index": trial_order_index,
        "global_dm_sec": round(dm_t, 6),
        "partition_slice_sec": round(part_t, 6),
        "partition_sec": round(part_t, 6),
        "workers_wall_sec": round(disp_t, 6),
        "max_worker_sec": round(max_build_t + ser_t, 6),
        "merge_sec": round(merge_t, 6),
        "wall_clock_seconds": round(total_t, 6),
        "spawn_ready_sec": round(spawn_t, 6),
        "wall_clock_with_spawn_sec": round(spawn_t + total_t, 6),
        "dm_parallel_sec": round(dm_t if (not is_serial_sub and dm_mode == "parallel") else 0.0, 6),
        "tree_dispatch_sec": round(disp_t, 6),
        "tree_compute_sec": round(comp_t, 6),
        "worker_build_sum_sec": round(sum_build_t, 6),
        "worker_build_max_sec": round(max_build_t, 6),
        "load_imbalance": round(max_build_t / (sum_build_t / k), 6),
        "parallel_efficiency": round(sum_build_t / (k * max_build_t), 6),
        "tree_serialize_sec": round(ser_t * 2, 6),
        "tree_parse_sec": round(parse_t, 6),
        "merge_core_sec": round(mcore_t, 6),
        "bytes_sent": 0 if is_serial_sub else n_taxa * 1750 * (k + 1),
        "bytes_received": 0 if is_serial_sub else n_taxa * n_taxa * 8 + n_taxa * 40,
        "merge_method": merge_method,
        "dm_mode": "serial" if is_serial_sub else dm_mode,
        "dm_kernel": dm_kernel,
        "effective_k": k,
        "idle_workers": 0,
        "cluster_sizes": json.dumps(sizes),
        "cluster_sizes_premerge": json.dumps(sizes),
        "cluster_size_min": min(sizes),
        "cluster_size_max": max(sizes),
        "size_imbalance": round(max(sizes) / float(np.mean(sizes)), 6),
        "n_clusters_merged_by_min_size": 0,
        "largest_cluster_fraction": round(max(sizes) / float(n_taxa), 6),
        "n_unique_sequences": int(n_taxa * 0.9),
        "n_duplicate_sequences": n_taxa - int(n_taxa * 0.9),
        "cpu_count": cpu_cnt,
        "blas_threads": blas_threads,
        "oversubscribed": oversub,
        "oversubscribed_physical": oversub_phys,
        "bme_nni_passes": 4 if algorithm == "BME" else 0,
        "bme_nni_swaps": 90 if algorithm == "BME" else 0,
        "bme_converged": True,
        "bme_nni_pass_cap": DEFAULT_BME_MAX_NNI_PASSES if algorithm == "BME" else 0,
        "njmerge_proposals_examined": (n_taxa * 2) if merge_method == "njmerge" else 0,
        "njmerge_rule1_rejections": (n_taxa // 2) if merge_method == "njmerge" else 0,
        "njmerge_rule2_rejections": (n_taxa // 5) if merge_method == "njmerge" else 0,
        "njmerge_compat_checks": (n_taxa // 2) if merge_method == "njmerge" else 0,
        "robinson_foulds_raw": rf_raw,
        "robinson_foulds_distance": round(rf_norm, 6),
        "robinson_foulds_reference": round(rf_ref, 6) if rf_ref is not None else None,
        "rf_to_nj_baseline": round(rf_norm if algorithm == "NJ" else min(1.0, rf_norm + 0.08), 6),
        "rf_to_bme_baseline": round(rf_norm if algorithm == "BME" else min(1.0, rf_norm + 0.08), 6),
        "time_vs_nj_baseline_ratio": None,
        "rf_reference_dropped_tips": 0 if has_ref_tree else None,
        "partition_oracle": strategy == "nj-centroid",
        "n_tips_output": n_taxa,
        "output_tree_path": "MOCK_TREE",
    }


# =====================================================================
# 4. OUTPUT WRITERS & REPORTING
# =====================================================================

def _clean_csv_val(v: Any) -> Any:
    if v is None:
        return ""
    if isinstance(v, float) and math.isnan(v):
        return "NaN"
    return v


def _clean_json_obj(obj: Any) -> Any:
    if isinstance(obj, float) and math.isnan(obj):
        return None
    if isinstance(obj, dict):
        return {k: _clean_json_obj(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_clean_json_obj(v) for v in obj]
    return obj


def write_trial_outputs(records: List[Dict[str, Any]], csv_path: str, jsonl_path: str) -> None:
    for p in (csv_path, jsonl_path):
        d = os.path.dirname(os.path.abspath(p))
        if d:
            os.makedirs(d, exist_ok=True)
    with open(csv_path, "w", newline="", encoding="utf-8") as cf:
        w = csv.DictWriter(cf, fieldnames=TRIAL_CSV_FIELDS, extrasaction="ignore")
        w.writeheader()
        for r in records:
            w.writerow({k: _clean_csv_val(r.get(k)) for k in TRIAL_CSV_FIELDS})
    with open(jsonl_path, "w", encoding="utf-8") as jf:
        for r in records:
            jf.write(json.dumps(_clean_json_obj(r)) + "\n")


def write_summary_outputs(
    summaries: List[Dict[str, Any]], summary_csv: str, summary_json: str
) -> None:
    for p in (summary_csv, summary_json):
        d = os.path.dirname(os.path.abspath(p))
        if d:
            os.makedirs(d, exist_ok=True)
    with open(summary_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=SUMMARY_CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
        for row in summaries:
            writer.writerow({k: _clean_csv_val(row.get(k)) for k in SUMMARY_CSV_FIELDS})
    with open(summary_json, "w", encoding="utf-8") as f:
        json.dump(_clean_json_obj(summaries), f, indent=2)


def print_summary_report(
    summaries: List[Dict[str, Any]], time_iqr_threshold: float, rf_iqr_threshold: float
) -> None:
    print("\n" + "=" * 140)
    print("AGGREGATED EXPERIMENT SUMMARY (Failure-Aware Wilson 95% CI, Speedup Decomposition & Stability Check)")
    print(f"Thresholds -> Wall-Clock IQR > {time_iqr_threshold:.3f}s | RF IQR > {rf_iqr_threshold:.4f} | Headline stats require n_success >= 3")
    print("=" * 140)
    header = (
        f"{'Dataset':<15} {'Mode':<10} {'Exec':<14} {'Algo':<4} {'Strat':<13} "
        f"{'k(eff)':<7} {'OK/Tot':>6} {'Rate(W95)':<17} | {'TimeMed(s)':<11} "
        f"{'RF|OK':<8} {'DecSp':<6} {'ParSp':<6} {'TotSp':<6} {'PEff':<5} | {'Note/Flag'}"
    )
    print(header)
    print("-" * 140)

    flagged = []
    for s in summaries:
        ok_str = f"{s['n_success']}/{s['n_trials_total']}"
        k_str = f"{s['partition_count']}({s['effective_k']})"
        sr_str = f"{100*s['success_rate']:.0f}%[{100*(s['success_rate_wilson_lo'] or 0):.0f}-{100*(s['success_rate_wilson_hi'] or 0):.0f}]"
        if s["stats_note"]:
            t_str = "n<3"
            rf_str = "NaN"
            dsp_str = psp_str = tsp_str = pe_str = "-"
        else:
            t_str = f"{s['time_median_sec']:.3f}" if s["time_median_sec"] is not None else "-"
            rf_v = s["rf_median_given_success"]
            rf_str = f"{rf_v:.4f}" if (rf_v is not None and not math.isnan(rf_v)) else "NaN"
            dsp_str = f"{s['decomposition_speedup']:.2f}x" if s["decomposition_speedup"] is not None else "-"
            psp_str = f"{s['parallelism_speedup']:.2f}x" if s["parallelism_speedup"] is not None else "-"
            tsp_str = f"{s['total_speedup']:.2f}x" if s["total_speedup"] is not None else "-"
            pe_str = f"{s['parallel_efficiency_median']:.2f}" if s["parallel_efficiency_median"] is not None else "-"

        note_str = s["stats_note"] or s["stability_flag"]
        print(
            f"{s['dataset'][:15]:<15} {s['mode'][:10]:<10} {s['execution_mode'][:14]:<14} "
            f"{s['reconstruction_algorithm']:<4} {s['partition_strategy'][:13]:<13} "
            f"{k_str:<7} {ok_str:>6} {sr_str:<17} | {t_str:<11} "
            f"{rf_str:<8} {dsp_str:<6} {psp_str:<6} {tsp_str:<6} {pe_str:<5} | {note_str}"
        )
        if s["needs_more_trials"]:
            flagged.append(s)

    print(f"\n[STABILITY CHECK] {len(flagged)}/{len(summaries)} configuration(s) flagged for extra trials.")


def _count_grid_executions(cfg: ExperimentConfig) -> Tuple[int, int, int]:
    n_configs = 0
    total_warmups = 0
    total_measured = 0
    for _ in cfg.datasets:
        for _algo in cfg.algorithms:
            n_configs += 1
            total_warmups += cfg.warmup
            total_measured += trials_for_strategy("none", cfg)
            if cfg.include_reference_baselines:
                n_configs += 1
                total_warmups += cfg.warmup
                total_measured += trials_for_strategy("none", cfg)
            for exec_m in cfg.executions:
                dm_modes_for_exec = ["serial"] if exec_m == "serial-subsets" else cfg.dm_modes
                for strategy in cfg.strategies:
                    n_t = trials_for_strategy(strategy, cfg)
                    for _merge in cfg.merges:
                        for _dm_mode in dm_modes_for_exec:
                            for _k in cfg.k_values:
                                n_configs += 1
                                total_warmups += cfg.warmup
                                total_measured += n_t
    return n_configs, total_warmups, total_measured


def _run_calibration(cfg: ExperimentConfig, loaded_datasets: Dict[str, Dict[str, str]]) -> float:
    print("\n[CALIBRATE] Timing one baseline build per (dataset, algorithm)...")
    est_total_sec = 0.0
    for _, prefix, _ in cfg.datasets:
        if prefix not in loaded_datasets:
            continue
        seqs = loaded_datasets[prefix]
        n_taxa = len(seqs)
        for algo in cfg.algorithms:
            _, timings = reconstruct_tree_from_sequences(
                sequences=seqs,
                algorithm=algo,
                distance_model=cfg.distance_model,
                dm_kernel=cfg.dm_kernel,
                bme_max_nni_passes=cfg.bme_max_nni_passes,
            )
            single_sec = float(timings["total_worker_sec"])
            b_runs = cfg.warmup + trials_for_strategy("none", cfg)
            d_runs = 0
            for exec_m in cfg.executions:
                dm_modes_for_exec = ["serial"] if exec_m == "serial-subsets" else cfg.dm_modes
                for strat in cfg.strategies:
                    d_runs += (
                        (cfg.warmup + trials_for_strategy(strat, cfg))
                        * len(cfg.merges)
                        * len(dm_modes_for_exec)
                        * len(cfg.k_values)
                    )
            algo_est = b_runs * single_sec + d_runs * max(single_sec, 0.5)
            est_total_sec += algo_est
            print(
                f"  -> {prefix} (n={n_taxa}) | {algo}: 1 baseline = {single_sec:.3f}s "
                f"(DM={float(timings['dm_time_sec']):.3f}s, build={float(timings['tree_compute_sec']):.3f}s) | "
                f"planned runs={b_runs + d_runs} -> est ~{algo_est:.1f}s ({algo_est / 60.0:.1f} min)"
            )
    print(
        f"[CALIBRATE] Estimated full grid wall time: ~{est_total_sec:.1f}s "
        f"({est_total_sec / 60.0:.2f} min)"
    )
    return est_total_sec


# =====================================================================
# 5. MAIN PROTOCOL ORCHESTRATOR (WITH INTERLEAVED BASELINES + CELLS)
# =====================================================================

def _error_record(
    dataset: str,
    dataset_type: str,
    n_taxa: int,
    seq_length: int,
    mode: str,
    exec_mode: str,
    algo: str,
    strategy: str,
    k: int,
    trial_idx: int,
    trial_order_index: int,
    seed: int,
    cfg: ExperimentConfig,
    status: str,
    error_message: str,
    merge_method: str = "none",
    dm_mode: str = "serial",
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    topo = get_cpu_topology()
    usable_cpus = int(topo["logical_cores"])
    phys = topo["physical_cores"]
    rec: Dict[str, Any] = {
        "dataset": dataset,
        "dataset_type": dataset_type,
        "n_taxa": n_taxa,
        "seq_length": seq_length,
        "mode": mode,
        "execution_mode": exec_mode,
        "reconstruction_algorithm": algo,
        "partition_strategy": strategy,
        "partition_count": k,
        "effective_k": k,
        "idle_workers": 0,
        "trial_index": trial_idx,
        "trial_order_index": trial_order_index,
        "seed": seed,
        "distance_model": cfg.distance_model,
        "status": status,
        "error_message": error_message,
        "global_dm_sec": None,
        "partition_slice_sec": None,
        "partition_sec": None,
        "workers_wall_sec": None,
        "max_worker_sec": None,
        "merge_sec": None,
        "wall_clock_seconds": None,
        "speedup_vs_baseline": None,
        "robinson_foulds_raw": None,
        "robinson_foulds_distance": None,
        "robinson_foulds_reference": None,
        "rf_to_nj_baseline": None,
        "rf_to_bme_baseline": None,
        "time_vs_nj_baseline_ratio": None,
        "n_tips_output": 0,
        "output_tree_path": "",
        "spawn_ready_sec": None,
        "wall_clock_with_spawn_sec": None,
        "speedup_with_spawn": None,
        "dm_parallel_sec": None,
        "tree_dispatch_sec": None,
        "tree_compute_sec": None,
        "worker_build_sum_sec": None,
        "worker_build_max_sec": None,
        "load_imbalance": None,
        "parallel_efficiency": None,
        "tree_serialize_sec": None,
        "tree_parse_sec": None,
        "merge_core_sec": None,
        "bytes_sent": 0,
        "bytes_received": 0,
        "merge_method": merge_method,
        "dm_mode": dm_mode,
        "dm_kernel": cfg.dm_kernel,
        "cluster_sizes": "",
        "cluster_sizes_premerge": "",
        "cluster_size_min": None,
        "cluster_size_max": None,
        "size_imbalance": None,
        "n_clusters_merged_by_min_size": 0,
        "largest_cluster_fraction": None,
        "partition_oracle": strategy == "nj-centroid",
        "n_unique_sequences": None,
        "n_duplicate_sequences": None,
        "cpu_count": usable_cpus,
        "blas_threads": cfg.blas_threads,
        "oversubscribed": (k > usable_cpus and exec_mode == "parallel"),
        "oversubscribed_physical": (
            bool(k > phys) if (isinstance(phys, int) and exec_mode == "parallel") else False
        ),
        "bme_nni_passes": None,
        "bme_nni_swaps": None,
        "bme_converged": None,
        "bme_nni_pass_cap": None,
        "njmerge_proposals_examined": 0,
        "njmerge_rule1_rejections": 0,
        "njmerge_rule2_rejections": 0,
        "njmerge_compat_checks": 0,
        "rf_reference_dropped_tips": None,
    }
    if extra:
        rec.update(extra)
    return rec


def run_protocol(cfg: ExperimentConfig) -> List[Dict[str, Any]]:
    """Executes dry-run, calibration, or full Round 2 interleaved trial repeat protocol."""
    configure_blas_threads(cfg.blas_threads)
    n_configs, total_warmups, total_measured = _count_grid_executions(cfg)

    if cfg.dry_run:
        print("[DRY-RUN] Planned Trial Repeat Protocol Schedule:")
        for fasta_path, prefix, ds_type in cfg.datasets:
            ref_info = cfg.reference_trees.get(prefix, "None")
            print(f"\n  Dataset: {prefix} ({fasta_path}, type={ds_type}, ref_tree={ref_info})")
            for algo in cfg.algorithms:
                n_b = trials_for_strategy("none", cfg)
                print(
                    f"    [BASELINE]    algo={algo:<4} exec=serial         strategy=none          k=1 "
                    f"dm={cfg.dm_kernel:<6} | warmup={cfg.warmup} | trials={n_b}"
                )
                if cfg.include_reference_baselines:
                    print(
                        f"    [REF_BASE]    algo={algo:<4} exec=serial         strategy=none          k=1 "
                        f"dm={cfg.dm_kernel:<6} | warmup={cfg.warmup} | trials={n_b} (skbio)"
                    )
            for exec_m in cfg.executions:
                dm_modes_for_exec = ["serial"] if exec_m == "serial-subsets" else cfg.dm_modes
                for algo in cfg.algorithms:
                    for strategy in cfg.strategies:
                        n_t = trials_for_strategy(strategy, cfg)
                        for merge_m in cfg.merges:
                            for dm_m in dm_modes_for_exec:
                                for k in cfg.k_values:
                                    print(
                                        f"    [DISTRIBUTED] algo={algo:<4} exec={exec_m:<14} strategy={strategy:<13} "
                                        f"merge={merge_m:<7} dm_mode={dm_m:<8} k={k} | "
                                        f"warmup={cfg.warmup} | trials={n_t}"
                                    )
        print(
            f"\n[DRY-RUN GRID TOTALS] Configs: {n_configs} | "
            f"Unlogged warm-ups: {total_warmups} | Measured trials: {total_measured} | "
            f"Total executions: {total_warmups + total_measured} | "
            f"interleave={cfg.interleave_trials} | blas_threads={cfg.blas_threads} | dm_kernel={cfg.dm_kernel}"
        )
        return []

    # Load alignments (unless mock) and enforce --max-taxa size safety guard (B5)
    loaded_datasets: Dict[str, Dict[str, str]] = {}
    if not cfg.mock:
        for fasta_path, prefix, _ in cfg.datasets:
            if not os.path.exists(fasta_path):
                print(f"[WARNING] Dataset not found, skipping: {fasta_path}")
                continue
            aligned_fasta = f"{prefix}_aligned.fasta"
            seqs = align_fasta_with_mafft(fasta_path, aligned_fasta)
            if len(seqs) > cfg.max_taxa and not cfg.allow_large:
                raise SystemExit(
                    f"ERROR: Dataset '{prefix}' has {len(seqs)} taxa, exceeding "
                    f"--max-taxa={cfg.max_taxa}. Pass --allow-large to run anyway."
                )
            loaded_datasets[prefix] = seqs

    if cfg.calibrate:
        if cfg.mock:
            print("[CALIBRATE] --mock specified; skipping real calibration.")
            return []
        _run_calibration(cfg, loaded_datasets)
        return []

    if not cfg.mock and loaded_datasets:
        _run_calibration(cfg, loaded_datasets)

    # Guardrail: never overwrite existing result files unless --allow-overwrite
    out_targets = [cfg.output_csv, cfg.output_jsonl, cfg.summary_csv, cfg.summary_json]
    if cfg.metadata_json:
        out_targets.append(cfg.metadata_json)
    ensure_no_overwrite(out_targets, allow_overwrite=cfg.allow_overwrite)

    os.makedirs(cfg.trees_dir, exist_ok=True)
    meta_path = write_run_metadata(cfg)
    print(f"[INFO] Wrote run metadata -> {meta_path}")

    loaded_ref_trees: Dict[str, TreeStruct] = {}
    for prefix, ref_path in cfg.reference_trees.items():
        if ref_path and os.path.exists(ref_path):
            with open(ref_path, "r") as rf:
                loaded_ref_trees[prefix] = from_newick(rf.read())
            print(f"[INFO] Loaded reference tree for '{prefix}': {ref_path}")

    port_counter = cfg.base_port
    completed_trials = 0
    trial_order_counter = 0
    cpu_cnt = get_usable_cpu_count()
    observed_worker_thread_info: Dict[str, Any] = {}
    all_records: List[Dict[str, Any]] = []
    unconverged_rows: List[Dict[str, Any]] = []
    ref_baseline_contexts: List[Dict[str, Any]] = []

    for fasta_path, prefix, ds_type in cfg.datasets:
        if not cfg.mock and prefix not in loaded_datasets:
            continue

        ref_tree = loaded_ref_trees.get(prefix)
        if cfg.mock:
            sequences: Dict[str, str] = {}
            n_taxa = 431 if "qc" in prefix else 500
            seq_length = 1750
            n_unique, n_dups = int(n_taxa * 0.9), n_taxa - int(n_taxa * 0.9)
        else:
            sequences = loaded_datasets[prefix]
            n_taxa = len(sequences)
            seq_length = len(next(iter(sequences.values())))
            n_unique, n_dups = count_sequence_duplicates(sequences)

        print(f"\n{'=' * 84}")
        print(
            f"[DATASET] {prefix} ({fasta_path}) | type={ds_type} | n={n_taxa} x {seq_length}bp | "
            f"unique={n_unique}, dup={n_dups} | interleave={cfg.interleave_trials} | blas_threads={cfg.blas_threads}"
        )
        print(f"{'=' * 84}", flush=True)

        # Build cell list for this dataset: baselines FIRST in each round, then distributed cells
        # Each cell tuple: (mode, exec_mode, algo, strategy, k, merge_m, dm_m, n_trials)
        cells: List[Tuple[str, str, str, str, int, str, str, int]] = []
        for algo in cfg.algorithms:
            cells.append(("baseline", "serial", algo, "none", 1, "none", "serial", trials_for_strategy("none", cfg)))
        for exec_m in cfg.executions:
            dm_modes_for_exec = ["serial"] if exec_m == "serial-subsets" else cfg.dm_modes
            for algo in cfg.algorithms:
                for strategy in cfg.strategies:
                    n_t = trials_for_strategy(strategy, cfg)
                    for merge_m in cfg.merges:
                        for dm_m in dm_modes_for_exec:
                            for k in cfg.k_values:
                                cells.append(("distributed", exec_m, algo, strategy, k, merge_m, dm_m, n_t))

        # Pre-compute oracle NJ tree ONLY if `nj-centroid` is explicitly requested (outside timed regions)
        oracle_nj_tree: Optional[TreeStruct] = None
        if not cfg.mock and any(c[3] == "nj-centroid" for c in cells):
            o_nwk, _ = reconstruct_tree_from_sequences(
                sequences=sequences,
                algorithm="NJ",
                distance_model=cfg.distance_model,
                dm_kernel=cfg.dm_kernel,
            )
            oracle_nj_tree = from_newick(o_nwk)

        # Unlogged warm-ups (1 per cell when cfg.warmup >= 1)
        if cfg.warmup > 0 and not cfg.mock:
            print(f"  [WARM-UP] Running {cfg.warmup} unlogged warm-up iteration(s) per cell...", flush=True)
            for mode, exec_m, algo, strategy, k, merge_m, dm_m, _ in cells:
                for w in range(cfg.warmup):
                    if mode == "baseline":
                        reconstruct_tree_from_sequences(
                            sequences=sequences,
                            algorithm=algo,
                            distance_model=cfg.distance_model,
                            dm_kernel=cfg.dm_kernel,
                            bme_max_nni_passes=cfg.bme_max_nni_passes,
                        )
                    elif exec_m == "serial-subsets":
                        try:
                            run_serial_subsets_pipeline(
                                fasta_path=fasta_path,
                                output_prefix=prefix,
                                k_partitions=k,
                                algorithm=algo,
                                distance_model=cfg.distance_model,
                                strategy=strategy,
                                seed=cfg.base_seed - 1 - w,
                                prealigned_sequences=sequences,
                                merge=merge_m,
                                dm_kernel=cfg.dm_kernel,
                                min_cluster_size=cfg.min_cluster_size,
                                blas_threads=cfg.blas_threads,
                                bme_max_nni_passes=cfg.bme_max_nni_passes,
                                oracle_tree=oracle_nj_tree if strategy == "nj-centroid" else None,
                            )
                        except Exception as exc:
                            print(f"    (warm-up warning: {exc})")
                    else:
                        w_port = port_counter
                        port_counter += 1
                        try:
                            run_distributed_pipeline(
                                fasta_path=fasta_path,
                                output_prefix=prefix,
                                k_partitions=k,
                                algorithm=algo,
                                distance_model=cfg.distance_model,
                                strategy=strategy,
                                seed=cfg.base_seed - 1 - w,
                                port=w_port,
                                prealigned_sequences=sequences,
                                merge=merge_m,
                                dm_mode=dm_m,
                                dm_kernel=cfg.dm_kernel,
                                min_cluster_size=cfg.min_cluster_size,
                                blas_threads=cfg.blas_threads,
                                bme_max_nni_passes=cfg.bme_max_nni_passes,
                                oracle_tree=oracle_nj_tree if strategy == "nj-centroid" else None,
                            )
                        except Exception as exc:
                            print(f"    (warm-up warning: {exc})")

        # Build execution schedule: round-robin interleaved (default) or cell-by-cell
        schedule: List[Tuple[str, str, str, str, int, str, str, int]] = []
        if cfg.interleave_trials:
            max_t = max((c[7] for c in cells), default=0)
            for t_idx in range(max_t):
                for mode, exec_m, algo, strategy, k, merge_m, dm_m, n_t in cells:
                    if t_idx < n_t:
                        schedule.append((mode, exec_m, algo, strategy, k, merge_m, dm_m, t_idx))
        else:
            for mode, exec_m, algo, strategy, k, merge_m, dm_m, n_t in cells:
                for t_idx in range(n_t):
                    schedule.append((mode, exec_m, algo, strategy, k, merge_m, dm_m, t_idx))

        ds_records: List[Dict[str, Any]] = []
        ds_trees_for_rf: List[Optional[TreeStruct]] = []
        baseline_trees: Dict[str, TreeStruct] = {}

        for mode, exec_m, algo, strategy, k, merge_m, dm_m, trial_idx in schedule:
            completed_trials += 1
            order_idx = trial_order_counter
            trial_order_counter += 1
            seed = cfg.base_seed + trial_idx

            if mode == "baseline":
                out_tree_path = os.path.join(
                    cfg.trees_dir, f"{prefix}_baseline_{algo.lower()}_t{trial_idx}.nwk"
                )
            else:
                out_tree_path = os.path.join(
                    cfg.trees_dir,
                    f"{prefix}_{exec_m}_{algo.lower()}_{strategy}_{merge_m}_{dm_m}_k{k}_t{trial_idx}_s{seed}.nwk",
                )

            tree_obj: Optional[TreeStruct] = None
            try:
                if cfg.mock:
                    m = _mock_execute_trial(
                        mode, exec_m, algo, strategy, k, merge_m, dm_m,
                        cfg.dm_kernel, seed, n_taxa, cfg.blas_threads,
                        has_ref_tree=ref_tree is not None,
                        trial_order_index=order_idx,
                    )
                    record = {
                        "dataset": prefix,
                        "dataset_type": ds_type,
                        "n_taxa": n_taxa,
                        "seq_length": seq_length,
                        "mode": mode,
                        "reconstruction_algorithm": algo,
                        "partition_strategy": strategy,
                        "partition_count": k,
                        "trial_index": trial_idx,
                        "seed": seed,
                        "distance_model": cfg.distance_model,
                        "speedup_vs_baseline": 1.0 if mode == "baseline" else None,
                        "speedup_with_spawn": 1.0 if mode == "baseline" else None,
                        **m,
                    }
                elif mode == "baseline":
                    nwk, timings = reconstruct_tree_from_sequences(
                        sequences=sequences,
                        algorithm=algo,
                        distance_model=cfg.distance_model,
                        dm_kernel=cfg.dm_kernel,
                        bme_max_nni_passes=cfg.bme_max_nni_passes,
                    )
                    if algo not in baseline_trees:
                        with open(out_tree_path, "w") as tf:
                            tf.write(nwk + "\n")
                        baseline_trees[algo] = from_newick(nwk)
                    tree_obj = baseline_trees[algo]

                    rf_ref_val, dropped_tips = (None, None)
                    if ref_tree is not None:
                        _, rf_ref_val, dropped_tips = robinson_foulds(ref_tree, tree_obj)

                    wall_t = float(timings["total_worker_sec"])
                    record = {
                        "dataset": prefix,
                        "dataset_type": ds_type,
                        "n_taxa": n_taxa,
                        "seq_length": seq_length,
                        "mode": "baseline",
                        "execution_mode": "serial",
                        "reconstruction_algorithm": algo,
                        "partition_strategy": "none",
                        "partition_count": 1,
                        "effective_k": 1,
                        "idle_workers": 0,
                        "trial_index": trial_idx,
                        "trial_order_index": order_idx,
                        "seed": seed,
                        "distance_model": cfg.distance_model,
                        "status": "SUCCESS",
                        "error_message": "",
                        "global_dm_sec": round(float(timings["dm_time_sec"]), 6),
                        "partition_slice_sec": 0.0,
                        "partition_sec": 0.0,
                        "workers_wall_sec": round(float(timings["tree_time_sec"]), 6),
                        "max_worker_sec": round(float(timings["tree_time_sec"]), 6),
                        "merge_sec": 0.0,
                        "wall_clock_seconds": round(wall_t, 6),
                        "speedup_vs_baseline": 1.0,
                        "robinson_foulds_raw": 0.0,
                        "robinson_foulds_distance": 0.0,
                        "robinson_foulds_reference": (
                            round(rf_ref_val, 6) if rf_ref_val is not None else None
                        ),
                        "rf_to_nj_baseline": None,
                        "rf_to_bme_baseline": None,
                        "time_vs_nj_baseline_ratio": None,
                        "n_tips_output": tree_obj.n_tips,
                        "output_tree_path": out_tree_path if trial_idx == 0 else "",
                        "spawn_ready_sec": 0.0,
                        "wall_clock_with_spawn_sec": round(wall_t, 6),
                        "speedup_with_spawn": 1.0,
                        "dm_parallel_sec": 0.0,
                        "tree_dispatch_sec": round(float(timings["tree_time_sec"]), 6),
                        "tree_compute_sec": round(float(timings["tree_compute_sec"]), 6),
                        "worker_build_sum_sec": round(float(timings["tree_compute_sec"]), 6),
                        "worker_build_max_sec": round(float(timings["tree_compute_sec"]), 6),
                        "load_imbalance": 1.0,
                        "parallel_efficiency": 1.0,
                        "tree_serialize_sec": round(float(timings["tree_serialize_sec"]), 6),
                        "tree_parse_sec": 0.0,
                        "merge_core_sec": 0.0,
                        "bytes_sent": 0,
                        "bytes_received": 0,
                        "merge_method": "none",
                        "dm_mode": "serial",
                        "dm_kernel": cfg.dm_kernel,
                        "cluster_sizes": json.dumps([n_taxa]),
                        "cluster_sizes_premerge": json.dumps([n_taxa]),
                        "cluster_size_min": n_taxa,
                        "cluster_size_max": n_taxa,
                        "size_imbalance": 1.0,
                        "n_clusters_merged_by_min_size": 0,
                        "largest_cluster_fraction": 1.0,
                        "partition_oracle": False,
                        "n_unique_sequences": n_unique,
                        "n_duplicate_sequences": n_dups,
                        "cpu_count": cpu_cnt,
                        "blas_threads": cfg.blas_threads,
                        "oversubscribed": False,
                        "oversubscribed_physical": False,
                        "bme_nni_passes": int(timings["bme_nni_passes"]),
                        "bme_nni_swaps": int(timings["bme_nni_swaps"]),
                        "bme_converged": bool(timings["bme_converged"]),
                        "bme_nni_pass_cap": int(timings["bme_nni_pass_cap"]),
                        "njmerge_proposals_examined": 0,
                        "njmerge_rule1_rejections": 0,
                        "njmerge_rule2_rejections": 0,
                        "njmerge_compat_checks": 0,
                        "rf_reference_dropped_tips": dropped_tips,
                    }
                    print(
                        f"  [{completed_trials}/{total_measured} | ord={order_idx}] "
                        f"BASELINE {algo:<3} t={trial_idx} | wall={wall_t:.4f}s "
                        f"(DM={float(timings['dm_time_sec']):.4f}s, build={float(timings['tree_compute_sec']):.4f}s)",
                        flush=True,
                    )
                else:
                    # Distributed (parallel or serial-subsets)
                    if exec_m == "serial-subsets":
                        dist_nwk, metrics = run_serial_subsets_pipeline(
                            fasta_path=fasta_path,
                            output_prefix=prefix,
                            k_partitions=k,
                            algorithm=algo,
                            distance_model=cfg.distance_model,
                            strategy=strategy,
                            seed=seed,
                            prealigned_sequences=sequences,
                            merge=merge_m,
                            dm_kernel=cfg.dm_kernel,
                            min_cluster_size=cfg.min_cluster_size,
                            blas_threads=cfg.blas_threads,
                            bme_max_nni_passes=cfg.bme_max_nni_passes,
                            oracle_tree=oracle_nj_tree if strategy == "nj-centroid" else None,
                        )
                    else:
                        port = port_counter
                        port_counter += 1
                        dist_nwk, metrics = run_distributed_pipeline(
                            fasta_path=fasta_path,
                            output_prefix=prefix,
                            k_partitions=k,
                            algorithm=algo,
                            distance_model=cfg.distance_model,
                            strategy=strategy,
                            seed=seed,
                            port=port,
                            prealigned_sequences=sequences,
                            merge=merge_m,
                            dm_mode=dm_m,
                            dm_kernel=cfg.dm_kernel,
                            min_cluster_size=cfg.min_cluster_size,
                            blas_threads=cfg.blas_threads,
                            bme_max_nni_passes=cfg.bme_max_nni_passes,
                            oracle_tree=oracle_nj_tree if strategy == "nj-centroid" else None,
                        )
                    if metrics.get("thread_info", {}).get("workers"):
                        observed_worker_thread_info.update(metrics["thread_info"]["workers"])

                    if metrics["merge_failed"] or dist_nwk is None:
                        record = _error_record(
                            prefix, ds_type, n_taxa, seq_length,
                            "distributed", exec_m, algo, strategy, k, trial_idx,
                            order_idx, seed, cfg, "MERGE_FAILED",
                            metrics["merge_error"],
                            merge_method=merge_m, dm_mode=metrics["dm_mode"],
                            extra={
                                "effective_k": metrics["effective_k"],
                                "idle_workers": metrics["idle_workers"],
                                "spawn_ready_sec": round(metrics["spawn_ready_sec"], 6),
                                "global_dm_sec": round(metrics["global_dm_sec"], 6),
                                "dm_parallel_sec": round(metrics["dm_parallel_sec"], 6),
                                "partition_slice_sec": round(metrics["partition_sec"], 6),
                                "partition_sec": round(metrics["partition_sec"], 6),
                                "workers_wall_sec": round(metrics["tree_dispatch_sec"], 6),
                                "tree_dispatch_sec": round(metrics["tree_dispatch_sec"], 6),
                                "max_worker_sec": round(metrics["max_worker_sec"], 6),
                                "tree_compute_sec": round(metrics["tree_compute_sec"], 6),
                                "worker_build_sum_sec": round(metrics["worker_build_sum_sec"], 6),
                                "worker_build_max_sec": round(metrics["worker_build_max_sec"], 6),
                                "load_imbalance": round(metrics["load_imbalance"], 6),
                                "parallel_efficiency": round(metrics["parallel_efficiency"], 6),
                                "tree_serialize_sec": round(metrics["tree_serialize_sec"], 6),
                                "tree_parse_sec": round(metrics["tree_parse_sec"], 6),
                                "merge_sec": round(metrics["merge_sec"], 6),
                                "bytes_sent": metrics["bytes_sent"],
                                "bytes_received": metrics["bytes_received"],
                                "cluster_sizes": metrics["cluster_sizes_json"],
                                "cluster_sizes_premerge": metrics["cluster_sizes_premerge_json"],
                                "cluster_size_min": metrics["cluster_size_min"],
                                "cluster_size_max": metrics["cluster_size_max"],
                                "size_imbalance": round(metrics["size_imbalance"], 6),
                                "n_clusters_merged_by_min_size": metrics["n_clusters_merged_by_min_size"],
                                "largest_cluster_fraction": round(metrics["largest_cluster_fraction"], 6),
                                "partition_oracle": metrics["partition_oracle"],
                                "n_unique_sequences": metrics["n_unique_sequences"],
                                "n_duplicate_sequences": metrics["n_duplicate_sequences"],
                                "cpu_count": metrics["cpu_count"],
                                "oversubscribed": metrics["oversubscribed"],
                                "oversubscribed_physical": metrics["oversubscribed_physical"],
                                "bme_nni_passes": metrics["bme_nni_passes"],
                                "bme_nni_swaps": metrics["bme_nni_swaps"],
                                "bme_converged": metrics["bme_converged"],
                                "bme_nni_pass_cap": metrics["bme_nni_pass_cap"],
                                "njmerge_proposals_examined": metrics["njmerge_proposals_examined"],
                                "njmerge_rule1_rejections": metrics["njmerge_rule1_rejections"],
                                "njmerge_rule2_rejections": metrics["njmerge_rule2_rejections"],
                                "njmerge_compat_checks": metrics["njmerge_compat_checks"],
                            },
                        )
                        print(
                            f"  [{completed_trials}/{total_measured} | ord={order_idx}] "
                            f"{exec_m:<14} {algo:<3} {strategy:<13} k={k} t={trial_idx} s={seed} -> MERGE_FAILED",
                            flush=True,
                        )
                    else:
                        with open(out_tree_path, "w") as tf:
                            tf.write(dist_nwk + "\n")
                        tree_obj = from_newick(dist_nwk)
                        wall_t = metrics["total_distributed_sec"]
                        wall_w_spawn = metrics["wall_clock_with_spawn_sec"]

                        rf_ref_val, dropped_tips = (None, None)
                        if ref_tree is not None:
                            _, rf_ref_val, dropped_tips = robinson_foulds(ref_tree, tree_obj)

                        record = {
                            "dataset": prefix,
                            "dataset_type": ds_type,
                            "n_taxa": n_taxa,
                            "seq_length": seq_length,
                            "mode": "distributed",
                            "execution_mode": exec_m,
                            "reconstruction_algorithm": algo,
                            "partition_strategy": strategy,
                            "partition_count": k,
                            "effective_k": metrics["effective_k"],
                            "idle_workers": metrics["idle_workers"],
                            "trial_index": trial_idx,
                            "trial_order_index": order_idx,
                            "seed": seed,
                            "distance_model": cfg.distance_model,
                            "status": "SUCCESS",
                            "error_message": "",
                            "global_dm_sec": round(metrics["global_dm_sec"], 6),
                            "partition_slice_sec": round(metrics["partition_sec"], 6),
                            "partition_sec": round(metrics["partition_sec"], 6),
                            "workers_wall_sec": round(metrics["tree_dispatch_sec"], 6),
                            "max_worker_sec": round(metrics["max_worker_sec"], 6),
                            "merge_sec": round(metrics["merge_sec"], 6),
                            "wall_clock_seconds": round(wall_t, 6),
                            "speedup_vs_baseline": None,
                            "robinson_foulds_raw": None,
                            "robinson_foulds_distance": None,
                            "robinson_foulds_reference": (
                                round(rf_ref_val, 6) if rf_ref_val is not None else None
                            ),
                            "rf_to_nj_baseline": None,
                            "rf_to_bme_baseline": None,
                            "time_vs_nj_baseline_ratio": None,
                            "n_tips_output": tree_obj.n_tips,
                            "output_tree_path": out_tree_path,
                            "spawn_ready_sec": round(metrics["spawn_ready_sec"], 6),
                            "wall_clock_with_spawn_sec": round(wall_w_spawn, 6),
                            "speedup_with_spawn": None,
                            "dm_parallel_sec": round(metrics["dm_parallel_sec"], 6),
                            "tree_dispatch_sec": round(metrics["tree_dispatch_sec"], 6),
                            "tree_compute_sec": round(metrics["tree_compute_sec"], 6),
                            "worker_build_sum_sec": round(metrics["worker_build_sum_sec"], 6),
                            "worker_build_max_sec": round(metrics["worker_build_max_sec"], 6),
                            "load_imbalance": round(metrics["load_imbalance"], 6),
                            "parallel_efficiency": round(metrics["parallel_efficiency"], 6),
                            "tree_serialize_sec": round(metrics["tree_serialize_sec"], 6),
                            "tree_parse_sec": round(metrics["tree_parse_sec"], 6),
                            "merge_core_sec": round(metrics["merge_core_sec"], 6),
                            "bytes_sent": metrics["bytes_sent"],
                            "bytes_received": metrics["bytes_received"],
                            "merge_method": merge_m,
                            "dm_mode": metrics["dm_mode"],
                            "dm_kernel": cfg.dm_kernel,
                            "cluster_sizes": metrics["cluster_sizes_json"],
                            "cluster_sizes_premerge": metrics["cluster_sizes_premerge_json"],
                            "cluster_size_min": metrics["cluster_size_min"],
                            "cluster_size_max": metrics["cluster_size_max"],
                            "size_imbalance": round(metrics["size_imbalance"], 6),
                            "n_clusters_merged_by_min_size": metrics["n_clusters_merged_by_min_size"],
                            "largest_cluster_fraction": round(metrics["largest_cluster_fraction"], 6),
                            "partition_oracle": metrics["partition_oracle"],
                            "n_unique_sequences": metrics["n_unique_sequences"],
                            "n_duplicate_sequences": metrics["n_duplicate_sequences"],
                            "cpu_count": metrics["cpu_count"],
                            "blas_threads": metrics["blas_threads"],
                            "oversubscribed": metrics["oversubscribed"],
                            "oversubscribed_physical": metrics["oversubscribed_physical"],
                            "bme_nni_passes": metrics["bme_nni_passes"],
                            "bme_nni_swaps": metrics["bme_nni_swaps"],
                            "bme_converged": metrics["bme_converged"],
                            "bme_nni_pass_cap": metrics["bme_nni_pass_cap"],
                            "njmerge_proposals_examined": metrics["njmerge_proposals_examined"],
                            "njmerge_rule1_rejections": metrics["njmerge_rule1_rejections"],
                            "njmerge_rule2_rejections": metrics["njmerge_rule2_rejections"],
                            "njmerge_compat_checks": metrics["njmerge_compat_checks"],
                            "rf_reference_dropped_tips": dropped_tips,
                        }
                        print(
                            f"  [{completed_trials}/{total_measured} | ord={order_idx}] "
                            f"{exec_m:<14} {algo:<3} {strategy:<13} k={k}({metrics['effective_k']}) "
                            f"t={trial_idx} s={seed} | wall={wall_t:.4f}s",
                            flush=True,
                        )
            except InvalidOutputError as exc:
                record = _error_record(
                    prefix, ds_type, n_taxa, seq_length, mode, exec_m, algo, strategy, k,
                    trial_idx, order_idx, seed, cfg, "INVALID_OUTPUT", str(exc),
                    merge_method=merge_m, dm_mode=dm_m,
                )
            except Exception as exc:
                record = _error_record(
                    prefix, ds_type, n_taxa, seq_length, mode, exec_m, algo, strategy, k,
                    trial_idx, order_idx, seed, cfg, "ERROR", str(exc),
                    merge_method=merge_m, dm_mode=dm_m,
                )

            if (
                record.get("status") == "SUCCESS"
                and algo == "BME"
                and record.get("bme_converged") is False
            ):
                unconverged_rows.append(record)

            ds_records.append(record)
            ds_trees_for_rf.append(tree_obj)

        # Post-pass: compute finalized baseline medians, speedups, and cross-baseline RFs (R2 & R7)
        baseline_median_time: Dict[str, float] = {}
        for algo in cfg.algorithms:
            b_times = [
                float(r["wall_clock_seconds"])
                for r in ds_records
                if r["mode"] == "baseline"
                and r["reconstruction_algorithm"] == algo
                and r["status"] == "SUCCESS"
                and (algo != "BME" or r.get("bme_converged", True) is not False)
                and r.get("wall_clock_seconds") is not None
            ]
            if b_times:
                baseline_median_time[algo] = float(np.median(b_times))

        nj_base_med = baseline_median_time.get("NJ")
        nj_base_tree = baseline_trees.get("NJ")
        bme_base_tree = baseline_trees.get("BME")

        for rec, t_obj in zip(ds_records, ds_trees_for_rf):
            if rec["status"] != "SUCCESS":
                continue
            wall_t = rec.get("wall_clock_seconds")
            wall_w_sp = rec.get("wall_clock_with_spawn_sec")
            algo = rec["reconstruction_algorithm"]
            base_t = baseline_median_time.get(algo)

            if rec["mode"] == "distributed" and base_t and wall_t and wall_t > 0:
                rec["speedup_vs_baseline"] = round(base_t / float(wall_t), 4)
                if wall_w_sp and wall_w_sp > 0:
                    rec["speedup_with_spawn"] = round(base_t / float(wall_w_sp), 4)
            if nj_base_med and wall_t and nj_base_med > 0:
                rec["time_vs_nj_baseline_ratio"] = round(float(wall_t) / nj_base_med, 6)

            if not cfg.mock and t_obj is not None:
                if algo in baseline_trees and rec["mode"] == "distributed":
                    rf_raw, rf_norm, _ = robinson_foulds(baseline_trees[algo], t_obj)
                    rec["robinson_foulds_raw"] = round(rf_raw, 1)
                    rec["robinson_foulds_distance"] = round(rf_norm, 6)
                if nj_base_tree is not None:
                    _, rf_nj, _ = robinson_foulds(nj_base_tree, t_obj)
                    rec["rf_to_nj_baseline"] = round(rf_nj, 6)
                if bme_base_tree is not None:
                    _, rf_bme, _ = robinson_foulds(bme_base_tree, t_obj)
                    rec["rf_to_bme_baseline"] = round(rf_bme, 6)

        all_records.extend(ds_records)

        if cfg.include_reference_baselines:
            ref_baseline_contexts.append({
                "prefix": prefix,
                "ds_type": ds_type,
                "sequences": sequences,
                "n_taxa": n_taxa,
                "seq_length": seq_length,
                "n_unique": n_unique,
                "n_dups": n_dups,
                "ref_tree": ref_tree,
                "baseline_trees": baseline_trees,
                "nj_base_tree": nj_base_tree,
                "bme_base_tree": bme_base_tree,
                "nj_base_med": nj_base_med,
            })

    # Optional reference_baseline runs AFTER all datasets' distributed cells
    # so skbio is never loaded into sys.modules before any timed coordinator run!
    if cfg.include_reference_baselines:
        for ctx in ref_baseline_contexts:
            prefix = ctx["prefix"]
            ds_type = ctx["ds_type"]
            sequences = ctx["sequences"]
            n_taxa = ctx["n_taxa"]
            seq_length = ctx["seq_length"]
            n_unique = ctx["n_unique"]
            n_dups = ctx["n_dups"]
            ref_tree = ctx["ref_tree"]
            baseline_trees = ctx["baseline_trees"]
            nj_base_tree = ctx["nj_base_tree"]
            bme_base_tree = ctx["bme_base_tree"]
            nj_base_med = ctx["nj_base_med"]
            for algo in cfg.algorithms:
                n_b = trials_for_strategy("none", cfg)
                print(
                    f"\n  [REFERENCE_BASELINE (skbio)] {prefix} | algo={algo} | "
                    f"warmup={cfg.warmup} + {n_b} trials",
                    flush=True,
                )
                for w in range(cfg.warmup):
                    if not cfg.mock:
                        t_dm, d_dm = compute_distance_matrix(
                            sequences, model=cfg.distance_model, kernel=cfg.dm_kernel
                        )
                        run_reference_baseline(t_dm, d_dm, algorithm=algo)

                for trial_idx in range(n_b):
                    completed_trials += 1
                    order_idx = trial_order_counter
                    trial_order_counter += 1
                    seed = cfg.base_seed + trial_idx
                    try:
                        if cfg.mock:
                            m = _mock_execute_trial(
                                "reference_baseline", "serial", algo, "none", 1, "none", "serial",
                                cfg.dm_kernel, seed, n_taxa, cfg.blas_threads,
                                has_ref_tree=ref_tree is not None,
                                trial_order_index=order_idx,
                            )
                            record = {
                                "dataset": prefix,
                                "dataset_type": ds_type,
                                "n_taxa": n_taxa,
                                "seq_length": seq_length,
                                "mode": "reference_baseline",
                                "reconstruction_algorithm": algo,
                                "partition_strategy": "none",
                                "partition_count": 1,
                                "trial_index": trial_idx,
                                "seed": seed,
                                "distance_model": cfg.distance_model,
                                "speedup_vs_baseline": None,
                                "speedup_with_spawn": None,
                                **m,
                            }
                        else:
                            t0 = time.perf_counter()
                            dm_taxa, dm_mat = compute_distance_matrix(
                                sequences, model=cfg.distance_model, kernel=cfg.dm_kernel
                            )
                            t1 = time.perf_counter()
                            ref_nwk, ref_timings = run_reference_baseline(
                                dm_taxa, dm_mat, algorithm=algo
                            )
                            dm_sec = t1 - t0
                            wall_t = dm_sec + ref_timings["total_sec"]
                            ref_parsed = from_newick(ref_nwk)

                            rf_raw, rf_norm = (None, None)
                            if algo in baseline_trees:
                                rf_raw, rf_norm, _ = robinson_foulds(baseline_trees[algo], ref_parsed)
                            rf_nj = robinson_foulds(nj_base_tree, ref_parsed)[1] if nj_base_tree else None
                            rf_bme = robinson_foulds(bme_base_tree, ref_parsed)[1] if bme_base_tree else None
                            rf_ref_val, dropped_tips = (None, None)
                            if ref_tree is not None:
                                _, rf_ref_val, dropped_tips = robinson_foulds(ref_tree, ref_parsed)

                            record = {
                                "dataset": prefix,
                                "dataset_type": ds_type,
                                "n_taxa": n_taxa,
                                "seq_length": seq_length,
                                "mode": "reference_baseline",
                                "execution_mode": "serial",
                                "reconstruction_algorithm": algo,
                                "partition_strategy": "none",
                                "partition_count": 1,
                                "effective_k": 1,
                                "idle_workers": 0,
                                "trial_index": trial_idx,
                                "trial_order_index": order_idx,
                                "seed": seed,
                                "distance_model": cfg.distance_model,
                                "status": "SUCCESS",
                                "error_message": "",
                                "global_dm_sec": round(dm_sec, 6),
                                "partition_slice_sec": 0.0,
                                "partition_sec": 0.0,
                                "workers_wall_sec": round(ref_timings["total_sec"], 6),
                                "max_worker_sec": round(ref_timings["total_sec"], 6),
                                "merge_sec": 0.0,
                                "wall_clock_seconds": round(wall_t, 6),
                                "speedup_vs_baseline": None,
                                "robinson_foulds_raw": rf_raw,
                                "robinson_foulds_distance": (
                                    round(rf_norm, 6) if rf_norm is not None else None
                                ),
                                "robinson_foulds_reference": (
                                    round(rf_ref_val, 6) if rf_ref_val is not None else None
                                ),
                                "rf_to_nj_baseline": round(rf_nj, 6) if rf_nj is not None else None,
                                "rf_to_bme_baseline": round(rf_bme, 6) if rf_bme is not None else None,
                                "time_vs_nj_baseline_ratio": (
                                    round(wall_t / nj_base_med, 6) if nj_base_med else None
                                ),
                                "n_tips_output": ref_parsed.n_tips,
                                "output_tree_path": "",
                                "spawn_ready_sec": 0.0,
                                "wall_clock_with_spawn_sec": round(wall_t, 6),
                                "speedup_with_spawn": None,
                                "dm_parallel_sec": 0.0,
                                "tree_dispatch_sec": round(ref_timings["total_sec"], 6),
                                "tree_compute_sec": round(ref_timings["tree_compute_sec"], 6),
                                "worker_build_sum_sec": round(ref_timings["tree_compute_sec"], 6),
                                "worker_build_max_sec": round(ref_timings["tree_compute_sec"], 6),
                                "load_imbalance": 1.0,
                                "parallel_efficiency": 1.0,
                                "tree_serialize_sec": round(ref_timings["tree_serialize_sec"], 6),
                                "tree_parse_sec": 0.0,
                                "merge_core_sec": 0.0,
                                "bytes_sent": 0,
                                "bytes_received": 0,
                                "merge_method": "none",
                                "dm_mode": "serial",
                                "dm_kernel": cfg.dm_kernel,
                                "cluster_sizes": json.dumps([n_taxa]),
                                "cluster_sizes_premerge": json.dumps([n_taxa]),
                                "cluster_size_min": n_taxa,
                                "cluster_size_max": n_taxa,
                                "size_imbalance": 1.0,
                                "n_clusters_merged_by_min_size": 0,
                                "largest_cluster_fraction": 1.0,
                                "partition_oracle": False,
                                "n_unique_sequences": n_unique,
                                "n_duplicate_sequences": n_dups,
                                "cpu_count": cpu_cnt,
                                "blas_threads": cfg.blas_threads,
                                "oversubscribed": False,
                                "oversubscribed_physical": False,
                                "bme_nni_passes": None,
                                "bme_nni_swaps": None,
                                "bme_converged": None,
                                "bme_nni_pass_cap": None,
                                "njmerge_proposals_examined": 0,
                                "njmerge_rule1_rejections": 0,
                                "njmerge_rule2_rejections": 0,
                                "njmerge_compat_checks": 0,
                                "rf_reference_dropped_tips": dropped_tips,
                            }
                    except Exception as exc:
                        record = _error_record(
                            prefix, ds_type, n_taxa, seq_length, "reference_baseline", "serial",
                            algo, "none", 1, trial_idx, order_idx, seed, cfg, "ERROR", str(exc)
                        )
                    all_records.append(record)

    write_trial_outputs(all_records, cfg.output_csv, cfg.output_jsonl)
    summaries = aggregate_and_check_stability(
        records=all_records,
        time_iqr_threshold=cfg.time_iqr_threshold,
        rf_iqr_threshold=cfg.rf_iqr_threshold,
    )
    write_summary_outputs(summaries, cfg.summary_csv, cfg.summary_json)

    if observed_worker_thread_info:
        meta_path = write_run_metadata(cfg, worker_thread_info=observed_worker_thread_info)

    print_summary_report(summaries, cfg.time_iqr_threshold, cfg.rf_iqr_threshold)
    print(
        f"\n[SAVED] Per-trial logs -> '{cfg.output_csv}' & '{cfg.output_jsonl}'\n"
        f"[SAVED] Summary stats  -> '{cfg.summary_csv}' & '{cfg.summary_json}'\n"
        f"[SAVED] Run metadata   -> '{meta_path}'"
    )

    # R1: Fail loudly if any BME trial did not converge unless --allow-unconverged is passed
    if unconverged_rows and not cfg.allow_unconverged:
        raise RuntimeError(
            f"{len(unconverged_rows)} BME trial(s) hit bme_nni_pass_cap without converging "
            f"(bme_converged=False). Increase --bme-max-nni-passes or pass --allow-unconverged."
        )

    return summaries


# =====================================================================
# 6. CLI INTERFACE
# =====================================================================

def parse_reference_trees(
    ref_mappings: Optional[List[str]],
    legacy_single: Optional[str],
    dataset_names: List[str],
) -> Dict[str, str]:
    out: Dict[str, str] = {}
    if legacy_single:
        for name in dataset_names:
            out[name] = legacy_single
    if ref_mappings:
        for item in ref_mappings:
            if "=" not in item:
                raise ValueError(
                    f"Invalid --reference-trees entry '{item}'. Expected: dataset_name=path/to/tree.nwk"
                )
            ds_name, path = item.split("=", 1)
            out[ds_name.strip()] = path.strip()
    return out


def parse_args() -> ExperimentConfig:
    parser = argparse.ArgumentParser(
        description=(
            "Distributed Phylogenetic Inference Trial Repeat Protocol Runner "
            "(Round 2: Interleaved Trials, Speedup Decomposition, Failure-Aware Stats)"
        )
    )
    parser.add_argument("--datasets", nargs="+", default=["h3n2_qc.fasta"])
    parser.add_argument("--dataset-type", choices=["synthetic", "real_h3n2"], default=None)
    parser.add_argument("--algorithms", nargs="+", choices=["NJ", "BME"], default=["NJ", "BME"])
    parser.add_argument(
        "--strategies",
        nargs="+",
        choices=["random", "agglomerative", "pivot", "nj-centroid"],
        default=["random", "agglomerative"],
    )
    parser.add_argument("--k-values", type=int, nargs="+", default=[2, 4, 8])
    parser.add_argument("--merges", nargs="+", choices=["njmerge", "graft"], default=["njmerge"])
    parser.add_argument("--dm-modes", nargs="+", choices=["parallel", "serial"], default=["parallel"])
    parser.add_argument(
        "--execution",
        nargs="+",
        choices=["parallel", "serial-subsets"],
        default=["parallel"],
        help="Execution mode(s): parallel (ZeroMQ workers) and/or serial-subsets (R6).",
    )
    parser.add_argument("--dm-kernel", choices=["matmul", "naive"], default="matmul")
    parser.add_argument("--min-cluster-size", type=int, default=3)
    parser.add_argument("--blas-threads", type=int, default=1)
    parser.add_argument("--bme-max-nni-passes", type=int, default=None)
    parser.add_argument(
        "--allow-unconverged",
        action="store_true",
        help="Allow BME runs that hit --bme-max-nni-passes without converging (R1).",
    )
    parser.add_argument(
        "--interleave-trials",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Run trials round-robin across baselines and distributed cells (default: ON, R2).",
    )
    parser.add_argument("--base-seed", type=int, default=42)
    parser.add_argument("--random-trials", type=int, default=10)
    parser.add_argument("--ahc-trials", type=int, default=5)
    parser.add_argument("--baseline-trials", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--model", default="jc69", choices=["jc69", "p-distance"])
    parser.add_argument("--reference-trees", nargs="*", default=None)
    parser.add_argument("--reference-tree", default=None)
    parser.add_argument("--include-reference-baselines", action="store_true")
    parser.add_argument("--time-iqr-threshold", type=float, default=0.25)
    parser.add_argument("--rf-iqr-threshold", type=float, default=0.05)
    parser.add_argument("--base-port", type=int, default=5565)
    parser.add_argument("--output-csv", default="experiment_results.csv")
    parser.add_argument("--output-jsonl", default="experiment_results.jsonl")
    parser.add_argument("--summary-csv", default="experiment_summary.csv")
    parser.add_argument("--summary-json", default="experiment_summary.json")
    parser.add_argument("--metadata-json", default=None)
    parser.add_argument("--trees-dir", default="experiment_trees")
    parser.add_argument("--max-taxa", type=int, default=2000)
    parser.add_argument("--allow-large", action="store_true")
    parser.add_argument("--calibrate", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--mock", action="store_true")
    parser.add_argument("--allow-overwrite", action="store_true")

    args = parser.parse_args()
    datasets = [
        (
            path,
            os.path.splitext(os.path.basename(path))[0],
            infer_dataset_type(path, args.dataset_type),
        )
        for path in args.datasets
    ]
    ref_map = parse_reference_trees(
        args.reference_trees, args.reference_tree, [d[1] for d in datasets]
    )

    return ExperimentConfig(
        datasets=datasets,
        algorithms=args.algorithms,
        strategies=args.strategies,
        k_values=args.k_values,
        merges=args.merges,
        dm_modes=args.dm_modes,
        executions=args.execution,
        dm_kernel=args.dm_kernel,
        min_cluster_size=args.min_cluster_size,
        blas_threads=args.blas_threads,
        bme_max_nni_passes=args.bme_max_nni_passes,
        allow_unconverged=args.allow_unconverged,
        interleave_trials=args.interleave_trials,
        base_seed=args.base_seed,
        random_trials=args.random_trials,
        ahc_trials=args.ahc_trials,
        baseline_trials=args.baseline_trials,
        warmup=args.warmup,
        distance_model=args.model,
        reference_trees=ref_map,
        include_reference_baselines=args.include_reference_baselines,
        time_iqr_threshold=args.time_iqr_threshold,
        rf_iqr_threshold=args.rf_iqr_threshold,
        base_port=args.base_port,
        output_csv=args.output_csv,
        output_jsonl=args.output_jsonl,
        summary_csv=args.summary_csv,
        summary_json=args.summary_json,
        metadata_json=args.metadata_json,
        trees_dir=args.trees_dir,
        max_taxa=args.max_taxa,
        allow_large=args.allow_large,
        calibrate=args.calibrate,
        dry_run=args.dry_run,
        mock=args.mock,
        allow_overwrite=args.allow_overwrite,
    )


if __name__ == "__main__":
    config = parse_args()
    t0 = time.perf_counter()
    run_protocol(config)
    print(f"[TOTAL SCRIPT WALL TIME] {time.perf_counter() - t0:.2f}s")
