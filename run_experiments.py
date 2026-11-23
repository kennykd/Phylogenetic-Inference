import argparse
import csv
import json
import os
import time
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from skbio import TreeNode
from skbio.tree import rf_dists

from coordinator import run_distributed_pipeline
from reconstruction import (
    align_fasta_with_mafft,
    reconstruct_tree_from_sequences,
)


# =====================================================================
# 1. CONFIGURATION & SCHEMA DEFINITIONS
# =====================================================================

TRIAL_CSV_FIELDS = [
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
]

SUMMARY_CSV_FIELDS = [
    "dataset",
    "dataset_type",
    "mode",
    "reconstruction_algorithm",
    "partition_strategy",
    "partition_count",
    "n_trials_total",
    "n_trials_success",
    "n_trials_error",
    "time_mean_sec",
    "time_std_sec",
    "time_median_sec",
    "time_iqr_sec",
    "rf_mean",
    "rf_std",
    "rf_median",
    "rf_iqr",
    "rf_ref_mean",
    "rf_ref_median",
    "speedup_median",
    "time_unstable",
    "rf_unstable",
    "needs_more_trials",
    "stability_flag",
]


@dataclass(frozen=True)
class ExperimentConfig:
    datasets: List[Tuple[str, str, str]]  # (fasta_path, dataset_name, dataset_type)
    algorithms: List[str]
    strategies: List[str]
    k_values: List[int]
    base_seed: int = 42
    random_trials: int = 10
    ahc_trials: int = 5
    baseline_trials: int = 5
    warmup: int = 1
    distance_model: str = "jc69"
    reference_tree_path: Optional[str] = None
    time_iqr_threshold: float = 0.25
    rf_iqr_threshold: float = 0.05
    base_port: int = 5565
    output_csv: str = "experiment_results.csv"
    output_jsonl: str = "experiment_results.jsonl"
    summary_csv: str = "experiment_summary.csv"
    summary_json: str = "experiment_summary.json"
    trees_dir: str = "experiment_trees"
    dry_run: bool = False
    mock: bool = False


# =====================================================================
# 2. METRIC, AGGREGATION & STABILITY HELPERS
# =====================================================================

def infer_dataset_type(fasta_path: str, explicit_type: Optional[str] = None) -> str:
    """Classifies a dataset as 'synthetic' or 'real_h3n2'."""
    if explicit_type:
        return explicit_type
    name = os.path.basename(fasta_path).lower()
    if any(tok in name for tok in ("synth", "sim", "dendropy", "seqgen")):
        return "synthetic"
    return "real_h3n2"


def trials_for_strategy(strategy: str, cfg: ExperimentConfig) -> int:
    """Returns configured measured trial count for a partitioning strategy."""
    s = strategy.lower()
    if s == "none":
        return cfg.baseline_trials
    if s == "random":
        return cfg.random_trials
    return cfg.ahc_trials


def compute_rf_metrics(
    ref_tree: TreeNode, candidate_tree: TreeNode
) -> Tuple[float, float]:
    """Returns (raw_rf, normalized_rf) between two unrooted trees."""
    raw_rf = float(rf_dists([ref_tree, candidate_tree], proportion=False)[0, 1])
    norm_rf = float(rf_dists([ref_tree, candidate_tree], proportion=True)[0, 1])
    return raw_rf, norm_rf


def compute_spread_stats(values: List[float]) -> Dict[str, Optional[float]]:
    """Computes mean, sample std, median, and IQR (Q3 - Q1) for a list of floats."""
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
    """
    Flags configurations where wall-clock IQR or Robinson-Foulds IQR exceeds
    configurable thresholds so unstable cells can receive additional trials.
    """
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
    Groups per-trial records by configuration, computes mean/std and median/IQR
    for wall-clock time and Robinson-Foulds distance, and attaches stability flags.
    """
    grouped: Dict[Tuple[Any, ...], List[Dict[str, Any]]] = defaultdict(list)
    for rec in records:
        key = (
            rec["dataset"],
            rec["dataset_type"],
            rec["mode"],
            rec["reconstruction_algorithm"],
            rec["partition_strategy"],
            int(rec["partition_count"]),
        )
        grouped[key].append(rec)

    summaries: List[Dict[str, Any]] = []
    for key, group in grouped.items():
        dataset, dataset_type, mode, algo, strategy, k = key
        ok_runs = [r for r in group if r["status"] == "SUCCESS"]
        err_runs = [r for r in group if r["status"] != "SUCCESS"]

        times = [float(r["wall_clock_seconds"]) for r in ok_runs if r["wall_clock_seconds"] is not None]
        rfs = [float(r["robinson_foulds_distance"]) for r in ok_runs if r["robinson_foulds_distance"] is not None]
        rf_refs = [float(r["robinson_foulds_reference"]) for r in ok_runs if r["robinson_foulds_reference"] is not None]
        speedups = [float(r["speedup_vs_baseline"]) for r in ok_runs if r["speedup_vs_baseline"] is not None]

        t_stats = compute_spread_stats(times)
        rf_stats = compute_spread_stats(rfs)
        ref_stats = compute_spread_stats(rf_refs)
        sp_stats = compute_spread_stats(speedups)

        time_unstable, rf_unstable, needs_more, flag = evaluate_stability(
            time_iqr=t_stats["iqr"],
            rf_iqr=rf_stats["iqr"],
            time_iqr_threshold=time_iqr_threshold,
            rf_iqr_threshold=rf_iqr_threshold,
        )

        summaries.append(
            {
                "dataset": dataset,
                "dataset_type": dataset_type,
                "mode": mode,
                "reconstruction_algorithm": algo,
                "partition_strategy": strategy,
                "partition_count": k,
                "n_trials_total": len(group),
                "n_trials_success": len(ok_runs),
                "n_trials_error": len(err_runs),
                "time_mean_sec": t_stats["mean"],
                "time_std_sec": t_stats["std"],
                "time_median_sec": t_stats["median"],
                "time_iqr_sec": t_stats["iqr"],
                "rf_mean": rf_stats["mean"],
                "rf_std": rf_stats["std"],
                "rf_median": rf_stats["median"],
                "rf_iqr": rf_stats["iqr"],
                "rf_ref_mean": ref_stats["mean"],
                "rf_ref_median": ref_stats["median"],
                "speedup_median": sp_stats["median"],
                "time_unstable": time_unstable,
                "rf_unstable": rf_unstable,
                "needs_more_trials": needs_more,
                "stability_flag": flag,
            }
        )

    return summaries


# =====================================================================
# 3. MOCK EXECUTION ENGINE (FOR FAST PROTOCOL TESTING)
# =====================================================================

def _mock_execute_trial(
    mode: str,
    algorithm: str,
    strategy: str,
    k: int,
    seed: int,
    n_taxa: int,
    has_ref_tree: bool,
) -> Dict[str, Any]:
    """Generates realistic synthetic timings & RF metrics for --mock verification."""
    rng = np.random.default_rng(seed + k * 997 + (13 if algorithm == "FastME" else 7))

    base_dm = 1.65 + rng.normal(0.0, 0.04)
    if mode == "baseline":
        tree_t = (0.14 if algorithm == "NJ" else 0.19) + rng.normal(0.0, 0.01)
        total_t = max(0.05, base_dm + tree_t)
        return {
            "global_dm_sec": max(0.01, base_dm),
            "partition_slice_sec": 0.0,
            "workers_wall_sec": max(0.01, tree_t),
            "max_worker_sec": max(0.01, tree_t),
            "merge_sec": 0.0,
            "wall_clock_seconds": total_t,
            "robinson_foulds_raw": 0.0,
            "robinson_foulds_distance": 0.0,
            "robinson_foulds_reference": 0.08 if has_ref_tree else None,
            "n_tips_output": n_taxa,
            "output_tree_path": "MOCK_TREE",
        }

    part_t = 0.004 if strategy == "random" else 0.013
    worker_t = max(0.05, 0.12 + 0.05 * k + rng.normal(0.0, 0.02))
    merge_t = max(0.01, 0.03 * k + rng.normal(0.0, 0.01))
    total_t = max(0.05, base_dm + part_t + worker_t + merge_t)

    if strategy == "random":
        base_rf = min(0.99, 0.75 + 0.03 * k)
        rf_norm = float(np.clip(base_rf + rng.normal(0.0, 0.045), 0.0, 1.0))
    else:
        # Deterministic topology -> zero RF spread across trials
        rf_norm = float(np.clip((0.06 if algorithm == "FastME" else 0.13) + 0.025 * k, 0.0, 1.0))

    max_splits = max(1, 2 * (n_taxa - 3))
    rf_raw = round(rf_norm * max_splits, 1)
    rf_ref = float(np.clip(rf_norm + 0.05, 0.0, 1.0)) if has_ref_tree else None

    return {
        "global_dm_sec": max(0.01, base_dm),
        "partition_slice_sec": part_t,
        "workers_wall_sec": worker_t,
        "max_worker_sec": worker_t * 0.95,
        "merge_sec": merge_t,
        "wall_clock_seconds": total_t,
        "robinson_foulds_raw": rf_raw,
        "robinson_foulds_distance": rf_norm,
        "robinson_foulds_reference": rf_ref,
        "n_tips_output": n_taxa,
        "output_tree_path": "MOCK_TREE",
    }


# =====================================================================
# 4. TRIAL LOGGERS & SUMMARY WRITERS
# =====================================================================

class DualTrialLogger:
    """Streams every measured trial record immediately to both CSV and JSONL."""

    def __init__(self, csv_path: str, jsonl_path: str):
        self.csv_path = csv_path
        self.jsonl_path = jsonl_path
        self._csv_f = None
        self._jsonl_f = None
        self._writer = None
        self.records: List[Dict[str, Any]] = []

    def __enter__(self) -> "DualTrialLogger":
        self._csv_f = open(self.csv_path, "w", newline="")
        self._jsonl_f = open(self.jsonl_path, "w")
        self._writer = csv.DictWriter(self._csv_f, fieldnames=TRIAL_CSV_FIELDS)
        self._writer.writeheader()
        self._csv_f.flush()
        return self

    def log(self, record: Dict[str, Any]) -> None:
        self.records.append(record)
        csv_row = {
            k: ("" if record.get(k) is None else record.get(k))
            for k in TRIAL_CSV_FIELDS
        }
        self._writer.writerow(csv_row)
        self._csv_f.flush()
        self._jsonl_f.write(json.dumps(record) + "\n")
        self._jsonl_f.flush()

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        if self._csv_f:
            self._csv_f.close()
        if self._jsonl_f:
            self._jsonl_f.close()


def write_summary_outputs(
    summaries: List[Dict[str, Any]], summary_csv: str, summary_json: str
) -> None:
    """Writes aggregated mean/std, median/IQR, and stability flags to CSV & JSON."""
    with open(summary_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=SUMMARY_CSV_FIELDS)
        writer.writeheader()
        for row in summaries:
            writer.writerow(
                {k: ("" if row.get(k) is None else row.get(k)) for k in SUMMARY_CSV_FIELDS}
            )

    with open(summary_json, "w") as f:
        json.dump(summaries, f, indent=2)


def print_summary_report(
    summaries: List[Dict[str, Any]],
    time_iqr_threshold: float,
    rf_iqr_threshold: float,
) -> None:
    """Prints a readable console table of aggregated metrics and stability flags."""
    print(f"\n{'=' * 105}")
    print("AGGREGATED EXPERIMENT SUMMARY (Mean ± Std | Median [IQR]) & STABILITY CHECK")
    print(
        f"Thresholds -> Wall-Clock IQR > {time_iqr_threshold:.3f}s | "
        f"Robinson-Foulds IQR > {rf_iqr_threshold:.4f}"
    )
    print(f"{'=' * 105}")
    header = (
        f"{'Dataset':<14} {'Algo':<6} {'Strategy':<13} {'k':>2} {'N':>3} | "
        f"{'Time Mean±Std (s)':<19} {'Time Med[IQR] (s)':<19} | "
        f"{'RF Mean±Std':<15} {'RF Med[IQR]':<15} | {'Stability'}"
    )
    print(header)
    print("-" * len(header))

    flagged: List[Dict[str, Any]] = []
    for s in summaries:
        if s["n_trials_success"] > 0:
            t_ms = f"{s['time_mean_sec']:.3f}±{s['time_std_sec']:.3f}"
            t_mi = f"{s['time_median_sec']:.3f}[{s['time_iqr_sec']:.3f}]"
            rf_ms = (
                f"{s['rf_mean']:.4f}±{s['rf_std']:.4f}"
                if s["rf_mean"] is not None
                else "N/A"
            )
            rf_mi = (
                f"{s['rf_median']:.4f}[{s['rf_iqr']:.4f}]"
                if s["rf_median"] is not None
                else "N/A"
            )
        else:
            t_ms = t_mi = rf_ms = rf_mi = "ERROR"

        print(
            f"{s['dataset']:<14} {s['reconstruction_algorithm']:<6} "
            f"{s['partition_strategy']:<13} {s['partition_count']:>2} "
            f"{s['n_trials_success']:>3} | "
            f"{t_ms:<19} {t_mi:<19} | {rf_ms:<15} {rf_mi:<15} | {s['stability_flag']}"
        )
        if s["needs_more_trials"]:
            flagged.append(s)

    print(f"\n[STABILITY CHECK] {len(flagged)}/{len(summaries)} configuration(s) flagged for extra trials.")
    for s in flagged:
        print(
            f"  -> NEEDS EXTRA TRIALS: dataset={s['dataset']}, algo={s['reconstruction_algorithm']}, "
            f"strategy={s['partition_strategy']}, k={s['partition_count']} "
            f"(time_iqr={s['time_iqr_sec']:.4f}s, rf_iqr={s['rf_iqr']:.4f}) -> {s['stability_flag']}"
        )


# =====================================================================
# 5. MAIN TRIAL REPEAT PROTOCOL ORCHESTRATOR
# =====================================================================

def run_protocol(cfg: ExperimentConfig) -> List[Dict[str, Any]]:
    """
    Executes the full trial repeat protocol:
      1. Optional --dry-run schedule preview
      2. Unlogged warm-up iteration(s) per configuration
      3. Deterministic seeded trials (10 for random, 5 for AHC/deterministic)
      4. Dual per-trial logging to CSV and JSONL
      5. Grouped aggregation (mean/std & median/IQR) + stability flagging
    """
    if cfg.dry_run:
        print("[DRY-RUN] Planned Trial Repeat Protocol Schedule:")
        total_warmups = 0
        total_measured = 0
        for fasta_path, prefix, ds_type in cfg.datasets:
            print(f"\n  Dataset: {prefix} ({fasta_path}, type={ds_type})")
            for algo in cfg.algorithms:
                n_b = trials_for_strategy("none", cfg)
                seeds_b = [cfg.base_seed + i for i in range(n_b)]
                total_warmups += cfg.warmup
                total_measured += n_b
                print(
                    f"    [BASELINE]    algo={algo:<6} strategy=none          k=1 | "
                    f"warmup={cfg.warmup} | trials={n_b:<2} | seeds={seeds_b[:3]}..{seeds_b[-1]}"
                )
            for algo in cfg.algorithms:
                for strategy in cfg.strategies:
                    n_t = trials_for_strategy(strategy, cfg)
                    seeds = [cfg.base_seed + i for i in range(n_t)]
                    for k in cfg.k_values:
                        total_warmups += cfg.warmup
                        total_measured += n_t
                        print(
                            f"    [DISTRIBUTED] algo={algo:<6} strategy={strategy:<13} k={k} | "
                            f"warmup={cfg.warmup} | trials={n_t:<2} | seeds={seeds[:3]}..{seeds[-1]}"
                        )
        print(
            f"\n[DRY-RUN SUMMARY] Total unlogged warm-ups: {total_warmups} | "
            f"Total measured trials: {total_measured} | "
            f"Outputs: {cfg.output_csv}, {cfg.output_jsonl}, {cfg.summary_csv}, {cfg.summary_json}"
        )
        return []

    os.makedirs(cfg.trees_dir, exist_ok=True)
    ref_tree: Optional[TreeNode] = None
    if cfg.reference_tree_path and os.path.exists(cfg.reference_tree_path):
        ref_tree = TreeNode.read(cfg.reference_tree_path)
        print(f"[INFO] Loaded external reference tree: {cfg.reference_tree_path}")

    port_counter = cfg.base_port

    with DualTrialLogger(cfg.output_csv, cfg.output_jsonl) as logger:
        for fasta_path, prefix, ds_type in cfg.datasets:
            if not cfg.mock and not os.path.exists(fasta_path):
                print(f"[WARNING] Dataset not found, skipping: {fasta_path}")
                continue

            print(f"\n{'=' * 76}")
            print(
                f"[DATASET] {prefix} ({fasta_path}) | type={ds_type} | "
                f"mock={cfg.mock} | warmup={cfg.warmup}"
            )
            print(f"{'=' * 76}")

            if cfg.mock:
                sequences = {}
                n_taxa = 431 if "qc" in prefix else 500
                seq_length = 1750
            else:
                aligned_fasta = f"{prefix}_aligned.fasta"
                sequences = align_fasta_with_mafft(fasta_path, aligned_fasta)
                n_taxa = len(sequences)
                seq_length = len(next(iter(sequences.values())))
                print(f"[INFO] Aligned dataset ready: {n_taxa} taxa x {seq_length} bp.")

            baseline_trees: Dict[str, TreeNode] = {}
            baseline_median_time: Dict[str, float] = {}

            # ---------------------------------------------------------
            # A. Single-Machine Baselines (k = 1) with Warm-up + Repeats
            # ---------------------------------------------------------
            for algo in cfg.algorithms:
                n_b_trials = trials_for_strategy("none", cfg)
                print(
                    f"\n  [BASELINE] {prefix} | algo={algo} | "
                    f"warmup={cfg.warmup} + {n_b_trials} measured trials"
                )

                # Unlogged warm-up iteration(s)
                for w in range(cfg.warmup):
                    if not cfg.mock:
                        reconstruct_tree_from_sequences(
                            sequences=sequences,
                            algorithm=algo,
                            distance_model=cfg.distance_model,
                        )
                    print(f"    (warm-up {w + 1}/{cfg.warmup} completed - unlogged)")

                base_run_times: List[float] = []
                for trial_idx in range(n_b_trials):
                    seed = cfg.base_seed + trial_idx
                    out_tree_path = os.path.join(
                        cfg.trees_dir, f"{prefix}_baseline_{algo.lower()}_t{trial_idx}.nwk"
                    )
                    try:
                        if cfg.mock:
                            m = _mock_execute_trial(
                                mode="baseline",
                                algorithm=algo,
                                strategy="none",
                                k=1,
                                seed=seed,
                                n_taxa=n_taxa,
                                has_ref_tree=ref_tree is not None,
                            )
                            base_run_times.append(m["wall_clock_seconds"])
                            record = {
                                "dataset": prefix,
                                "dataset_type": ds_type,
                                "n_taxa": n_taxa,
                                "seq_length": seq_length,
                                "mode": "baseline",
                                "reconstruction_algorithm": algo,
                                "partition_strategy": "none",
                                "partition_count": 1,
                                "trial_index": trial_idx,
                                "seed": seed,
                                "distance_model": cfg.distance_model,
                                "status": "SUCCESS",
                                "error_message": "",
                                "speedup_vs_baseline": 1.0,
                                **m,
                            }
                        else:
                            nwk, timings = reconstruct_tree_from_sequences(
                                sequences=sequences,
                                algorithm=algo,
                                distance_model=cfg.distance_model,
                            )
                            if trial_idx == 0:
                                with open(out_tree_path, "w") as tf:
                                    tf.write(nwk + "\n")
                                baseline_trees[algo] = TreeNode.read([nwk])
                            tree_obj = baseline_trees[algo]
                            rf_ref_val = (
                                compute_rf_metrics(ref_tree, tree_obj)[1]
                                if ref_tree is not None
                                else None
                            )
                            wall_t = timings["total_worker_sec"]
                            base_run_times.append(wall_t)
                            record = {
                                "dataset": prefix,
                                "dataset_type": ds_type,
                                "n_taxa": n_taxa,
                                "seq_length": seq_length,
                                "mode": "baseline",
                                "reconstruction_algorithm": algo,
                                "partition_strategy": "none",
                                "partition_count": 1,
                                "trial_index": trial_idx,
                                "seed": seed,
                                "distance_model": cfg.distance_model,
                                "status": "SUCCESS",
                                "error_message": "",
                                "global_dm_sec": round(timings["dm_time_sec"], 6),
                                "partition_slice_sec": 0.0,
                                "workers_wall_sec": round(timings["tree_time_sec"], 6),
                                "max_worker_sec": round(timings["tree_time_sec"], 6),
                                "merge_sec": 0.0,
                                "wall_clock_seconds": round(wall_t, 6),
                                "speedup_vs_baseline": 1.0,
                                "robinson_foulds_raw": 0.0,
                                "robinson_foulds_distance": 0.0,
                                "robinson_foulds_reference": (
                                    round(rf_ref_val, 6) if rf_ref_val is not None else None
                                ),
                                "n_tips_output": tree_obj.count(tips=True),
                                "output_tree_path": out_tree_path if trial_idx == 0 else "",
                            }
                    except Exception as exc:
                        record = _error_record(
                            prefix, ds_type, n_taxa, seq_length, "baseline",
                            algo, "none", 1, trial_idx, seed, cfg.distance_model, str(exc)
                        )
                    logger.log(record)

                if base_run_times:
                    baseline_median_time[algo] = float(np.median(base_run_times))
                    print(
                        f"    -> Baseline {algo} median time: {baseline_median_time[algo]:.4f}s "
                        f"({len(base_run_times)}/{n_b_trials} OK)"
                    )

            # ---------------------------------------------------------
            # B. Distributed ZeroMQ Grid Sweeps with Warm-up + Repeats
            # ---------------------------------------------------------
            for algo in cfg.algorithms:
                for strategy in cfg.strategies:
                    n_trials = trials_for_strategy(strategy, cfg)
                    for k in cfg.k_values:
                        print(
                            f"\n  [DISTRIBUTED] {prefix} | algo={algo} | "
                            f"strategy={strategy} | k={k} | "
                            f"warmup={cfg.warmup} + {n_trials} measured trials"
                        )

                        # 1. Unlogged warm-up iteration(s)
                        for w in range(cfg.warmup):
                            warmup_port = port_counter
                            port_counter += 1
                            if not cfg.mock:
                                try:
                                    run_distributed_pipeline(
                                        fasta_path=fasta_path,
                                        output_prefix=prefix,
                                        k_partitions=k,
                                        algorithm=algo,
                                        distance_model=cfg.distance_model,
                                        strategy=strategy,
                                        seed=cfg.base_seed - 1 - w,
                                        port=warmup_port,
                                        prealigned_sequences=sequences,
                                    )
                                except Exception as exc:
                                    print(f"    (warm-up {w + 1}/{cfg.warmup} warning: {exc})")
                            print(f"    (warm-up {w + 1}/{cfg.warmup} completed - unlogged)")

                        # 2. Measured trials with deterministic per-trial seed
                        for trial_idx in range(n_trials):
                            seed = cfg.base_seed + trial_idx
                            port = port_counter
                            port_counter += 1
                            out_tree_path = os.path.join(
                                cfg.trees_dir,
                                f"{prefix}_{algo.lower()}_{strategy}_k{k}_t{trial_idx}_s{seed}.nwk",
                            )
                            try:
                                if cfg.mock:
                                    m = _mock_execute_trial(
                                        mode="distributed",
                                        algorithm=algo,
                                        strategy=strategy,
                                        k=k,
                                        seed=seed,
                                        n_taxa=n_taxa,
                                        has_ref_tree=ref_tree is not None,
                                    )
                                    base_t = baseline_median_time.get(algo)
                                    speedup = (
                                        base_t / m["wall_clock_seconds"]
                                        if (base_t and m["wall_clock_seconds"] > 0)
                                        else None
                                    )
                                    record = {
                                        "dataset": prefix,
                                        "dataset_type": ds_type,
                                        "n_taxa": n_taxa,
                                        "seq_length": seq_length,
                                        "mode": "distributed",
                                        "reconstruction_algorithm": algo,
                                        "partition_strategy": strategy,
                                        "partition_count": k,
                                        "trial_index": trial_idx,
                                        "seed": seed,
                                        "distance_model": cfg.distance_model,
                                        "status": "SUCCESS",
                                        "error_message": "",
                                        "speedup_vs_baseline": (
                                            round(speedup, 4) if speedup is not None else None
                                        ),
                                        **{
                                            rk: (round(rv, 6) if isinstance(rv, float) else rv)
                                            for rk, rv in m.items()
                                        },
                                    }
                                else:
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
                                    )
                                    with open(out_tree_path, "w") as tf:
                                        tf.write(dist_nwk + "\n")

                                    dist_tree = TreeNode.read([dist_nwk])
                                    n_tips = dist_tree.count(tips=True)
                                    wall_t = metrics["total_distributed_sec"]
                                    base_t = baseline_median_time.get(algo)
                                    speedup = (
                                        base_t / wall_t if (base_t and wall_t > 0) else None
                                    )

                                    if algo in baseline_trees:
                                        rf_raw, rf_norm = compute_rf_metrics(
                                            baseline_trees[algo], dist_tree
                                        )
                                    else:
                                        rf_raw, rf_norm = None, None

                                    rf_ref_val = (
                                        compute_rf_metrics(ref_tree, dist_tree)[1]
                                        if ref_tree is not None
                                        else None
                                    )

                                    record = {
                                        "dataset": prefix,
                                        "dataset_type": ds_type,
                                        "n_taxa": n_taxa,
                                        "seq_length": seq_length,
                                        "mode": "distributed",
                                        "reconstruction_algorithm": algo,
                                        "partition_strategy": strategy,
                                        "partition_count": k,
                                        "trial_index": trial_idx,
                                        "seed": seed,
                                        "distance_model": cfg.distance_model,
                                        "status": "SUCCESS",
                                        "error_message": "",
                                        "global_dm_sec": round(metrics["global_dm_sec"], 6),
                                        "partition_slice_sec": round(metrics["partition_sec"], 6),
                                        "workers_wall_sec": round(metrics["parallel_dispatch_sec"], 6),
                                        "max_worker_sec": round(metrics["max_worker_sec"], 6),
                                        "merge_sec": round(metrics["merge_sec"], 6),
                                        "wall_clock_seconds": round(wall_t, 6),
                                        "speedup_vs_baseline": (
                                            round(speedup, 4) if speedup is not None else None
                                        ),
                                        "robinson_foulds_raw": (
                                            round(rf_raw, 1) if rf_raw is not None else None
                                        ),
                                        "robinson_foulds_distance": (
                                            round(rf_norm, 6) if rf_norm is not None else None
                                        ),
                                        "robinson_foulds_reference": (
                                            round(rf_ref_val, 6) if rf_ref_val is not None else None
                                        ),
                                        "n_tips_output": n_tips,
                                        "output_tree_path": out_tree_path,
                                    }
                                print(
                                    f"    [trial {trial_idx + 1}/{n_trials} | seed={seed}] "
                                    f"wall={record['wall_clock_seconds']:.4f}s | "
                                    f"RF={record['robinson_foulds_distance']}"
                                )
                            except Exception as exc:
                                record = _error_record(
                                    prefix, ds_type, n_taxa, seq_length, "distributed",
                                    algo, strategy, k, trial_idx, seed, cfg.distance_model, str(exc)
                                )
                                print(
                                    f"    [trial {trial_idx + 1}/{n_trials} | seed={seed}] "
                                    f"ERROR: {exc}"
                                )
                            logger.log(record)

        summaries = aggregate_and_check_stability(
            records=logger.records,
            time_iqr_threshold=cfg.time_iqr_threshold,
            rf_iqr_threshold=cfg.rf_iqr_threshold,
        )

    write_summary_outputs(summaries, cfg.summary_csv, cfg.summary_json)
    print_summary_report(summaries, cfg.time_iqr_threshold, cfg.rf_iqr_threshold)
    print(
        f"\n[SAVED] Per-trial logs -> '{cfg.output_csv}' & '{cfg.output_jsonl}'\n"
        f"[SAVED] Summary stats  -> '{cfg.summary_csv}' & '{cfg.summary_json}'"
    )
    return summaries


def _error_record(
    dataset: str,
    dataset_type: str,
    n_taxa: int,
    seq_length: int,
    mode: str,
    algo: str,
    strategy: str,
    k: int,
    trial_idx: int,
    seed: int,
    distance_model: str,
    error_message: str,
) -> Dict[str, Any]:
    return {
        "dataset": dataset,
        "dataset_type": dataset_type,
        "n_taxa": n_taxa,
        "seq_length": seq_length,
        "mode": mode,
        "reconstruction_algorithm": algo,
        "partition_strategy": strategy,
        "partition_count": k,
        "trial_index": trial_idx,
        "seed": seed,
        "distance_model": distance_model,
        "status": "ERROR",
        "error_message": error_message,
        "global_dm_sec": None,
        "partition_slice_sec": None,
        "workers_wall_sec": None,
        "max_worker_sec": None,
        "merge_sec": None,
        "wall_clock_seconds": None,
        "speedup_vs_baseline": None,
        "robinson_foulds_raw": None,
        "robinson_foulds_distance": None,
        "robinson_foulds_reference": None,
        "n_tips_output": 0,
        "output_tree_path": "",
    }


# =====================================================================
# 6. CLI INTERFACE
# =====================================================================

def parse_args() -> ExperimentConfig:
    parser = argparse.ArgumentParser(
        description=(
            "Distributed Phylogenetic Inference Trial Repeat Protocol Runner "
            "(Warm-up, Seeded Repeats, CSV+JSONL Logging, Aggregation & Stability Checks)"
        )
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["h3n2_qc.fasta"],
        help="FASTA files to benchmark (default: h3n2_qc.fasta).",
    )
    parser.add_argument(
        "--dataset-type",
        choices=["synthetic", "real_h3n2"],
        default=None,
        help="Override dataset_type label (auto-inferred from filename if omitted).",
    )
    parser.add_argument(
        "--algorithms",
        nargs="+",
        default=["NJ", "FastME"],
        help="Tree reconstruction algorithms (default: NJ FastME).",
    )
    parser.add_argument(
        "--strategies",
        nargs="+",
        default=["random", "agglomerative"],
        help="Partitioning strategies: random, agglomerative, pivot (default: random agglomerative).",
    )
    parser.add_argument(
        "--k-values",
        type=int,
        nargs="+",
        default=[2, 4, 8],
        help="Partition counts k to sweep (default: 2 4 8).",
    )
    parser.add_argument(
        "--base-seed",
        type=int,
        default=42,
        help="Base seed for deterministic per-trial seeding: seed = base_seed + trial_index (default: 42).",
    )
    parser.add_argument(
        "--random-trials",
        type=int,
        default=10,
        help="Number of measured trials per configuration for random partitioning (default: 10).",
    )
    parser.add_argument(
        "--ahc-trials",
        type=int,
        default=5,
        help="Number of measured trials per configuration for AHC/deterministic partitioning (default: 5).",
    )
    parser.add_argument(
        "--baseline-trials",
        type=int,
        default=5,
        help="Number of measured trials per single-machine baseline configuration (default: 5).",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=1,
        help="Number of unlogged warm-up iterations per configuration (default: 1).",
    )
    parser.add_argument(
        "--model",
        default="jc69",
        choices=["jc69", "p-distance"],
        help="Evolutionary distance model (default: jc69).",
    )
    parser.add_argument(
        "--reference-tree",
        default=None,
        help="Optional external reference Newick tree (e.g., synthetic true tree or Nextstrain tree).",
    )
    parser.add_argument(
        "--time-iqr-threshold",
        type=float,
        default=0.25,
        help="Wall-clock IQR threshold (seconds) above which a configuration is flagged unstable (default: 0.25).",
    )
    parser.add_argument(
        "--rf-iqr-threshold",
        type=float,
        default=0.05,
        help="Normalized Robinson-Foulds IQR threshold above which a configuration is flagged unstable (default: 0.05).",
    )
    parser.add_argument(
        "--base-port",
        type=int,
        default=5565,
        help="Starting TCP port for ZeroMQ ROUTER sockets (default: 5565).",
    )
    parser.add_argument(
        "--output-csv",
        default="experiment_results.csv",
        help="Per-trial output CSV path (default: experiment_results.csv).",
    )
    parser.add_argument(
        "--output-jsonl",
        default="experiment_results.jsonl",
        help="Per-trial output JSONL path (default: experiment_results.jsonl).",
    )
    parser.add_argument(
        "--summary-csv",
        default="experiment_summary.csv",
        help="Aggregated summary CSV path (default: experiment_summary.csv).",
    )
    parser.add_argument(
        "--summary-json",
        default="experiment_summary.json",
        help="Aggregated summary JSON path (default: experiment_summary.json).",
    )
    parser.add_argument(
        "--trees-dir",
        default="experiment_trees",
        help="Directory to store reconstructed Newick trees (default: experiment_trees).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the planned warm-up/trial schedule and exit without running.",
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Run the full protocol with fast synthetic mock timings & RF metrics for testing.",
    )

    args = parser.parse_args()
    datasets = [
        (
            path,
            os.path.splitext(os.path.basename(path))[0],
            infer_dataset_type(path, args.dataset_type),
        )
        for path in args.datasets
    ]
    return ExperimentConfig(
        datasets=datasets,
        algorithms=args.algorithms,
        strategies=args.strategies,
        k_values=args.k_values,
        base_seed=args.base_seed,
        random_trials=args.random_trials,
        ahc_trials=args.ahc_trials,
        baseline_trials=args.baseline_trials,
        warmup=args.warmup,
        distance_model=args.model,
        reference_tree_path=args.reference_tree,
        time_iqr_threshold=args.time_iqr_threshold,
        rf_iqr_threshold=args.rf_iqr_threshold,
        base_port=args.base_port,
        output_csv=args.output_csv,
        output_jsonl=args.output_jsonl,
        summary_csv=args.summary_csv,
        summary_json=args.summary_json,
        trees_dir=args.trees_dir,
        dry_run=args.dry_run,
        mock=args.mock,
    )


if __name__ == "__main__":
    config = parse_args()
    t0 = time.perf_counter()
    run_protocol(config)
    print(f"[TOTAL SCRIPT WALL TIME] {time.perf_counter() - t0:.2f}s")
