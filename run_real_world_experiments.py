"""
Dedicated real-world H3N2 experiment runner (never overlays synthetic/default tables).

Uses the pure Python + NumPy NJ and BME engines, parallel DM over ZeroMQ,
NJMerge (and optional graft comparison), and writes exclusively to `real_h3n2_*`
output tables plus `run_metadata.json`.
"""

import thread_env  # noqa: F401  # Must precede numpy import (Part 7.1)

import argparse
import os
import time
from typing import List, Tuple

from run_experiments import ExperimentConfig, parse_reference_trees, run_protocol


DEFAULT_REAL_WORLD_DATASETS = [
    "h3n2_qc.fasta",
    "h3n2_raw.fasta",
    "trimal_cleaned_output.fasta",
]

PROTECTED_SYNTHETIC_PREFIXES = ("synthetic", "experiment_results", "experiment_summary")


def _validate_separate_output(path: str) -> str:
    """
    Guardrail ensuring real-world experiment outputs never overwrite synthetic
    or default generic experiment tables.
    """
    base = os.path.basename(path).lower()
    if base.startswith(PROTECTED_SYNTHETIC_PREFIXES):
        raise ValueError(
            f"Refusing to write real-world results to '{path}' to avoid overlaying "
            f"synthetic/existing tables. Use a 'real_h3n2_*' filename instead."
        )
    return path


def build_real_world_config() -> ExperimentConfig:
    parser = argparse.ArgumentParser(
        description=(
            "Run the Distributed Phylogenetic Inference trial repeat protocol "
            "on real-world H3N2 datasets, writing to dedicated real_h3n2_* tables "
            "without overlaying synthetic results."
        )
    )
    parser.add_argument("--datasets", nargs="+", default=DEFAULT_REAL_WORLD_DATASETS)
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
    parser.add_argument(
        "--reference-trees",
        nargs="*",
        default=None,
        help="Dataset-to-tree mappings: name=path/to/nextstrain.nwk ...",
    )
    parser.add_argument("--reference-tree", default=None)
    parser.add_argument("--include-reference-baselines", action="store_true")
    parser.add_argument("--time-iqr-threshold", type=float, default=0.25)
    parser.add_argument("--rf-iqr-threshold", type=float, default=0.05)
    parser.add_argument("--base-port", type=int, default=5700)
    parser.add_argument("--output-csv", default="real_h3n2_trials.csv")
    parser.add_argument("--output-jsonl", default="real_h3n2_trials.jsonl")
    parser.add_argument("--summary-csv", default="real_h3n2_summary.csv")
    parser.add_argument("--summary-json", default="real_h3n2_summary.json")
    parser.add_argument("--metadata-json", default=None)
    parser.add_argument("--trees-dir", default="real_h3n2_trees")
    parser.add_argument("--max-taxa", type=int, default=2000)
    parser.add_argument("--allow-large", action="store_true")
    parser.add_argument("--calibrate", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--mock", action="store_true")
    parser.add_argument("--allow-overwrite", action="store_true")

    args = parser.parse_args()

    output_csv = _validate_separate_output(args.output_csv)
    output_jsonl = _validate_separate_output(args.output_jsonl)
    summary_csv = _validate_separate_output(args.summary_csv)
    summary_json = _validate_separate_output(args.summary_json)

    datasets: List[Tuple[str, str, str]] = [
        (path, os.path.splitext(os.path.basename(path))[0], "real_h3n2")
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
        output_csv=output_csv,
        output_jsonl=output_jsonl,
        summary_csv=summary_csv,
        summary_json=summary_json,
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
    cfg = build_real_world_config()
    t0 = time.perf_counter()
    run_protocol(cfg)
    print(f"[REAL-WORLD TOTAL WALL TIME] {time.perf_counter() - t0:.2f}s")
