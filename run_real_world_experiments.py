import argparse
import os
import time
from typing import List, Tuple

from run_experiments import ExperimentConfig, run_protocol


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
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=DEFAULT_REAL_WORLD_DATASETS,
        help=(
            "Real-world H3N2 FASTA files to benchmark "
            "(default: h3n2_qc.fasta h3n2_raw.fasta trimal_cleaned_output.fasta)."
        ),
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
        help="Measured trials per configuration for random partitioning (default: 10).",
    )
    parser.add_argument(
        "--ahc-trials",
        type=int,
        default=5,
        help="Measured trials per configuration for AHC/deterministic partitioning (default: 5).",
    )
    parser.add_argument(
        "--baseline-trials",
        type=int,
        default=5,
        help="Measured trials per single-machine baseline configuration (default: 5).",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=1,
        help="Unlogged warm-up iterations per configuration (default: 1).",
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
        help="Optional Nextstrain H3N2 reference Newick tree for external RF comparison.",
    )
    parser.add_argument(
        "--time-iqr-threshold",
        type=float,
        default=0.25,
        help="Wall-clock IQR threshold (seconds) for stability flagging (default: 0.25).",
    )
    parser.add_argument(
        "--rf-iqr-threshold",
        type=float,
        default=0.05,
        help="Normalized Robinson-Foulds IQR threshold for stability flagging (default: 0.05).",
    )
    parser.add_argument(
        "--base-port",
        type=int,
        default=5700,
        help="Starting TCP port for ZeroMQ ROUTER sockets (default: 5700).",
    )
    parser.add_argument(
        "--output-csv",
        default="real_h3n2_trials.csv",
        help="Dedicated per-trial CSV for real-world data (default: real_h3n2_trials.csv).",
    )
    parser.add_argument(
        "--output-jsonl",
        default="real_h3n2_trials.jsonl",
        help="Dedicated per-trial JSONL for real-world data (default: real_h3n2_trials.jsonl).",
    )
    parser.add_argument(
        "--summary-csv",
        default="real_h3n2_summary.csv",
        help="Dedicated aggregated summary CSV for real-world data (default: real_h3n2_summary.csv).",
    )
    parser.add_argument(
        "--summary-json",
        default="real_h3n2_summary.json",
        help="Dedicated aggregated summary JSON for real-world data (default: real_h3n2_summary.json).",
    )
    parser.add_argument(
        "--trees-dir",
        default="real_h3n2_trees",
        help="Dedicated directory for real-world Newick trees (default: real_h3n2_trees).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the planned warm-up/trial schedule without executing.",
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Run with synthetic mock timings/RF metrics for fast testing.",
    )

    args = parser.parse_args()

    output_csv = _validate_separate_output(args.output_csv)
    output_jsonl = _validate_separate_output(args.output_jsonl)
    summary_csv = _validate_separate_output(args.summary_csv)
    summary_json = _validate_separate_output(args.summary_json)

    datasets: List[Tuple[str, str, str]] = [
        (path, os.path.splitext(os.path.basename(path))[0], "real_h3n2")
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
        output_csv=output_csv,
        output_jsonl=output_jsonl,
        summary_csv=summary_csv,
        summary_json=summary_json,
        trees_dir=args.trees_dir,
        dry_run=args.dry_run,
        mock=args.mock,
    )


if __name__ == "__main__":
    cfg = build_real_world_config()
    t0 = time.perf_counter()
    run_protocol(cfg)
    print(f"[REAL-WORLD TOTAL WALL TIME] {time.perf_counter() - t0:.2f}s")
