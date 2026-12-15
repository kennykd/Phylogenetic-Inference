"""
Alignment & phylogenetic noise-floor diagnostics (ITEM 9).

Computes for any aligned (or unaligned -> MAFFT) FASTA dataset:
  1. Bootstrap noise floor: B = 20 (configurable) column-bootstrap replicates
     of the alignment, NJ tree for each replicate, and distribution of all
     pairwise normalized Robinson-Foulds distances among bootstrap trees.
  2. Baseline NJ vs. Baseline BME normalized RF distance.
  3. Sequence duplicate diagnostics: unique sequence count, duplicate count,
     number of duplicate groups, largest duplicate group, and group membership.

Outputs `diagnostics_<dataset>.csv` and `diagnostics_<dataset>.json`.
"""

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from core import thread_env  # noqa: F401  # Must precede numpy import (Part 7.1)

import argparse
import csv
import json
import os
from collections import defaultdict
from typing import Any, Dict, List, Optional

import numpy as np

from core.reconstruction import (
    align_fasta_with_mafft,
    compute_distance_matrix,
    compute_distance_rows,
    configure_blas_threads,
    encode_sequences,
)
from core.tree_methods import build_bme, build_nj, robinson_foulds


def run_diagnostics(
    fasta_path: str,
    dataset_name: Optional[str] = None,
    n_bootstrap: int = 20,
    distance_model: str = "jc69",
    dm_kernel: str = "matmul",
    seed: int = 42,
    blas_threads: int = 1,
    bme_max_nni_passes: Optional[int] = None,
    output_dir: str = ".",
) -> Dict[str, Any]:
    """Runs noise-floor bootstrap, NJ vs BME comparison, and duplicate analysis."""
    configure_blas_threads(blas_threads)
    name = dataset_name or os.path.splitext(os.path.basename(fasta_path))[0]
    aligned_fasta = f"{name}_aligned.fasta"
    sequences = align_fasta_with_mafft(fasta_path, aligned_fasta)

    taxa, codes = encode_sequences(sequences)
    n_taxa, seq_len = codes.shape

    # 1. Duplicate sequence analysis
    seq_to_taxa: Dict[str, List[str]] = defaultdict(list)
    for t in taxa:
        seq_to_taxa[sequences[t]].append(t)

    n_unique = len(seq_to_taxa)
    n_duplicates = n_taxa - n_unique
    dup_groups = [
        sorted(members) for members in seq_to_taxa.values() if len(members) > 1
    ]
    dup_groups.sort(key=lambda g: (-len(g), g[0]))
    largest_dup_group = len(dup_groups[0]) if dup_groups else 1

    # 2. Baseline NJ vs Baseline BME normalized RF
    _, dm = compute_distance_matrix(sequences, model=distance_model, kernel=dm_kernel)
    nj_base = build_nj(taxa, dm)
    bme_base = build_bme(taxa, dm, nni=True, max_nni_passes=bme_max_nni_passes)
    nj_vs_bme_raw, nj_vs_bme_norm, _ = robinson_foulds(nj_base, bme_base)

    # 3. Bootstrap noise floor (B column-bootstrap replicates, NJ tree per replicate)
    rng = np.random.default_rng(seed)
    boot_trees = []
    for _ in range(n_bootstrap):
        col_idx = rng.integers(0, seq_len, size=seq_len)
        boot_codes = np.ascontiguousarray(codes[:, col_idx], dtype=np.uint8)
        boot_dm = compute_distance_rows(
            boot_codes, 0, n_taxa, model=distance_model, kernel=dm_kernel
        )
        boot_dm = 0.5 * (boot_dm + boot_dm.T)
        np.fill_diagonal(boot_dm, 0.0)
        boot_trees.append(build_nj(taxa, boot_dm))

    pairwise_norm_rfs: List[float] = []
    for i in range(n_bootstrap):
        for j in range(i + 1, n_bootstrap):
            _, norm_rf, _ = robinson_foulds(boot_trees[i], boot_trees[j])
            pairwise_norm_rfs.append(norm_rf)

    arr = np.asarray(pairwise_norm_rfs, dtype=np.float64)
    if arr.size > 0:
        q25, med, q75 = np.percentile(arr, [25, 50, 75])
        boot_stats = {
            "n_pairs": int(arr.size),
            "mean": float(np.mean(arr)),
            "std": float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0,
            "median": float(med),
            "q25": float(q25),
            "q75": float(q75),
            "iqr": float(q75 - q25),
            "min": float(np.min(arr)),
            "max": float(np.max(arr)),
        }
    else:
        boot_stats = {
            "n_pairs": 0,
            "mean": None,
            "std": None,
            "median": None,
            "q25": None,
            "q75": None,
            "iqr": None,
            "min": None,
            "max": None,
        }

    result: Dict[str, Any] = {
        "dataset": name,
        "fasta_path": fasta_path,
        "n_taxa": n_taxa,
        "seq_length": seq_len,
        "distance_model": distance_model,
        "dm_kernel": dm_kernel,
        "n_bootstrap": n_bootstrap,
        "seed": seed,
        "nj_vs_bme_raw_rf": nj_vs_bme_raw,
        "nj_vs_bme_norm_rf": nj_vs_bme_norm,
        "bootstrap_pairwise_norm_rf": boot_stats,
        "bootstrap_pairwise_norm_rf_values": pairwise_norm_rfs,
        "n_unique_sequences": n_unique,
        "n_duplicate_sequences": n_duplicates,
        "n_duplicate_groups": len(dup_groups),
        "largest_duplicate_group_size": largest_dup_group,
        "duplicate_groups": dup_groups,
    }

    os.makedirs(output_dir, exist_ok=True)
    json_path = os.path.join(output_dir, f"diagnostics_{name}.json")
    csv_path = os.path.join(output_dir, f"diagnostics_{name}.csv")

    with open(json_path, "w") as jf:
        json.dump(result, jf, indent=2)

    flat_row = {
        "dataset": name,
        "n_taxa": n_taxa,
        "seq_length": seq_len,
        "n_bootstrap": n_bootstrap,
        "nj_vs_bme_raw_rf": nj_vs_bme_raw,
        "nj_vs_bme_norm_rf": round(nj_vs_bme_norm, 6),
        "boot_rf_mean": boot_stats["mean"],
        "boot_rf_std": boot_stats["std"],
        "boot_rf_median": boot_stats["median"],
        "boot_rf_q25": boot_stats["q25"],
        "boot_rf_q75": boot_stats["q75"],
        "boot_rf_iqr": boot_stats["iqr"],
        "boot_rf_min": boot_stats["min"],
        "boot_rf_max": boot_stats["max"],
        "n_unique_sequences": n_unique,
        "n_duplicate_sequences": n_duplicates,
        "n_duplicate_groups": len(dup_groups),
        "largest_duplicate_group_size": largest_dup_group,
    }
    with open(csv_path, "w", newline="") as cf:
        writer = csv.DictWriter(cf, fieldnames=list(flat_row.keys()))
        writer.writeheader()
        writer.writerow(flat_row)

    print(
        f"[DIAGNOSTICS] {name} (n={n_taxa}, L={seq_len}) | "
        f"Unique={n_unique}, Dup={n_duplicates} ({len(dup_groups)} groups, max={largest_dup_group}) | "
        f"NJ vs BME Norm RF={nj_vs_bme_norm:.4f} | "
        f"Bootstrap(B={n_bootstrap}) RF median={boot_stats['median']} [IQR={boot_stats['iqr']}]"
    )
    print(f"  -> Saved {csv_path} & {json_path}")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compute bootstrap noise floor, NJ vs BME RF, and duplicate sequence diagnostics."
    )
    parser.add_argument(
        "fasta",
        help="Input FASTA alignment (or unaligned FASTA to align via MAFFT).",
    )
    parser.add_argument(
        "--dataset-name",
        default=None,
        help="Short dataset label used in diagnostics_<dataset>.{csv,json}.",
    )
    parser.add_argument(
        "--bootstrap-replicates",
        type=int,
        default=20,
        help="Number of column-bootstrap replicates B (default: 20).",
    )
    parser.add_argument(
        "--model",
        default="jc69",
        choices=["jc69", "p-distance"],
        help="Distance model (default: jc69).",
    )
    parser.add_argument(
        "--dm-kernel",
        default="matmul",
        choices=["matmul", "naive"],
        help="Distance matrix kernel (default: matmul).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for bootstrap resampling (default: 42).",
    )
    parser.add_argument(
        "--blas-threads",
        type=int,
        default=1,
        help="BLAS/OpenMP threads (default: 1).",
    )
    parser.add_argument(
        "--bme-max-nni-passes",
        type=int,
        default=None,
        help="Optional cap on BME NNI passes.",
    )
    parser.add_argument(
        "--output-dir",
        default=".",
        help="Directory for diagnostics_<dataset>.{csv,json} (default: current directory).",
    )
    args = parser.parse_args()

    run_diagnostics(
        fasta_path=args.fasta,
        dataset_name=args.dataset_name,
        n_bootstrap=args.bootstrap_replicates,
        distance_model=args.model,
        dm_kernel=args.dm_kernel,
        seed=args.seed,
        blas_threads=args.blas_threads,
        bme_max_nni_passes=args.bme_max_nni_passes,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
