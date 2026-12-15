"""
Sequence loading, MAFFT alignment, fast pairwise-deletion distance matrix
kernels (matmul + naive reference), and pure Python + NumPy tree reconstruction
interfaces (NJ and BME).

Per Addendum A & B:
  - All benchmarked tree construction uses pure Python + NumPy (`tree_methods.py`).
  - No external FastME binary, no subprocess tree builders, no scikit-bio tree
    builders in any benchmark path.
  - Fast matmul DM kernel (`compute_distance_rows`) is shared identically by
    single-machine baselines, coordinator, and ZeroMQ workers.
"""

from core import thread_env  # noqa: F401  # Must precede numpy import (Part 7.1)

import argparse
import hashlib
import os
import shutil
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
from Bio import SeqIO

from core.thread_env import BLAS_THREAD_ENV_VARS, apply_blas_thread_env
from core.tree_methods import TreeStruct, build_bme, build_nj, to_newick


# =====================================================================
# 0. BLAS THREAD CONFIGURATION
# =====================================================================

def configure_blas_threads(blas_threads: int = 1) -> Dict[str, str]:
    """
    Sets all five BLAS/OpenMP thread environment variables (and updates live
    threadpool limits via threadpoolctl if BLAS is already loaded) and returns
    the dict of variables set (also usable for worker subprocess env).
    """
    return apply_blas_thread_env(blas_threads)


# =====================================================================
# 1. FASTA LOADING & MAFFT ALIGNMENT
# =====================================================================

def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_fasta(fasta_path: str) -> Dict[str, str]:
    """
    Loads a FASTA file into a dictionary mapping sanitized taxon IDs to sequences.
    Newick format forbids spaces, colons, parentheses, and pipes in taxon names,
    so we extract the GenBank accession ID (e.g., 'PQ264702.1').
    """
    records: Dict[str, str] = {}
    for record in SeqIO.parse(fasta_path, "fasta"):
        clean_id = record.id.split("|")[0].strip()
        records[clean_id] = str(record.seq).upper()
    return records


def align_fasta_with_mafft(input_fasta: str, output_fasta: str) -> Dict[str, str]:
    """
    Runs MAFFT alignment on an unaligned FASTA file if not already aligned.
    - Already-aligned inputs (all sequences have equal length) are returned
      untouched without invoking MAFFT (Part 9.7).
    - Reuses an existing aligned `output_fasta` ONLY if its SHA256 content-hash
      sidecar (`{output_fasta}.sha256`) matches the SHA256 of `input_fasta`,
      preventing stale cache reuse (Part 9.7).
    """
    sequences = load_fasta(input_fasta)
    lengths = {len(seq) for seq in sequences.values()}

    if len(lengths) == 1:
        print(f"[INFO] '{input_fasta}' is already aligned (length={lengths.pop()} bp).")
        return sequences

    input_hash = _sha256_file(input_fasta)
    hash_sidecar = f"{output_fasta}.sha256"

    if (
        os.path.exists(output_fasta)
        and os.path.getsize(output_fasta) > 0
        and os.path.exists(hash_sidecar)
    ):
        try:
            with open(hash_sidecar, "r", encoding="utf-8") as hf:
                cached_hash = hf.read().strip()
        except OSError:
            cached_hash = ""
        if cached_hash == input_hash:
            cached_seqs = load_fasta(output_fasta)
            cached_lengths = {len(seq) for seq in cached_seqs.values()}
            if len(cached_seqs) == len(sequences) and len(cached_lengths) == 1:
                print(
                    f"[INFO] Using content-verified cached aligned file '{output_fasta}' "
                    f"({len(cached_seqs)} taxa, length={cached_lengths.pop()} bp)."
                )
                return cached_seqs

    mafft_bin = shutil.which("mafft")
    if mafft_bin is None:
        venv_mafft = os.path.join(os.path.dirname(sys.executable), "mafft")
        if os.path.exists(venv_mafft):
            mafft_bin = venv_mafft
        else:
            raise FileNotFoundError(
                "MAFFT binary ('mafft') not found in PATH or virtualenv."
            )

    import subprocess  # Lazy import: used strictly for MAFFT alignment (Part 1.2)

    print(f"[INFO] Aligning '{input_fasta}' ({len(sequences)} taxa) using MAFFT...")
    cmd = [mafft_bin, "--auto", "--quiet", input_fasta]
    tmp_out = f"{output_fasta}.tmp"
    try:
        with open(tmp_out, "w") as out_f:
            subprocess.run(cmd, stdout=out_f, check=True)
        os.replace(tmp_out, output_fasta)
        with open(hash_sidecar, "w", encoding="utf-8") as hf:
            hf.write(input_hash + "\n")
    except Exception:
        if os.path.exists(tmp_out):
            os.remove(tmp_out)
        raise

    return load_fasta(output_fasta)


def count_sequence_duplicates(sequences: Dict[str, str]) -> Tuple[int, int]:
    """Returns (n_unique_sequences, n_duplicate_sequences)."""
    total = len(sequences)
    n_unique = len(set(sequences.values()))
    return n_unique, total - n_unique


# =====================================================================
# 2. FAST PAIRWISE-DELETION DISTANCE MATRIX KERNELS (ITEM 1)
# =====================================================================

# Lookup table mapping ASCII bytes (0..255) -> uint8 codes:
# A=0, C=1, G=2, T=3 (uppercase only, matching exact semantics), anything else=4.
_ASCII_TO_CODE = np.full(256, 4, dtype=np.uint8)
_ASCII_TO_CODE[ord("A")] = 0
_ASCII_TO_CODE[ord("C")] = 1
_ASCII_TO_CODE[ord("G")] = 2
_ASCII_TO_CODE[ord("T")] = 3


def encode_sequences(
    sequences: Dict[str, str],
) -> Tuple[List[str], np.ndarray]:
    """
    Encodes aligned sequences once into a contiguous (N, L) uint8 array:
      A -> 0, C -> 1, G -> 2, T -> 3, everything else (gaps, N, IUPAC) -> 4.
    Uppercases input sequences so semantics match load_fasta / compute_distance_matrix.
    """
    taxa = list(sequences.keys())
    n = len(taxa)
    if n == 0:
        return taxa, np.zeros((0, 0), dtype=np.uint8)

    seq_len = len(sequences[taxa[0]])
    raw_bytes = np.empty((n, seq_len), dtype=np.uint8)
    for i, t in enumerate(taxa):
        s = sequences[t].upper()
        if len(s) != seq_len:
            raise ValueError(
                f"Sequences must be aligned to uniform length (expected {seq_len}, "
                f"got {len(s)} for '{t}')."
            )
        raw_bytes[i] = np.frombuffer(s.encode("ascii", errors="replace"), dtype=np.uint8)

    codes = _ASCII_TO_CODE[raw_bytes]
    return taxa, np.ascontiguousarray(codes, dtype=np.uint8)


def _apply_distance_model(
    comparable: np.ndarray,
    diff: np.ndarray,
    model: str,
) -> np.ndarray:
    """Applies p-distance or JC69 (clamped at 0.7499) in float64."""
    comp_f64 = comparable.astype(np.float64, copy=False)
    diff_f64 = diff.astype(np.float64, copy=False)
    with np.errstate(divide="ignore", invalid="ignore"):
        p_dist = np.where(comp_f64 > 0.0, diff_f64 / comp_f64, 0.0)

    if model == "jc69":
        p_clamped = np.clip(p_dist, 0.0, 0.7499)
        dist = -0.75 * np.log(1.0 - (4.0 / 3.0) * p_clamped)
        dist = np.abs(dist)
    elif model == "p-distance":
        dist = p_dist
    else:
        raise ValueError(f"Unknown distance model: {model}")
    return dist


def compute_distance_rows(
    codes: np.ndarray,
    row_start: int,
    row_end: int,
    model: str = "jc69",
    kernel: str = "matmul",
    block_size: int = 512,
) -> np.ndarray:
    """
    Computes pairwise-deletion distances for rows [row_start, row_end) against
    all N columns using encoded uint8 sequences `codes` of shape (N, L).

    Shared identically by baseline, coordinator, and ZeroMQ workers.

    Parameters
    ----------
    codes : np.ndarray
        (N, L) uint8 array with A,C,G,T = 0..3 and invalid/gap/ambiguity = 4.
    row_start, row_end : int
        Half-open row slice [row_start, row_end).
    model : str
        'jc69' or 'p-distance'.
    kernel : str
        'matmul' (default, BLAS SGEMM on float32 one-hot matrices in blocks <= 512)
        or 'naive' (reference row loop).
    block_size : int
        Maximum rows per matmul block (capped at 512 to bound memory).

    Returns
    -------
    np.ndarray
        (row_end - row_start, N) float64 distance block with zero diagonal entries.
    """
    n, seq_len = codes.shape
    row_start = max(0, int(row_start))
    row_end = min(n, int(row_end))
    n_rows = row_end - row_start
    if n_rows <= 0:
        return np.zeros((0, n), dtype=np.float64)

    out = np.zeros((n_rows, n), dtype=np.float64)

    if kernel == "matmul":
        # Float32 counts stay exact for L < 2^24 (~16.7M bp)
        bs = min(512, max(1, int(block_size)))
        V = (codes < 4).astype(np.float32)  # (N, L)
        V_T = np.ascontiguousarray(V.T)     # (L, N)
        H_T = [np.ascontiguousarray((codes == b).astype(np.float32).T) for b in range(4)]

        for b_start in range(row_start, row_end, bs):
            b_end = min(row_end, b_start + bs)
            local_s = b_start - row_start
            local_e = b_end - row_start

            V_blk = V[b_start:b_end]
            comparable = V_blk @ V_T
            matches = np.zeros_like(comparable)
            for b in range(4):
                H_blk = (codes[b_start:b_end] == b).astype(np.float32)
                matches += H_blk @ H_T[b]

            # Cast exact float32 integer counts to float64 BEFORE all later arithmetic (Part 2.1)
            comparable_f64 = comparable.astype(np.float64)
            matches_f64 = matches.astype(np.float64)
            diff_f64 = comparable_f64 - matches_f64
            block_dist = _apply_distance_model(comparable_f64, diff_f64, model=model)
            out[local_s:local_e, :] = block_dist

    elif kernel == "naive":
        valid_mask = codes < 4
        for idx, i in enumerate(range(row_start, row_end)):
            valid_both = valid_mask[i] & valid_mask
            comparable = np.sum(valid_both, axis=1)
            mismatches = (codes[i] != codes) & valid_both
            diff = np.sum(mismatches, axis=1)
            out[idx, :] = _apply_distance_model(comparable, diff, model=model)
    else:
        raise ValueError(f"Unknown DM kernel: {kernel}. Expected 'matmul' or 'naive'.")

    # Enforce exact zero diagonal for self-comparisons within this block
    for local_i, global_i in enumerate(range(row_start, row_end)):
        out[local_i, global_i] = 0.0

    return out


def compute_distance_matrix(
    sequences: Dict[str, str],
    model: str = "jc69",
    kernel: str = "matmul",
) -> Tuple[List[str], np.ndarray]:
    """
    Computes a symmetric (N, N) float64 pairwise-deletion distance matrix.

    Semantics:
      - Only uppercase A, C, G, T are valid sites.
      - Gaps ('-') and IUPAC ambiguities ('N', 'R', etc.) ignored per pair.
      - p = 0.0 when a pair has 0 comparable sites.
      - JC69 clamps p at 0.7499.
      - Exact symmetry and zero diagonal.
    """
    taxa, codes = encode_sequences(sequences)
    n = len(taxa)
    if n == 0:
        return taxa, np.zeros((0, 0), dtype=np.float64)

    dm = compute_distance_rows(
        codes=codes,
        row_start=0,
        row_end=n,
        model=model,
        kernel=kernel,
    )
    # Enforce exact floating-point symmetry and zero diagonal
    dm = 0.5 * (dm + dm.T)
    np.fill_diagonal(dm, 0.0)
    return taxa, dm


# =====================================================================
# 3. TREE RECONSTRUCTION INTERFACES (PURE PYTHON + NUMPY: NJ & BME)
# =====================================================================

def reconstruct_nj(taxa: List[str], dm: np.ndarray) -> str:
    """Reconstructs a Neighbor-Joining tree and returns its Newick string."""
    tree = build_nj(taxa, dm)
    return to_newick(tree)


def reconstruct_bme(
    taxa: List[str],
    dm: np.ndarray,
    nni: bool = True,
    max_nni_passes: Optional[int] = None,
) -> str:
    """Reconstructs a Balanced Minimum Evolution (BME + BNNI) tree as Newick."""
    tree = build_bme(taxa, dm, nni=nni, max_nni_passes=max_nni_passes)
    return to_newick(tree)


def reconstruct_tree_from_distance_matrix(
    taxa: List[str],
    dm: np.ndarray,
    algorithm: str = "NJ",
    bme_max_nni_passes: Optional[int] = None,
) -> Tuple[str, Dict[str, float]]:
    """
    Reconstructs a phylogenetic tree directly from a pre-computed symmetric
    distance matrix using our pure Python + NumPy engine (`NJ` or `BME`),
    returning separated `tree_compute_sec` and `tree_serialize_sec` timings
    (Addendum A6).
    """
    algo = algorithm.upper()
    bme_stats: Dict[str, object] = {
        "nni_passes": 0,
        "nni_swaps": 0,
        "nni_converged": True,
        "nni_pass_cap": 0,
    }

    t0 = time.perf_counter()
    if algo == "NJ":
        tree: TreeStruct = build_nj(taxa, dm)
    elif algo == "BME":
        tree, bme_stats = build_bme(
            taxa,
            dm,
            nni=True,
            max_nni_passes=bme_max_nni_passes,
            return_stats=True,
        )
    else:
        raise ValueError(
            f"Unknown reconstruction algorithm: '{algorithm}'. Supported: 'NJ', 'BME'."
        )
    t1 = time.perf_counter()

    newick_str = to_newick(tree)
    t2 = time.perf_counter()

    timings: Dict[str, object] = {
        "dm_time_sec": 0.0,
        "tree_compute_sec": t1 - t0,
        "tree_serialize_sec": t2 - t1,
        "tree_time_sec": t2 - t0,
        "total_worker_sec": t2 - t0,
        "bme_nni_passes": int(bme_stats["nni_passes"]),
        "bme_nni_swaps": int(bme_stats["nni_swaps"]),
        "bme_converged": bool(bme_stats["nni_converged"]),
        "bme_nni_pass_cap": int(bme_stats["nni_pass_cap"]),
    }
    return newick_str, timings


def reconstruct_tree_from_sequences(
    sequences: Dict[str, str],
    algorithm: str = "NJ",
    distance_model: str = "jc69",
    dm_kernel: str = "matmul",
    bme_max_nni_passes: Optional[int] = None,
) -> Tuple[str, Dict[str, object]]:
    """
    Unified single-process entry point for baselines and fallback worker execution.
    Computes the pairwise-deletion distance matrix with `dm_kernel` and builds
    the requested `NJ` or `BME` tree with separated timing boundaries.
    """
    t0 = time.perf_counter()
    taxa, dm = compute_distance_matrix(
        sequences, model=distance_model, kernel=dm_kernel
    )
    t1 = time.perf_counter()

    newick_str, tree_timings = reconstruct_tree_from_distance_matrix(
        taxa=taxa,
        dm=dm,
        algorithm=algorithm,
        bme_max_nni_passes=bme_max_nni_passes,
    )
    t2 = time.perf_counter()

    timings = {
        "dm_time_sec": t1 - t0,
        "tree_compute_sec": tree_timings["tree_compute_sec"],
        "tree_serialize_sec": tree_timings["tree_serialize_sec"],
        "tree_time_sec": tree_timings["tree_time_sec"],
        "total_worker_sec": tree_timings["total_worker_sec"],
        "bme_nni_passes": tree_timings["bme_nni_passes"],
        "bme_nni_swaps": tree_timings["bme_nni_swaps"],
        "bme_converged": tree_timings["bme_converged"],
        "bme_nni_pass_cap": tree_timings["bme_nni_pass_cap"],
    }
    return newick_str, timings


def run_pipeline_on_fasta(
    fasta_path: str,
    output_prefix: str,
    dm_kernel: str = "matmul",
    bme_max_nni_passes: Optional[int] = None,
) -> None:
    """
    Aligns a FASTA file with MAFFT (or uses cached alignment) and builds both
    NJ and BME baseline trees.
    """
    aligned_fasta = f"{output_prefix}_aligned.fasta"
    sequences = align_fasta_with_mafft(fasta_path, aligned_fasta)

    for algo in ["NJ", "BME"]:
        print(
            f"Running {algo} (dm_kernel={dm_kernel}) on {fasta_path} "
            f"({len(sequences)} taxa)..."
        )
        newick_tree, timings = reconstruct_tree_from_sequences(
            sequences,
            algorithm=algo,
            distance_model="jc69",
            dm_kernel=dm_kernel,
            bme_max_nni_passes=bme_max_nni_passes,
        )

        out_tree_file = f"{output_prefix}_{algo.lower()}.nwk"
        with open(out_tree_file, "w") as f:
            f.write(newick_tree + "\n")

        print(
            f"  -> Saved {out_tree_file} | "
            f"DM: {timings['dm_time_sec']:.4f}s | "
            f"Build: {timings['tree_compute_sec']:.4f}s | "
            f"Serialize: {timings['tree_serialize_sec']:.4f}s | "
            f"Total: {timings['total_worker_sec']:.4f}s"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Single-machine baseline NJ and BME tree reconstruction."
    )
    parser.add_argument(
        "--dm-kernel",
        choices=["matmul", "naive"],
        default="matmul",
        help="Pairwise-deletion distance matrix kernel (default: matmul).",
    )
    parser.add_argument(
        "--blas-threads",
        type=int,
        default=1,
        help="Number of BLAS/OpenMP threads (default: 1).",
    )
    parser.add_argument(
        "--bme-max-nni-passes",
        type=int,
        default=None,
        help="Optional cap on BME NNI passes (default: unlimited until convergence).",
    )
    args = parser.parse_args()
    configure_blas_threads(args.blas_threads)

    fasta_files = [
        ("h3n2_raw.fasta", "h3n2_raw"),
        ("h3n2_qc.fasta", "h3n2_qc"),
    ]

    for fasta_file, prefix in fasta_files:
        if os.path.exists(fasta_file):
            run_pipeline_on_fasta(
                fasta_file,
                prefix,
                dm_kernel=args.dm_kernel,
                bme_max_nni_passes=args.bme_max_nni_passes,
            )
        else:
            print(f"[WARNING] File not found: {fasta_file}")
