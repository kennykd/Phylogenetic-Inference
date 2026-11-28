import os
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Dict, List, Tuple
import numpy as np
from Bio import SeqIO
from skbio import DistanceMatrix
from skbio.tree import bme, nj, nni


def load_fasta(fasta_path: str) -> Dict[str, str]:
    """
    Loads a FASTA file into a dictionary mapping sanitized taxon IDs to sequences.
    Newick format forbids spaces, colons, parentheses, and pipes in taxon names,
    so we extract the GenBank accession ID (e.g., 'PQ264702.1').
    """
    records = {}
    for record in SeqIO.parse(fasta_path, "fasta"):
        # Extract accession ID before the pipe '|' or space
        clean_id = record.id.split("|")[0].strip()
        records[clean_id] = str(record.seq).upper()
    return records
 

def align_fasta_with_mafft(input_fasta: str, output_fasta: str) -> Dict[str, str]:
    """
    Runs MAFFT alignment on an unaligned FASTA file if not already aligned.
    Reuses existing aligned output_fasta if already present and valid.
    """
    sequences = load_fasta(input_fasta)
    lengths = {len(seq) for seq in sequences.values()}
    
    if len(lengths) == 1:
        print(f"[INFO] '{input_fasta}' is already aligned (length={lengths.pop()} bp).")
        return sequences

    if os.path.exists(output_fasta) and os.path.getsize(output_fasta) > 0:
        cached_seqs = load_fasta(output_fasta)
        cached_lengths = {len(seq) for seq in cached_seqs.values()}
        if len(cached_seqs) == len(sequences) and len(cached_lengths) == 1:
            print(
                f"[INFO] Using cached aligned file '{output_fasta}' "
                f"({len(cached_seqs)} taxa, length={cached_lengths.pop()} bp)."
            )
            return cached_seqs

    mafft_bin = shutil.which("mafft")
    if mafft_bin is None:
        venv_mafft = os.path.join(os.path.dirname(sys.executable), "mafft")
        if os.path.exists(venv_mafft):
            mafft_bin = venv_mafft
        else:
            raise FileNotFoundError("MAFFT binary ('mafft') not found in PATH or virtualenv.")

    print(f"[INFO] Aligning '{input_fasta}' ({len(sequences)} taxa) using MAFFT...")
    cmd = [mafft_bin, "--auto", "--quiet", input_fasta]
    tmp_out = f"{output_fasta}.tmp"
    try:
        with open(tmp_out, "w") as out_f:
            subprocess.run(cmd, stdout=out_f, check=True)
        os.replace(tmp_out, output_fasta)
    except Exception:
        if os.path.exists(tmp_out):
            os.remove(tmp_out)
        raise
    
    return load_fasta(output_fasta)



def compute_distance_matrix(
    sequences: Dict[str, str], 
    model: str = "jc69"
) -> Tuple[List[str], np.ndarray]:
    """
    Computes a symmetric pairwise distance matrix using pairwise deletion.

    Parameters:
        sequences: Dict mapping taxon_id -> aligned sequence string
        model: 'p-distance' or 'jc69' (Jukes-Cantor 1969 correction)
        
    Returns:
        taxa: List of taxon IDs
        dm: (N, N) NumPy float64 distance matrix
    """
    taxa = list(sequences.keys())
    n = len(taxa)
    seq_len = len(next(iter(sequences.values())))
    
    # Convert sequences into a 2D NumPy byte array (N x L) for vectorized speed
    seq_matrix = np.array([list(sequences[t]) for t in taxa], dtype="S1")
    
    # Valid mask: True where base is strictly A, C, G, or T
    valid_mask = np.isin(seq_matrix, [b"A", b"C", b"G", b"T"])
    
    dm = np.zeros((n, n), dtype=np.float64)
    
    for i in range(n):
        # Vectorized comparison of row i against all rows j > i
        valid_both = valid_mask[i] & valid_mask[i + 1:]  # Shape: (n - 1 - i, L)
        comparable_sites = np.sum(valid_both, axis=1)
        
        mismatches = (seq_matrix[i] != seq_matrix[i + 1:]) & valid_both
        diff_sites = np.sum(mismatches, axis=1)
        
        # Calculate p-distance safely (handle 0 overlap edge case)
        with np.errstate(divide="ignore", invalid="ignore"):
            p_dist = np.where(comparable_sites > 0, diff_sites / comparable_sites, 0.0)
            
        if model == "jc69":
            # Cap p_dist at 0.7499 to prevent log(<=0) in Jukes-Cantor formula
            p_clamped = np.clip(p_dist, 0.0, 0.7499)
            dist = -0.75 * np.log(1.0 - (4.0 / 3.0) * p_clamped)
            # Clean up -0.0
            dist = np.abs(dist)
        else:
            dist = p_dist
            
        dm[i, i + 1:] = dist
        dm[i + 1:, i] = dist
        
    return taxa, dm


def reconstruct_nj(taxa: List[str], dm: np.ndarray) -> str:
    """
    Reconstructs a phylogenetic tree using Neighbor-Joining (Saitou & Nei, 1987).
    Returns a Newick string.
    """
    if len(taxa) == 0:
        raise ValueError
    if len(taxa) == 1:
        return f"({taxa[0]}:0.0);"
    if len(taxa) == 2:
        half_d = float(dm[0, 1]) / 2.0
        return f"({taxa[0]}:{half_d:.6f},{taxa[1]}:{half_d:.6f});"

    sk_dm = DistanceMatrix(dm, ids=taxa)
    tree = nj(sk_dm)
    return str(tree).strip()


def write_phylip_distance_matrix(taxa: List[str], dm: np.ndarray, filepath: str):
    """
    Writes a distance matrix in PHYLIP relaxed format for FastME input.
    """
    n = len(taxa)
    with open(filepath, "w") as f:
        f.write(f"    {n}\n")
        for i, taxon in enumerate(taxa):
            row_str = " ".join(f"{val:.6f}" for val in dm[i])
            f.write(f"{taxon:<15} {row_str}\n")


def reconstruct_fastme(
    taxa: List[str], 
    dm: np.ndarray, 
    use_spr: bool = True
) -> str:
    """
    Reconstructs a Minimum Evolution tree using FastME (Balanced Minimum Evolution
    with NNI + optional SPR topological moves).

    """
    if len(taxa) == 0:
        raise ValueError
    if len(taxa) == 1:
        return f"({taxa[0]}:0.0);"
    if len(taxa) == 2:
        half_d = float(dm[0, 1]) / 2.0
        return f"({taxa[0]}:{half_d:.6f},{taxa[1]}:{half_d:.6f});"

    fastme_bin = shutil.which("fastme")
    if fastme_bin is not None:
        with tempfile.TemporaryDirectory() as tmpdir:
            mat_file = os.path.join(tmpdir, "input.mat")
            tree_file = os.path.join(tmpdir, "output.nwk")
            write_phylip_distance_matrix(taxa, dm, mat_file)
            
            # Build FastME command:
            # -i: input matrix, -o: output tree, -m B: Balanced ME (BIONJ initial tree), -n: NNI
            cmd = [fastme_bin, "-i", mat_file, "-o", tree_file, "-m", "B", "-n"]
            if use_spr:
                cmd.append("-s")
                
            subprocess.run(
                cmd, 
                stdout=subprocess.DEVNULL, 
                stderr=subprocess.DEVNULL, 
                check=True
            )
            with open(tree_file, "r") as f:
                return f.read().strip()

    # Fallback: Balanced Minimum Evolution (TaxAdd_BalME) + Balanced NNI (NNI_BalME)
    sk_dm = DistanceMatrix(dm, ids=taxa)
    initial_tree = bme(sk_dm)
    refined_tree = nni(initial_tree, sk_dm, balanced=True)
    return str(refined_tree).strip()




def reconstruct_tree_from_distance_matrix(
    taxa: List[str],
    dm: np.ndarray,
    algorithm: str = "NJ",
) -> Tuple[str, Dict[str, float]]:
    """
    Reconstructs a phylogenetic tree directly from a pre-computed symmetric
    distance matrix (e.g., a sliced sub-matrix transmitted from the Coordinator).

    Parameters:
        taxa: Ordered list of taxon IDs matching rows/columns of dm
        dm: (M, M) NumPy float64 distance matrix
        algorithm: 'NJ' or 'FastME' (or 'ME')

    Returns:
        newick_str: Reconstructed tree in Newick format
        timings: Dict with 'dm_time_sec' (0.0), 'tree_time_sec', and 'total_worker_sec'
    """
    t0 = time.perf_counter()
    algo = algorithm.upper()
    if algo == "NJ":
        newick_str = reconstruct_nj(taxa, dm)
    elif algo in ("FASTME", "ME"):
        newick_str = reconstruct_fastme(taxa, dm)
    else:
        raise ValueError(f"Unknown reconstruction algorithm: {algorithm}")
    t1 = time.perf_counter()

    timings = {
        "dm_time_sec": 0.0,
        "tree_time_sec": t1 - t0,
        "total_worker_sec": t1 - t0,
    }
    return newick_str, timings


def reconstruct_tree_from_sequences(
    sequences: Dict[str, str], 
    algorithm: str = "NJ",
    distance_model: str = "jc69"
) -> Tuple[str, Dict[str, float]]:
    """
    Unified entry point for both Single-Machine Baselines and ZeroMQ Workers.
    Takes a dictionary of aligned sequences, computes the local pairwise-deletion
    distance matrix, and runs the requested tree reconstruction algorithm.
    
    Parameters:
        sequences: Dict[taxon_id, aligned_seq_str]
        algorithm: 'NJ' or 'FastME' (or 'ME')
        distance_model: 'jc69' or 'p-distance'
        
    Returns:
        newick_str: Reconstructed tree in Newick format
        timings: Dict with 'dm_time_sec' and 'tree_time_sec'
    """
    t0 = time.perf_counter()
    taxa, dm = compute_distance_matrix(sequences, model=distance_model)
    t1 = time.perf_counter()
    
    newick_str, tree_timings = reconstruct_tree_from_distance_matrix(
        taxa=taxa, dm=dm, algorithm=algorithm
    )
    t2 = time.perf_counter()
    
    timings = {
        "dm_time_sec": t1 - t0,
        "tree_time_sec": tree_timings["tree_time_sec"],
        "total_worker_sec": t2 - t0
    }
    return newick_str, timings


def run_pipeline_on_fasta(fasta_path: str, output_prefix: str):
    """
    Aligns a FASTA file with MAFFT and builds both NJ and FastME baseline trees.
    """
    aligned_fasta = f"{output_prefix}_aligned.fasta"
    sequences = align_fasta_with_mafft(fasta_path, aligned_fasta)
    
    for algo in ["NJ", "FastME"]:
        print(f"Running {algo} on {fasta_path} ({len(sequences)} taxa)...")
        newick_tree, timings = reconstruct_tree_from_sequences(
            sequences, algorithm=algo, distance_model="jc69"
        )
        
        out_tree_file = f"{output_prefix}_{algo.lower()}.nwk"
        with open(out_tree_file, "w") as f:
            f.write(newick_tree + "\n")
            
        print(
            f"  -> Saved {out_tree_file} | "
            f"DM: {timings['dm_time_sec']:.4f}s | "
            f"Tree: {timings['tree_time_sec']:.4f}s | "
            f"Total: {timings['total_worker_sec']:.4f}s"
        )


if __name__ == "__main__":
    # Run NJ and FastME on both of your H3N2 datasets
    fasta_files = [
        ("h3n2_raw.fasta", "h3n2_raw"),
        ("h3n2_qc.fasta", "h3n2_qc"),
    ]
    
    for fasta_file, prefix in fasta_files:
        if os.path.exists(fasta_file):
            run_pipeline_on_fasta(fasta_file, prefix)
        else:
            print(f"[WARNING] File not found: {fasta_file}")