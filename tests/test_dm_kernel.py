"""
Tests for Part 2 (distance kernel precision & correctness).
(test_parallel_dm_zmq_matches_serial archived in archive/2026-12-01/ per D5 & Cleanup Adjustment #4.)
"""

import sys
from pathlib import Path
from typing import Dict

import numpy as np
import pytest
from Bio import SeqIO

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from core.reconstruction import (
    compute_distance_matrix,
    compute_distance_rows,
    encode_sequences,
)

REAL_ALIGNMENTS = [
    ("qc", REPO_ROOT / "data" / "real" / "h3n2_qc_aligned.fasta"),
    ("raw", REPO_ROOT / "data" / "real" / "h3n2_raw_aligned.fasta"),
    ("trimal_frameshift_fixture", REPO_ROOT / "tests" / "data" / "frameshifted_trimal.fasta"),
]


def _make_random_sequences(
    n_taxa: int, seq_len: int, seed: int = 123
) -> Dict[str, str]:
    rng = np.random.default_rng(seed)
    alphabet = list("ACGTacgt-NRYMKSWBDHV?")
    probs = np.array(
        [0.18, 0.18, 0.18, 0.18, 0.04, 0.04, 0.04, 0.04, 0.04, 0.03]
        + [0.005] * (len(alphabet) - 10)
    )
    probs /= probs.sum()
    seqs: Dict[str, str] = {}
    for i in range(n_taxa):
        chars = rng.choice(alphabet, size=seq_len, p=probs)
        seqs[f"Taxon_{i:03d}"] = "".join(chars)
    return seqs


@pytest.mark.parametrize("model", ["jc69", "p-distance"])
def test_dm_matmul_vs_naive_random_n60_L300(model: str):
    """Part 2.1, 2.2, 2.3, 2.5: random n=60, L=300 with gaps, N, IUPAC codes, exact symmetry, zero diag, identical=0.0."""
    seqs = _make_random_sequences(n_taxa=55, seq_len=300, seed=7)
    # Explicit edge cases bringing total to 60 taxa
    seqs["AllGap"] = "-" * 300
    seqs["AllN"] = "N" * 300
    seqs["DupOf0"] = seqs["Taxon_000"]
    seqs["AllA"] = "A" * 300
    seqs["AllC"] = "C" * 300
    assert len(seqs) == 60

    taxa_m, dm_matmul = compute_distance_matrix(seqs, model=model, kernel="matmul")
    taxa_n, dm_naive = compute_distance_matrix(seqs, model=model, kernel="naive")

    assert taxa_m == taxa_n
    assert dm_matmul.dtype == np.float64
    assert dm_matmul.shape == dm_naive.shape == (60, 60)

    # Part 2.3: exact symmetry and exact zero diagonal
    assert np.array_equal(dm_matmul, dm_matmul.T)
    assert np.all(np.diag(dm_matmul) == 0.0)

    # Part 2.2: matmul vs naive < 1e-12
    max_diff = float(np.max(np.abs(dm_matmul - dm_naive)))
    assert max_diff < 1e-12, f"max_diff={max_diff} for model={model}"

    # Part 2.5: identical sequences give distance exactly 0.0
    idx0 = taxa_m.index("Taxon_000")
    idx_dup = taxa_m.index("DupOf0")
    assert dm_matmul[idx0, idx_dup] == 0.0
    assert dm_matmul[idx_dup, idx0] == 0.0

    # No comparable sites -> 0.0
    idx_gap = taxa_m.index("AllGap")
    idx_n = taxa_m.index("AllN")
    assert dm_matmul[idx_gap, idx_n] == 0.0
    assert dm_matmul[idx_gap, 0] == 0.0

    # JC69 clamp at p=0.7499 in float64
    idx_a = taxa_m.index("AllA")
    idx_c = taxa_m.index("AllC")
    if model == "jc69":
        expected_clamped = -0.75 * np.log(1.0 - (4.0 / 3.0) * 0.7499)
        assert abs(dm_matmul[idx_a, idx_c] - expected_clamped) < 1e-15
    else:
        assert dm_matmul[idx_a, idx_c] == 1.0


def test_dm_row_blocking_over_512_rows():
    """Exercises >512 row block chunking inside compute_distance_rows."""
    seqs = _make_random_sequences(n_taxa=530, seq_len=80, seed=99)
    _, codes = encode_sequences(seqs)
    block_m = compute_distance_rows(codes, 0, 530, model="jc69", kernel="matmul")
    sub_n = compute_distance_rows(codes, 505, 520, model="jc69", kernel="naive")
    assert block_m.dtype == np.float64
    max_diff = float(np.max(np.abs(block_m[505:520, :] - sub_n)))
    assert max_diff < 1e-12


@pytest.mark.parametrize("name,fasta_path", REAL_ALIGNMENTS)
@pytest.mark.parametrize("model", ["jc69", "p-distance"])
def test_dm_matmul_vs_naive_real_alignments(name: str, fasta_path: Path, model: str):
    """Part 2.2 & 2.3: matmul vs naive on qc, raw, and trimal real alignments (< 1e-12)."""
    if not fasta_path.exists():
        pytest.skip(f"{fasta_path.name} not found")
    recs = list(SeqIO.parse(str(fasta_path), "fasta"))
    seqs = {r.id: str(r.seq) for r in recs}
    taxa_m, dm_matmul = compute_distance_matrix(seqs, model=model, kernel="matmul")
    taxa_n, dm_naive = compute_distance_matrix(seqs, model=model, kernel="naive")
    assert taxa_m == taxa_n
    assert np.array_equal(dm_matmul, dm_matmul.T)
    assert np.all(np.diag(dm_matmul) == 0.0)
    max_diff = float(np.max(np.abs(dm_matmul - dm_naive)))
    print(f"\n[DM-AUDIT] {name} ({model}): max_abs_diff = {max_diff:.3e}")
    assert max_diff < 1e-12, f"{name} ({model}) max_diff={max_diff}"
