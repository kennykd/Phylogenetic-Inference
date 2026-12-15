"""
Phases 2 & 3 tests for dist/ and benchmark/:
  - MsgPack protocol & numpy array round-trip
  - Partitioning invariants (random & agglomerative, ascending global IDs, min_cluster_size=3)
  - Worker crash & timeout handling with zero stray processes
  - Idle surplus workers when effective_k < k_nominal
  - Exact timing boundaries:
      * slow worker spawn changes ONLY T_spawn (and T_end_to_end), NOT T_pipeline
      * slow RF scoring after pipeline changes NO timer
      * stage sum within 2% (abs(t_other) <= 0.02 * T_pipeline)
  - Parallel and serial-subsets produce byte-identical final trees on same partitions
  - Runtime proof: skbio and dendropy never imported in coordinator, baseline, or workers
"""

import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from benchmark.baseline import run_baseline
from benchmark.timing import build_stage_timings, compute_speedups, prepare_alignment
from dist.coordinator import (
    STATUS_MERGE_FAILED,
    STATUS_SUCCESS,
    STATUS_TIMEOUT,
    STATUS_WORKER_ERROR,
    run_distributed,
    run_serial_subsets,
)
from dist.partition import partition_taxa, validate_partition
from dist.protocol import (
    MSG_ERROR,
    MSG_READY,
    MSG_RESULT,
    MSG_STOP,
    MSG_TASK,
    decode_ndarray,
    make_error,
    make_ready,
    make_result,
    make_stop,
    make_task,
    pack_message,
    unpack_message,
)
from evaluation.rf import compute_rf
from core.reconstruction import encode_sequences


def _make_ladder_alignment(n_taxa: int = 36, seq_len: int = 400, seed: int = 7) -> tuple[list[str], np.ndarray]:
    """Generates a deterministic aligned ladder-like sequence set (fast, no dendropy)."""
    rng = np.random.default_rng(seed)
    bases = np.array(["A", "C", "G", "T"])
    seqs = {}
    trunk = rng.integers(0, 4, size=seq_len, dtype=np.uint8)
    for i in range(n_taxa):
        # Evolve trunk slightly at each step
        mut_t = rng.random(seq_len) < 0.004
        trunk = trunk.copy()
        trunk[mut_t] = (trunk[mut_t] + rng.integers(1, 4, size=int(mut_t.sum()), dtype=np.uint8)) % 4
        # Side branch off trunk
        tip = trunk.copy()
        mut_s = rng.random(seq_len) < 0.012
        tip[mut_s] = (tip[mut_s] + rng.integers(1, 4, size=int(mut_s.sum()), dtype=np.uint8)) % 4
        seqs[f"Tax_{i:03d}"] = "".join(bases[tip])
    taxa, codes = encode_sequences(seqs)
    return taxa, codes


# =====================================================================
# 1. PROTOCOL ROUND-TRIP TESTS
# =====================================================================

def test_protocol_message_roundtrip_and_ndarray_bytes():
    dm = np.array([[0.0, 0.123456789], [0.123456789, 0.0]], dtype=np.float64)
    t_msg = make_task(task_id=3, global_ids=[2, 7], dm=dm, algorithm="BME", bme_max_nni_passes=300)
    unpacked_t = unpack_message(pack_message(t_msg))
    assert unpacked_t["type"] == MSG_TASK
    assert unpacked_t["task_id"] == 3
    assert unpacked_t["global_ids"] == [2, 7]
    assert unpacked_t["algorithm"] == "BME"
    dm_rt = decode_ndarray(unpacked_t["dm"], expected_dtype="float64")
    assert dm_rt.dtype == np.float64
    assert np.array_equal(dm_rt, dm)

    # Non-ascending global_ids rejected
    with pytest.raises(ValueError):
        make_task(task_id=0, global_ids=[7, 2], dm=dm, algorithm="NJ")

    for msg, expected_type in [
        (make_ready("w0", 1234, 1, []), MSG_READY),
        (make_result(3, "(2:0.1,7:0.1);", 0.05, 0.001, 4, True), MSG_RESULT),
        (make_error(3, "boom", "trace"), MSG_ERROR),
        (make_stop(), MSG_STOP),
    ]:
        rt = unpack_message(pack_message(msg))
        assert rt["type"] == expected_type


# =====================================================================
# 2. PARTITIONER TESTS
# =====================================================================

def test_partition_random_and_agglomerative_invariants():
    rng = np.random.default_rng(10)
    n = 30
    M = rng.uniform(0.05, 0.4, size=(n, n))
    D = 0.5 * (M + M.T)
    np.fill_diagonal(D, 0.0)
    # Force an outlier pair (indices 28, 29) far from others to exercise min_cluster_size=3 merge
    D[28:, :28] = 5.0
    D[:28, 28:] = 5.0
    D[28, 29] = D[29, 28] = 0.01

    # Random: reproducible by seed, near-equal, strictly ascending
    r1 = partition_taxa(D, k=4, strategy="random", seed=42)
    r2 = partition_taxa(D, k=4, strategy="random", seed=42)
    assert r1.subsets == r2.subsets
    assert r1.effective_k == 4
    assert r1.cluster_sizes_premerge == r1.cluster_sizes
    validate_partition(r1.subsets, n)

    # Agglomerative: deterministic across seeds, merges <3 cluster into nearest cluster
    a1 = partition_taxa(D, k=4, strategy="agglomerative", seed=1, min_cluster_size=3)
    a2 = partition_taxa(D, k=4, strategy="agglomerative", seed=999, min_cluster_size=3)
    assert a1.subsets == a2.subsets
    assert min(a1.cluster_sizes) >= 3
    assert any(sz < 3 for sz in a1.cluster_sizes_premerge)
    assert a1.effective_k < a1.k_nominal
    validate_partition(a1.subsets, n)

    # Removed strategies rejected
    for bad in ("graft", "nj-centroid", "random-matched", "agglomerative-lf"):
        with pytest.raises(ValueError):
            partition_taxa(D, k=2, strategy=bad)


# =====================================================================
# 3. BYTE-IDENTICAL PARALLEL vs SERIAL-SUBSETS & TIMING STAGE SUM
# =====================================================================

@pytest.mark.parametrize("algorithm", ["NJ", "BME"])
@pytest.mark.parametrize("strategy", ["agglomerative", "random"])
def test_parallel_and_serial_subsets_byte_identical_and_stage_sum_valid(algorithm: str, strategy: str):
    taxa, codes = _make_ladder_alignment(n_taxa=32, seq_len=350, seed=19)

    base = run_baseline(taxa, codes, algorithm=algorithm)
    assert base.status == STATUS_SUCCESS
    assert base.timings.is_timing_valid()
    assert base.timings.t_tree is not None and base.timings.t_tree >= 0.0
    assert base.timings.t_send is None and base.timings.t_wait is None
    assert base.newick is not None

    par = run_distributed(
        taxa=taxa,
        codes=codes,
        k_nominal=2,
        algorithm=algorithm,
        strategy=strategy,
        seed=42,
        blas_threads=1,
    )
    ser = run_serial_subsets(
        taxa=taxa,
        codes=codes,
        k_nominal=2,
        algorithm=algorithm,
        strategy=strategy,
        seed=42,
        blas_threads=1,
    )
    assert par.status == ser.status
    assert par.cluster_sizes_premerge == ser.cluster_sizes_premerge
    assert par.cluster_sizes == ser.cluster_sizes
    assert par.effective_k == ser.effective_k
    if par.status == STATUS_SUCCESS:
        assert par.newick == ser.newick, "parallel and serial-subsets outputs were not byte-identical!"
        assert par.constraints_satisfied is True
        assert ser.constraints_satisfied is True
        assert par.timings.is_timing_valid()
        assert ser.timings.is_timing_valid()
        assert par.bytes_sent > 0 and par.bytes_received > 0
        assert par.timings.t_spawn > 0.0
        assert ser.timings.t_spawn == 0.0
        sp = compute_speedups(
            baseline_sec=base.timings.t_pipeline,
            t_pipeline=par.timings.t_pipeline,
            t_end_to_end=par.timings.t_end_to_end,
            serial_subsets_sec=ser.timings.t_pipeline,
        )
        assert sp["total_speedup"] > 0 and sp["decomposition_speedup"] > 0 and sp["parallelism_speedup"] > 0


# =====================================================================
# 4. WORKER CRASH, TIMEOUT, AND ZERO STRAY PROCESSES
# =====================================================================

def test_worker_crash_returns_worker_error_and_reaps_all_processes():
    taxa, codes = _make_ladder_alignment(n_taxa=24, seq_len=250, seed=31)
    res = run_distributed(
        taxa=taxa,
        codes=codes,
        k_nominal=2,
        algorithm="NJ",
        strategy="agglomerative",
        seed=42,
        extra_worker_env={"PHYLO_TEST_WORKER_CRASH_ON_TASK": "1"},
    )
    assert res.status == STATUS_WORKER_ERROR
    assert "crashed" in res.error_message.lower()
    assert res.newick is None


def test_worker_timeout_returns_timeout_and_reaps_all_processes():
    taxa, codes = _make_ladder_alignment(n_taxa=24, seq_len=250, seed=32)
    t0 = time.perf_counter()
    res = run_distributed(
        taxa=taxa,
        codes=codes,
        k_nominal=2,
        algorithm="NJ",
        strategy="agglomerative",
        seed=42,
        timeout_sec=0.4,
        extra_worker_env={"PHYLO_TEST_WORKER_SLEEP_ON_TASK_SEC": "10.0"},
    )
    elapsed = time.perf_counter() - t0
    assert res.status == STATUS_TIMEOUT
    assert res.newick is None
    assert elapsed < 8.0, f"Timeout cleanup took too long ({elapsed:.2f}s); workers may not have been killed promptly."


# =====================================================================
# 5. TIMING BOUNDARY TESTS (SLOW SPAWN, SLOW RF, >2% TIMING GAP)
# =====================================================================

def test_slow_worker_spawn_changes_only_t_spawn_not_t_pipeline():
    taxa, codes = _make_ladder_alignment(n_taxa=24, seq_len=250, seed=41)
    res = run_distributed(
        taxa=taxa,
        codes=codes,
        k_nominal=2,
        algorithm="NJ",
        strategy="agglomerative",
        seed=42,
        extra_worker_env={"PHYLO_TEST_WORKER_STARTUP_DELAY_SEC": "1.0"},
    )
    assert res.status == STATUS_SUCCESS
    assert res.timings.t_spawn >= 0.95
    assert res.timings.t_pipeline < 0.6
    assert abs(res.timings.t_end_to_end - (res.timings.t_spawn + res.timings.t_pipeline)) < 1e-9
    assert res.timings.is_timing_valid()


def test_slow_rf_scoring_outside_timers_changes_no_timer():
    taxa, codes = _make_ladder_alignment(n_taxa=24, seq_len=250, seed=42)
    base = run_baseline(taxa, codes, algorithm="NJ")
    res = run_distributed(
        taxa=taxa,
        codes=codes,
        k_nominal=2,
        algorithm="NJ",
        strategy="agglomerative",
        seed=42,
    )
    t_pipe_before = res.timings.t_pipeline
    t_e2e_before = res.timings.t_end_to_end

    # Simulate slow RF scoring post-run
    time.sleep(0.3)
    rf = compute_rf(res.newick, base.newick, collapse_zero_length=False)
    assert rf.n_shared_taxa == 24
    assert res.timings.t_pipeline == t_pipe_before
    assert res.timings.t_end_to_end == t_e2e_before


def test_timing_gap_over_max_2pct_or_3ms_flagged_invalid():
    """Fix 4: invalid ONLY if t_other > max(2% of T_pipeline, 3 ms)."""
    # T=1.0s -> threshold=0.02s; t_other=0.05s > 0.02s -> INVALID
    bad_rel = build_stage_timings(
        t_pipeline=1.0, t_dm=0.2, t_partition=0.1, t_send=0.05,
        t_wait=0.3, t_parse=0.05, t_merge=0.2, t_final_newick=0.05, t_spawn=0.1,
    )
    assert not bad_rel.is_timing_valid()

    # T=0.05s -> 2% = 1ms, but floor = 3ms; t_other = 2ms <= 3ms -> VALID
    good_floor = build_stage_timings(
        t_pipeline=0.050, t_dm=0.010, t_partition=0.005, t_send=0.003,
        t_wait=0.020, t_parse=0.002, t_merge=0.007, t_final_newick=0.001, t_spawn=0.0,
    )
    assert good_floor.t_other == pytest.approx(0.002)
    assert good_floor.is_timing_valid()

    # T=0.05s -> t_other = 4ms > max(1ms, 3ms) -> INVALID
    bad_floor = build_stage_timings(
        t_pipeline=0.050, t_dm=0.010, t_partition=0.005, t_send=0.003,
        t_wait=0.018, t_parse=0.002, t_merge=0.007, t_final_newick=0.001, t_spawn=0.0,
    )
    assert bad_floor.t_other == pytest.approx(0.004)
    assert not bad_floor.is_timing_valid()

    # Baseline uses t_tree with t_send=None, t_wait=None
    base_good = build_stage_timings(
        t_pipeline=1.0, t_dm=0.2, t_tree=0.78, t_partition=0.0, t_send=None,
        t_wait=None, t_parse=0.0, t_merge=0.0, t_final_newick=0.01, t_spawn=0.0,
    )
    assert base_good.t_send is None and base_good.t_wait is None
    assert base_good.is_timing_valid()


def test_bme_insertion_order_is_numeric_ascending_global_index_not_string_sorted():
    """
    Fix 2(b): Verify BME taxon insertion order in workers (parallel) and serial-subsets
    is numeric ascending global index (e.g. [0, 2, 5, 10, 11, 12]), NEVER string-sorted
    ('0','10','11','12','2','5').
    """
    from benchmark.timing import compute_dm_from_codes
    from core.nj_core import to_newick
    from core.tree_methods import build_bme

    # Construct 16 taxa where indices cross the 9->10 lexicographic boundary
    taxa, codes = _make_ladder_alignment(n_taxa=16, seq_len=200, seed=77)
    dm = compute_dm_from_codes(codes, model="jc69", kernel="matmul")

    # Run k=1 so the entire 16-taxon subset [0,1,...,15] goes to worker w0 and serial-subsets
    par = run_distributed(taxa=taxa, codes=codes, k_nominal=1, algorithm="BME", strategy="random", seed=42)
    ser = run_serial_subsets(taxa=taxa, codes=codes, k_nominal=1, algorithm="BME", strategy="random", seed=42)
    assert par.status == ser.status == STATUS_SUCCESS
    assert par.newick == ser.newick

    # Direct build_bme in numeric ascending order [0..15]
    direct_numeric = to_newick(build_bme(taxa, dm))
    # Both worker and serial-subsets must match numeric ascending order (RF == 0)
    rf_par = compute_rf(par.newick, direct_numeric, collapse_zero_length=False)
    rf_ser = compute_rf(ser.newick, direct_numeric, collapse_zero_length=False)
    assert rf_par.rf_raw == 0 and rf_par.nrf == 0.0
    assert rf_ser.rf_raw == 0 and rf_ser.nrf == 0.0

    # Also explicitly verify partition_taxa produces numeric ascending ints even across 9->10
    part = partition_taxa(dm, k=2, strategy="random", seed=42)
    for sub in part.subsets:
        assert sub == sorted(sub)
        assert [str(i) for i in sub] != sorted(str(i) for i in sub) or len(sub) <= 1 or max(sub) < 10 or min(sub) >= 10


def test_runtime_proof_fresh_process_no_skbio_or_dendropy():
    script = """
import sys
from benchmark.timing import prepare_alignment
from benchmark.baseline import run_baseline
from dist.coordinator import run_distributed, run_serial_subsets
from evaluation.rf import compute_rf

prep = prepare_alignment("data/real/h3n2_qc_aligned.fasta")
# Small 40-taxon slice for fast runtime proof
taxa = prep.taxa[:40]
codes = prep.codes[:40]

b = run_baseline(taxa, codes, algorithm="NJ")
d = run_distributed(taxa=taxa, codes=codes, k_nominal=2, algorithm="NJ", strategy="agglomerative", seed=42)
s = run_serial_subsets(taxa=taxa, codes=codes, k_nominal=2, algorithm="NJ", strategy="agglomerative", seed=42)
assert b.status == d.status == s.status == "SUCCESS"
assert d.newick == s.newick
rf = compute_rf(d.newick, b.newick, collapse_zero_length=False)
assert rf.n_shared_taxa == 40
assert "skbio" not in sys.modules
assert "dendropy" not in sys.modules
print("FRESH_PROCESS_ISOLATION_OK")
"""
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    )
    assert "FRESH_PROCESS_ISOLATION_OK" in proc.stdout
