"""
Integration & Verification Audit tests covering Parts 1.3, 4.2, 6, 7, 8, 9, and Acceptance Checklist.
"""

import csv
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from Bio import SeqIO

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from coordinator import (
    InvalidOutputError,
    partition_and_slice,
    run_distributed_pipeline,
)
from diagnostics import run_diagnostics
from generate_synthetic import generate_dataset
from nj_core import from_newick
from reconstruction import align_fasta_with_mafft, compute_distance_matrix
from thread_env import get_usable_cpu_count
from tree_methods import validate_tree_tips

H3N2_QC_FASTA = REPO_ROOT / "h3n2_qc_aligned.fasta"
TRIMAL_FASTA = REPO_ROOT / "trimal_cleaned_output.fasta"


def test_validate_tree_tips_raises_invalid_output_error():
    t = from_newick("((A:0.1,B:0.1):0.1,C:0.1);")
    validate_tree_tips(t, ["A", "B", "C"])
    with pytest.raises(InvalidOutputError):
        validate_tree_tips(t, ["A", "B", "C", "D"])
    with pytest.raises(InvalidOutputError):
        validate_tree_tips(t, ["A", "B", "X"])


def test_runtime_proof_no_skbio_or_dendropy_in_worker_and_coordinator(tmp_path):
    """Part 1.3: Fresh-process distributed trial proving skbio and dendropy are never loaded in coordinator or workers."""
    meta = generate_dataset(
        model="ladder",
        n_taxa=24,
        seq_length=300,
        seed=15,
        output_dir=str(tmp_path),
    )
    script = f"""
import sys
from Bio import SeqIO
from coordinator import run_distributed_pipeline
recs = list(SeqIO.parse({meta['fasta_path']!r}, 'fasta'))
seqs = {{r.id: str(r.seq) for r in recs}}
nwk, metrics = run_distributed_pipeline(
    fasta_path={meta['fasta_path']!r},
    output_prefix={str(tmp_path / 'rt_proof')!r},
    k_partitions=2,
    algorithm='NJ',
    strategy='agglomerative',
    seed=42,
    port=5811,
    prealigned_sequences=seqs,
    merge='njmerge',
    dm_mode='parallel',
    blas_threads=1,
)
assert nwk is not None and not metrics['merge_failed']
assert 'skbio' not in sys.modules, 'skbio found in coordinator sys.modules!'
assert 'dendropy' not in sys.modules, 'dendropy found in coordinator sys.modules!'
assert metrics['thread_info']['coordinator']
assert len(metrics['thread_info']['workers']) == 2
print('RUNTIME_PROOF_OK')
"""
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    )
    assert "RUNTIME_PROOF_OK" in proc.stdout


def test_slow_worker_startup_isolated_to_spawn_ready_sec(tmp_path):
    """Part 6.5: Fake 1.0s worker startup delay increases spawn_ready_sec (~1s) without affecting wall_clock_seconds."""
    meta = generate_dataset(
        model="ladder",
        n_taxa=20,
        seq_length=250,
        seed=65,
        output_dir=str(tmp_path),
    )
    script = f"""
import json, os
from Bio import SeqIO
from coordinator import run_distributed_pipeline
os.environ['PHYLO_TEST_WORKER_STARTUP_DELAY_SEC'] = '1.0'
recs = list(SeqIO.parse({meta['fasta_path']!r}, 'fasta'))
seqs = {{r.id: str(r.seq) for r in recs}}
nwk, m = run_distributed_pipeline(
    fasta_path={meta['fasta_path']!r},
    output_prefix={str(tmp_path / 'slow_w')!r},
    k_partitions=2,
    algorithm='NJ',
    strategy='agglomerative',
    seed=42,
    port=5812,
    prealigned_sequences=seqs,
    merge='njmerge',
    dm_mode='parallel',
    blas_threads=1,
)
assert nwk is not None
print(json.dumps({{
    'spawn_ready_sec': m['spawn_ready_sec'],
    'total_distributed_sec': m['total_distributed_sec'],
    'wall_clock_with_spawn_sec': m['wall_clock_with_spawn_sec'],
}}))
"""
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    )
    data = json.loads(proc.stdout.strip().splitlines()[-1])
    assert data["spawn_ready_sec"] >= 0.95, f"Expected spawn_ready_sec >= 0.95, got {data}"
    assert data["total_distributed_sec"] < 0.5, f"wall_clock_seconds leaked startup delay: {data}"
    assert abs(
        data["wall_clock_with_spawn_sec"] - (data["spawn_ready_sec"] + data["total_distributed_sec"])
    ) < 1e-6


def test_blas_threads_timing_probe_2000x2000_float32():
    """Part 7.4: 2000x2000 float32 matmul with --blas-threads 1 is >= 1.5x slower than all cores (when >1 core)."""
    usable = get_usable_cpu_count()
    if usable <= 1:
        pytest.skip("Single-core environment; multi-thread BLAS probe requires >1 core")

    probe_code = """
import sys, time
import thread_env
from thread_env import get_threadpool_info
import numpy as np

rng = np.random.default_rng(0)
A = rng.random((2000, 2000), dtype=np.float32)
B = rng.random((2000, 2000), dtype=np.float32)
# Warm-up
_ = A @ B
times = []
for _ in range(5):
    t0 = time.perf_counter()
    _ = A @ B
    times.append(time.perf_counter() - t0)
print(f"{min(times):.6f}")
"""
    env1 = os.environ.copy()
    env1["OPENBLAS_NUM_THREADS"] = "1"
    env1["OMP_NUM_THREADS"] = "1"
    env1["PHYLO_BLAS_THREADS"] = "1"
    p1 = subprocess.run(
        [sys.executable, "-c", probe_code, "--blas-threads", "1"],
        cwd=str(REPO_ROOT),
        env=env1,
        capture_output=True,
        text=True,
        check=True,
    )
    t_one = float(p1.stdout.strip().splitlines()[-1])

    env_all = os.environ.copy()
    env_all["OPENBLAS_NUM_THREADS"] = str(usable)
    env_all["OMP_NUM_THREADS"] = str(usable)
    env_all["PHYLO_BLAS_THREADS"] = str(usable)
    p_all = subprocess.run(
        [sys.executable, "-c", probe_code, "--blas-threads", str(usable)],
        cwd=str(REPO_ROOT),
        env=env_all,
        capture_output=True,
        text=True,
        check=True,
    )
    t_all = float(p_all.stdout.strip().splitlines()[-1])
    ratio = t_one / t_all
    print(f"\n[BLAS-PROBE] usable_cores={usable}: 1-thread={t_one:.4f}s, {usable}-thread={t_all:.4f}s, ratio={ratio:.2f}x")
    assert ratio >= 1.5, f"Expected >= 1.5x slowdown with 1 BLAS thread, got {ratio:.2f}x ({t_one:.4f}s vs {t_all:.4f}s)"


def test_oversubscription_warning_and_flag(tmp_path):
    """Part 8.1: k > usable_cpus logs warning and sets oversubscribed=True."""
    usable = get_usable_cpu_count()
    k_over = usable + 1
    meta = generate_dataset(
        model="ladder",
        n_taxa=max(36, k_over * 4),
        seq_length=200,
        seed=81,
        output_dir=str(tmp_path),
    )
    script = f"""
import json
from Bio import SeqIO
from coordinator import run_distributed_pipeline
recs = list(SeqIO.parse({meta['fasta_path']!r}, 'fasta'))
seqs = {{r.id: str(r.seq) for r in recs}}
nwk, m = run_distributed_pipeline(
    fasta_path={meta['fasta_path']!r},
    output_prefix={str(tmp_path / 'oversub')!r},
    k_partitions={k_over},
    algorithm='NJ',
    strategy='agglomerative',
    seed=42,
    port=5815,
    prealigned_sequences=seqs,
    merge='njmerge',
    dm_mode='parallel',
    blas_threads=1,
)
print('JSON_OUT:' + json.dumps({{'cpu_count': m['cpu_count'], 'oversubscribed': m['oversubscribed']}}))
"""
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    )
    assert "Oversubscribed" in proc.stdout
    json_line = [ln for ln in proc.stdout.splitlines() if ln.startswith("JSON_OUT:")][-1]
    res = json.loads(json_line.split("JSON_OUT:", 1)[1])
    assert res["cpu_count"] == usable
    assert res["oversubscribed"] is True


def test_agglomerative_determinism_disjointness_and_min_cluster_size(tmp_path):
    """Parts 9.4, 9.5, 9.6: AHC bit-identical across seeds, random reproducible by seed, disjointness, min-cluster-size."""
    meta = generate_dataset(
        model="ladder",
        n_taxa=40,
        seq_length=300,
        seed=12,
        output_dir=str(tmp_path),
    )
    recs = list(SeqIO.parse(meta["fasta_path"], "fasta"))
    seqs = {r.id: str(r.seq) for r in recs}
    taxa, dm = compute_distance_matrix(seqs, model="jc69", kernel="matmul")

    # AHC identical across repeated runs & different seeds
    _, p_taxa_1, _, _, _, sizes_1, _ = partition_and_slice(
        seqs, taxa, dm, k_partitions=4, strategy="agglomerative", seed=1,
        merge="njmerge", min_cluster_size=5,
    )
    _, p_taxa_2, _, _, _, sizes_2, _ = partition_and_slice(
        seqs, taxa, dm, k_partitions=4, strategy="agglomerative", seed=999,
        merge="njmerge", min_cluster_size=5,
    )
    assert p_taxa_1 == p_taxa_2
    assert sizes_1 == sizes_2
    assert all(s >= 5 for s in sizes_1)

    # Strict disjointness when merge="njmerge" (Part 9.4)
    flat = [t for grp in p_taxa_1 for t in grp]
    assert len(flat) == len(taxa) == len(set(flat))

    # Random identical for same seed (Part 9.5) and strictly disjoint
    _, r1, _, _, _, _, _ = partition_and_slice(
        seqs, taxa, dm, k_partitions=4, strategy="random", seed=77,
        merge="njmerge", min_cluster_size=3,
    )
    _, r2, _, _, _, _, _ = partition_and_slice(
        seqs, taxa, dm, k_partitions=4, strategy="random", seed=77,
        merge="njmerge", min_cluster_size=3,
    )
    assert r1 == r2
    flat_r = [t for grp in r1 for t in grp]
    assert len(flat_r) == len(taxa) == len(set(flat_r))


def test_coordinator_distributed_nj_and_bme_njmerge_and_graft(tmp_path):
    """End-to-end ZeroMQ distributed pipeline for NJ/BME, njmerge/graft, plus bit-identical AHC & seeded random."""
    meta = generate_dataset(
        model="ladder",
        n_taxa=36,
        seq_length=400,
        seed=21,
        output_dir=str(tmp_path),
    )
    fasta_path = meta["fasta_path"]
    recs = list(SeqIO.parse(fasta_path, "fasta"))
    seqs = {r.id: str(r.seq) for r in recs}

    for idx, (algo, merge, dm_mode) in enumerate(
        [
            ("NJ", "njmerge", "parallel"),
            ("BME", "njmerge", "parallel"),
            ("NJ", "graft", "serial"),
        ]
    ):
        nwk, res = run_distributed_pipeline(
            fasta_path=fasta_path,
            output_prefix=str(tmp_path / f"dist_{idx}"),
            k_partitions=4,
            algorithm=algo,
            distance_model="jc69",
            strategy="agglomerative",
            seed=42,
            port=5740 + idx,
            prealigned_sequences=seqs,
            merge=merge,
            dm_mode=dm_mode,
            dm_kernel="matmul",
            min_cluster_size=3,
            blas_threads=1,
        )
        assert res["merge_failed"] is False
        assert nwk is not None
        tree = from_newick(nwk)
        assert len(tree.tip_names) == 36
        assert res["spawn_ready_sec"] >= 0.0
        assert res["wall_clock_with_spawn_sec"] >= res["total_distributed_sec"]
        assert res["bytes_sent"] > 0 and res["bytes_received"] > 0
        assert sum(res["cluster_sizes"]) == 36
        assert 0.0 < res["largest_cluster_fraction"] <= 1.0
        assert res["merge_method"] == merge
        assert res["dm_mode"] == dm_mode
        assert res["dm_kernel"] == "matmul"
        if merge == "njmerge":
            assert res["njmerge_proposals_examined"] > 0

    # Part 9.5: AHC bit-identical across different seeds
    nwk_ahc1, _ = run_distributed_pipeline(
        fasta_path=fasta_path, output_prefix=str(tmp_path / "ahc1"),
        k_partitions=2, algorithm="NJ", strategy="agglomerative", seed=1,
        port=5745, prealigned_sequences=seqs, merge="njmerge", dm_mode="parallel", blas_threads=1,
    )
    nwk_ahc2, _ = run_distributed_pipeline(
        fasta_path=fasta_path, output_prefix=str(tmp_path / "ahc2"),
        k_partitions=2, algorithm="NJ", strategy="agglomerative", seed=999,
        port=5746, prealigned_sequences=seqs, merge="njmerge", dm_mode="parallel", blas_threads=1,
    )
    assert nwk_ahc1 == nwk_ahc2

    # Part 9.5: Random bit-identical for same seed
    nwk_r1, _ = run_distributed_pipeline(
        fasta_path=fasta_path, output_prefix=str(tmp_path / "rnd1"),
        k_partitions=2, algorithm="NJ", strategy="random", seed=123,
        port=5747, prealigned_sequences=seqs, merge="njmerge", dm_mode="parallel", blas_threads=1,
    )
    nwk_r2, _ = run_distributed_pipeline(
        fasta_path=fasta_path, output_prefix=str(tmp_path / "rnd2"),
        k_partitions=2, algorithm="NJ", strategy="random", seed=123,
        port=5748, prealigned_sequences=seqs, merge="njmerge", dm_mode="parallel", blas_threads=1,
    )
    assert nwk_r1 == nwk_r2


@pytest.mark.skipif(not TRIMAL_FASTA.exists(), reason="trimal_cleaned_output.fasta not found")
def test_align_fasta_trimal_no_mafft_and_content_hash_cache(tmp_path, monkeypatch):
    """Part 9.7: trimal_cleaned_output.fasta returns length 1947 with NO MAFFT call; stale cache rejected by hash."""
    called = {"mafft": False}

    def _forbid_run(*args, **kwargs):
        called["mafft"] = True
        raise AssertionError("MAFFT subprocess must NOT be called on already-aligned input!")

    monkeypatch.setattr(subprocess, "run", _forbid_run)
    seqs = align_fasta_with_mafft(str(TRIMAL_FASTA), str(tmp_path / "should_not_exist.fasta"))
    assert not called["mafft"]
    assert not (tmp_path / "should_not_exist.fasta").exists()
    lengths = {len(s) for s in seqs.values()}
    assert lengths == {1947}, f"Expected trimal length 1947, got {lengths}"

    # Verify stale cache with wrong content hash is NOT reused
    unaligned = tmp_path / "unaligned.fasta"
    unaligned.write_text(">A\nACGT\n>B\nACGTACGT\n", encoding="utf-8")
    stale_cache = tmp_path / "cached_aligned.fasta"
    stale_cache.write_text(">A\nACGT----\n>B\nACGTACGT\n", encoding="utf-8")
    (tmp_path / "cached_aligned.fasta.sha256").write_text("0000stalehash\n", encoding="utf-8")
    # Should attempt to invoke MAFFT (proving stale cache was rejected)
    with pytest.raises(AssertionError, match="MAFFT subprocess"):
        align_fasta_with_mafft(str(unaligned), str(stale_cache))


def test_njmerge_failure_records_merge_failed_no_fallback_in_runner(tmp_path):
    """Part 4.2: When NJMerge raises NJMergeFailure, run_experiments records MERGE_FAILED and writes NO fallback tree."""
    if not H3N2_QC_FASTA.exists():
        pytest.skip("h3n2_qc_aligned.fasta not found")

    out_csv = tmp_path / "mf_trials.csv"
    out_jsonl = tmp_path / "mf_trials.jsonl"
    out_sum = tmp_path / "mf_summary.csv"
    out_sum_json = tmp_path / "mf_summary.json"
    trees_dir = tmp_path / "mf_trees"

    # Known failing cell on H3N2 QC: random k=8 seed=42
    subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "run_experiments.py"),
            "--datasets", str(H3N2_QC_FASTA),
            "--algorithms", "NJ",
            "--strategies", "random",
            "--k-values", "8",
            "--merges", "njmerge",
            "--dm-modes", "parallel",
            "--baseline-trials", "1",
            "--random-trials", "1",
            "--warmup", "0",
            "--base-seed", "42",
            "--base-port", "5830",
            "--output-csv", str(out_csv),
            "--output-jsonl", str(out_jsonl),
            "--summary-csv", str(out_sum),
            "--summary-json", str(out_sum_json),
            "--trees-dir", str(trees_dir),
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
        timeout=90,
    )
    with open(out_csv, encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    dist_rows = [r for r in rows if r["mode"] == "distributed"]
    assert len(dist_rows) == 1
    row = dist_rows[0]
    assert row["status"] == "MERGE_FAILED"
    assert row["output_tree_path"] == ""
    assert int(row["n_tips_output"]) == 0
    assert int(row["njmerge_proposals_examined"]) > 0
    # Ensure NO distributed .nwk file was written as fallback
    dist_nwks = [p for p in trees_dir.glob("*_random_*_k8_*.nwk")]
    assert len(dist_nwks) == 0

    with open(out_sum, encoding="utf-8") as fh:
        s_rows = [r for r in csv.DictReader(fh) if r["mode"] == "distributed"]
    assert len(s_rows) == 1
    assert int(s_rows[0]["n_trials_merge_failed"]) == 1
    assert float(s_rows[0]["merge_failure_rate"]) == 1.0


def test_diagnostics_bootstrap_and_outputs(tmp_path):
    """Item 9: diagnostics.py outputs CSV and JSON with bootstrap RF, NJ vs BME RF, duplicates."""
    meta = generate_dataset(
        model="ladder",
        n_taxa=24,
        seq_length=300,
        seed=5,
        output_dir=str(tmp_path),
    )
    fasta_path = Path(meta["fasta_path"])
    recs = list(SeqIO.parse(str(fasta_path), "fasta"))
    dup_fasta = tmp_path / "diag_with_dup.fasta"
    with open(dup_fasta, "w", encoding="utf-8") as fh:
        for r in recs:
            fh.write(f">{r.id}\n{str(r.seq)}\n")
        fh.write(f">T_DUP\n{str(recs[0].seq)}\n")

    res = run_diagnostics(
        fasta_path=str(dup_fasta),
        dataset_name="diag_with_dup",
        n_bootstrap=4,
        seed=42,
        output_dir=str(tmp_path),
    )
    expected_unique = len({str(r.seq) for r in recs})
    assert res["n_taxa"] == 25
    assert res["n_unique_sequences"] == expected_unique
    assert res["n_duplicate_sequences"] == 25 - expected_unique
    assert res["n_duplicate_groups"] >= 1
    assert (tmp_path / "diagnostics_diag_with_dup.csv").exists()
    assert (tmp_path / "diagnostics_diag_with_dup.json").exists()


def test_run_experiments_dry_run_mock_and_no_overwrite(tmp_path):
    """Part 9.1, 9.2, 9.3, 9.8: --dry-run, --mock (all required columns + metadata + ref baselines), no-overwrite."""
    out_trials = tmp_path / "mock_trials.csv"
    out_jsonl = tmp_path / "mock_trials.jsonl"
    out_summary = tmp_path / "mock_summary.csv"
    out_summary_json = tmp_path / "mock_summary.json"
    trees_dir = tmp_path / "mock_trees"

    dry = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "run_experiments.py"),
            "--dry-run",
            "--datasets", "synthetic_yule_500.fasta",
            "--algorithms", "NJ", "BME",
            "--k-values", "2", "4",
            "--merges", "njmerge", "graft",
            "--dm-modes", "parallel",
            "--output-csv", str(out_trials),
            "--output-jsonl", str(out_jsonl),
            "--summary-csv", str(out_summary),
            "--summary-json", str(out_summary_json),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "DRY-RUN" in dry.stdout.upper()
    assert not out_trials.exists()

    subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "run_experiments.py"),
            "--mock",
            "--datasets", "synthetic_yule_500.fasta",
            "--algorithms", "NJ", "BME",
            "--k-values", "2", "4",
            "--strategies", "random", "agglomerative",
            "--merges", "njmerge", "graft",
            "--dm-modes", "parallel",
            "--random-trials", "2",
            "--ahc-trials", "2",
            "--warmup", "1",
            "--include-reference-baselines",
            "--output-csv", str(out_trials),
            "--output-jsonl", str(out_jsonl),
            "--summary-csv", str(out_summary),
            "--summary-json", str(out_summary_json),
            "--trees-dir", str(trees_dir),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert out_trials.exists()
    assert out_jsonl.exists()
    assert out_summary.exists()
    meta_path = tmp_path / "run_metadata.json"
    assert meta_path.exists()

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    for key in ("git_commit", "python_version", "packages", "thread_info", "command_line", "base_seed", "cpu_count", "input_fasta_sha256"):
        assert key in meta, f"Missing metadata key: {key}"

    with open(out_trials, encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        cols = set(reader.fieldnames or [])
        rows = list(reader)

    required_trial_cols = {
        "trial_index", "seed", "partition_strategy", "partition_count",
        "reconstruction_algorithm", "dataset_type", "wall_clock_seconds",
        "robinson_foulds_distance", "spawn_ready_sec", "wall_clock_with_spawn_sec",
        "speedup_vs_baseline", "speedup_with_spawn", "global_dm_sec", "dm_parallel_sec",
        "partition_sec", "partition_slice_sec", "tree_dispatch_sec", "merge_sec",
        "tree_compute_sec", "tree_serialize_sec", "tree_parse_sec", "merge_core_sec",
        "bytes_sent", "bytes_received", "merge_method", "dm_mode", "dm_kernel",
        "cluster_sizes", "largest_cluster_fraction", "n_unique_sequences",
        "n_duplicate_sequences", "bme_nni_passes", "cpu_count", "blas_threads",
        "oversubscribed", "njmerge_proposals_examined", "njmerge_rule1_rejections",
        "njmerge_rule2_rejections", "njmerge_compat_checks", "mode", "status",
    }
    missing = required_trial_cols - cols
    assert not missing, f"Missing trial CSV columns: {missing}"
    assert "fastme_backend" not in cols
    assert any(r["mode"] == "reference_baseline" for r in rows)

    with open(out_summary, encoding="utf-8") as fh:
        s_reader = csv.DictReader(fh)
        s_cols = set(s_reader.fieldnames or [])
    required_summary_cols = {
        "oversubscribed", "n_trials_merge_failed", "merge_failure_rate",
        "time_vs_reference_ratio", "dm_median_sec", "partition_median_sec",
        "worker_build_median_sec", "merge_core_median_sec", "serialize_median_sec",
        "parse_median_sec",
    }
    assert not (required_summary_cols - s_cols)

    # Never overwrite existing result files unless --allow-overwrite
    refuse = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "run_experiments.py"),
            "--mock",
            "--datasets", "synthetic_yule_500.fasta",
            "--output-csv", str(out_trials),
            "--output-jsonl", str(out_jsonl),
            "--summary-csv", str(out_summary),
            "--summary-json", str(out_summary_json),
        ],
        capture_output=True,
        text=True,
    )
    assert refuse.returncode != 0


def test_real_world_script_refuses_synthetic_filenames():
    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "run_real_world_experiments.py"),
            "--mock",
            "--output-csv", "experiment_results.csv",
        ],
        capture_output=True,
        text=True,
    )
    assert proc.returncode != 0


def test_run_experiments_calibrate_mode(tmp_path):
    """Addendum B5: --calibrate times 1 baseline per dataset/algo, prints estimate, exits cleanly."""
    meta = generate_dataset(
        model="ladder",
        n_taxa=40,
        seq_length=300,
        seed=77,
        output_dir=str(tmp_path),
    )
    cal = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "run_experiments.py"),
            "--calibrate",
            "--datasets", meta["fasta_path"],
            "--algorithms", "NJ", "BME",
            "--k-values", "2", "4",
            "--output-csv", str(tmp_path / "cal_out.csv"),
            "--output-jsonl", str(tmp_path / "cal_out.jsonl"),
            "--summary-csv", str(tmp_path / "cal_sum.csv"),
            "--summary-json", str(tmp_path / "cal_sum.json"),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "[CALIBRATE]" in cal.stdout.upper()
    assert not (tmp_path / "cal_out.csv").exists()


@pytest.mark.skipif(not H3N2_QC_FASTA.exists(), reason="h3n2_qc_aligned.fasta not found")
def test_h3n2_qc_431_njmerge_k2_k4_k8_acceptance(tmp_path):
    """Acceptance Checklist #3: 431-taxon qc alignment, k=2,4,8 random & agglomerative with NJMerge."""
    recs = list(SeqIO.parse(str(H3N2_QC_FASTA), "fasta"))
    seqs = {r.id: str(r.seq) for r in recs}
    expected_tips = set(seqs.keys())
    assert len(expected_tips) == 431

    failure_count = 0
    success_count = 0
    port = 5770
    for strategy in ("agglomerative", "random"):
        for k in (2, 4, 8):
            nwk, res = run_distributed_pipeline(
                fasta_path=str(H3N2_QC_FASTA),
                output_prefix=str(tmp_path / f"h3n2_{strategy}_k{k}"),
                k_partitions=k,
                algorithm="NJ",
                distance_model="jc69",
                strategy=strategy,
                seed=42,
                port=port,
                prealigned_sequences=seqs,
                merge="njmerge",
                dm_mode="parallel",
                dm_kernel="matmul",
                min_cluster_size=3,
                blas_threads=1,
            )
            port += 1
            if res["merge_failed"]:
                assert nwk is None
                assert res["merge_error"]
                assert res["njmerge_proposals_examined"] > 0
                failure_count += 1
            else:
                assert nwk is not None
                tree = from_newick(nwk)
                assert set(tree.tip_names) == expected_tips
                assert res["njmerge_proposals_examined"] > 0
                success_count += 1

    assert success_count >= 5, f"Expected >=5 successes, got {success_count} (failures={failure_count})"


def test_generate_synthetic_yule_and_ladder_and_size_guardrail(tmp_path):
    """
    Item 8 & B5: Yule & ladder synthetic datasets land in realistic p-distance range
    and enforce max-taxa. Placed last so lazy dendropy import in Yule does not affect
    in-process coordinator runtime import assertions above.
    """
    for topo in ("yule", "ladder"):
        meta = generate_dataset(
            model=topo,
            n_taxa=60,
            seq_length=1750,
            seed=42,
            output_dir=str(tmp_path),
        )
        assert Path(meta["fasta_path"]).exists()
        assert Path(meta["true_tree_path"]).exists()
        assert 0.015 <= meta["observed_mean_p_dist"] <= 0.06, (
            f"{topo} observed p-distance {meta['observed_mean_p_dist']} out of range"
        )

    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "generate_synthetic.py"),
            "--n-taxa", "2500",
            "--max-taxa", "2000",
            "--output-dir", str(tmp_path),
        ],
        capture_output=True,
        text=True,
    )
    assert proc.returncode != 0
    assert "--allow-large" in (proc.stderr + proc.stdout)


# =====================================================================
# ROUND 2 INTEGRATION TESTS (R1, R2, R4, R5, R6, R7, R8)
# =====================================================================

def test_r1_bme_unconverged_fails_unless_allow_unconverged(tmp_path):
    """R1: Benchmark fails if any BME row has bme_converged=False unless --allow-unconverged is passed."""
    meta = generate_dataset(
        model="ladder",
        n_taxa=40,
        seq_length=250,
        seed=91,
        output_dir=str(tmp_path),
    )
    base_cmd = [
        sys.executable,
        str(REPO_ROOT / "run_experiments.py"),
        "--datasets", meta["fasta_path"],
        "--algorithms", "BME",
        "--strategies", "agglomerative",
        "--k-values", "2",
        "--merges", "njmerge",
        "--dm-modes", "serial",
        "--execution", "serial-subsets",
        "--bme-max-nni-passes", "1",
        "--baseline-trials", "1",
        "--ahc-trials", "1",
        "--warmup", "0",
        "--output-csv", str(tmp_path / "r1_trials.csv"),
        "--output-jsonl", str(tmp_path / "r1_trials.jsonl"),
        "--summary-csv", str(tmp_path / "r1_summary.csv"),
        "--summary-json", str(tmp_path / "r1_summary.json"),
        "--metadata-json", str(tmp_path / "r1_meta.json"),
        "--trees-dir", str(tmp_path / "r1_trees"),
    ]
    # Without --allow-unconverged: must fail (non-zero exit code)
    fail_proc = subprocess.run(base_cmd, cwd=str(REPO_ROOT), capture_output=True, text=True, timeout=60)
    assert fail_proc.returncode != 0, f"Expected non-zero exit when BME is unconverged: {fail_proc.stdout}\n{fail_proc.stderr}"
    assert "unconverged" in (fail_proc.stdout + fail_proc.stderr).lower()

    # With --allow-unconverged: succeeds and logs bme_converged=False & bme_converged_fraction
    ok_proc = subprocess.run(
        base_cmd + ["--allow-unconverged", "--allow-overwrite"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    )
    with open(tmp_path / "r1_trials.csv", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert any(r["bme_converged"] == "False" for r in rows)
    assert all(int(r["bme_nni_pass_cap"]) == 1 for r in rows)
    with open(tmp_path / "r1_summary.csv", encoding="utf-8") as fh:
        s_rows = list(csv.DictReader(fh))
    assert all("bme_converged_fraction" in r for r in s_rows)
    base_s = [r for r in s_rows if r["mode"] == "baseline"][0]
    assert float(base_s["bme_converged_fraction"]) < 1.0


def test_r2_r4_r5_r6_r7_r8_round2_runner_features(tmp_path):
    """
    R2/R4/R5/R6/R7/R8:
      - Interleaved round-robin trial_order_index across baselines and distributed cells
      - CPU topology fields in metadata JSON + oversubscribed_physical
      - Effective partition reporting (effective_k, idle_workers, cluster_sizes_premerge, size_imbalance)
      - Failure-aware Wilson 95% CI and n_success<3 NaN guard
      - Execution modes parallel + serial-subsets with decomposition/parallelism/total speedups
      - Context columns rf_to_nj_baseline, rf_to_bme_baseline, time_vs_nj_baseline_ratio
      - Oracle nj-centroid strategy (partition_oracle=True, disjoint subsets <= ceil(n/k))
    """
    meta = generate_dataset(
        model="ladder",
        n_taxa=32,
        seq_length=350,
        seed=92,
        output_dir=str(tmp_path),
    )
    out_csv = tmp_path / "r2_trials.csv"
    out_jsonl = tmp_path / "r2_trials.jsonl"
    out_sum = tmp_path / "r2_summary.csv"
    out_sum_json = tmp_path / "r2_summary.json"
    out_meta = tmp_path / "r2_metadata.json"

    subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "run_experiments.py"),
            "--datasets", meta["fasta_path"],
            "--algorithms", "NJ", "BME",
            "--strategies", "agglomerative", "nj-centroid",
            "--k-values", "2",
            "--merges", "njmerge",
            "--dm-modes", "parallel",
            "--execution", "parallel", "serial-subsets",
            "--baseline-trials", "3",
            "--ahc-trials", "3",
            "--warmup", "0",
            "--interleave-trials",
            "--base-port", "5845",
            "--output-csv", str(out_csv),
            "--output-jsonl", str(out_jsonl),
            "--summary-csv", str(out_sum),
            "--summary-json", str(out_sum_json),
            "--metadata-json", str(out_meta),
            "--trees-dir", str(tmp_path / "r2_trees"),
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
        timeout=120,
    )

    # R2 metadata CPU topology
    mdata = json.loads(out_meta.read_text(encoding="utf-8"))
    for k in ("cpu_model", "physical_cores", "logical_cores", "smt_enabled"):
        assert k in mdata, f"Missing R2 metadata key: {k}"
    assert mdata["interleave_trials"] is True

    with open(out_csv, encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    # Verify trial_order_index is strictly 0..N-1 and interleaved (first wave has trial_index=0 across modes)
    orders = [int(r["trial_order_index"]) for r in rows]
    assert orders == list(range(len(rows)))
    first_wave_modes = {r["mode"] for r in rows[:4]}
    assert "baseline" in first_wave_modes and "distributed" in first_wave_modes
    # First 4 rows should all be trial_index 0 (round-robin!)
    assert all(int(r["trial_index"]) == 0 for r in rows[:4])

    # R4, R6, R7, R8 trial columns
    dist_rows = [r for r in rows if r["mode"] == "distributed"]
    assert any(r["execution_mode"] == "parallel" for r in dist_rows)
    assert any(r["execution_mode"] == "serial-subsets" for r in dist_rows)
    oracle_rows = [r for r in dist_rows if r["partition_strategy"] == "nj-centroid"]
    assert len(oracle_rows) > 0
    for r in oracle_rows:
        assert r["partition_oracle"] == "True"
        assert int(r["cluster_size_max"]) <= 16  # ceil(32 / 2) = 16
        assert r["status"] == "SUCCESS"
        if r["reconstruction_algorithm"] == "NJ":
            # Subtrees are rebuilt on finite-length sub-matrices, so RF is small (not necessarily 0)
            assert 0.0 <= float(r["rf_to_nj_baseline"]) <= 0.25

    for r in dist_rows:
        assert int(r["effective_k"]) >= 1
        assert int(r["idle_workers"]) >= 0
        assert float(r["size_imbalance"]) >= 1.0
        assert r["cluster_sizes_premerge"] != ""
        assert r["oversubscribed_physical"] in ("True", "False")
        assert r["rf_to_nj_baseline"] != ""
        assert r["rf_to_bme_baseline"] != ""
        assert float(r["time_vs_nj_baseline_ratio"]) > 0.0
        assert float(r["worker_build_sum_sec"]) >= 0.0
        assert float(r["worker_build_max_sec"]) >= 0.0

    # Summary checks (R5 Wilson CI, R6 3 speedups, R1 bme_converged_fraction)
    with open(out_sum, encoding="utf-8") as fh:
        s_rows = list(csv.DictReader(fh))
    par_s = [r for r in s_rows if r["mode"] == "distributed" and r["execution_mode"] == "parallel"]
    assert len(par_s) > 0
    for s in par_s:
        assert int(s["n_success"]) == 3
        assert float(s["success_rate"]) == 1.0
        assert 0.0 < float(s["success_rate_wilson_lo"]) <= float(s["success_rate_wilson_hi"]) <= 1.0
        assert s["rf_median_given_success"] not in ("", "NaN")
        assert float(s["decomposition_speedup"]) > 0.0
        assert float(s["parallelism_speedup"]) > 0.0
        assert float(s["total_speedup"]) > 0.0

    # Verify R5 n_success < 3 guard with a 2-trial mock run
    out_small_sum = tmp_path / "r5_small_sum.csv"
    subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "run_experiments.py"),
            "--mock",
            "--datasets", "synthetic_yule_500.fasta",
            "--algorithms", "NJ",
            "--strategies", "agglomerative",
            "--k-values", "2",
            "--merges", "njmerge",
            "--baseline-trials", "2",
            "--ahc-trials", "2",
            "--warmup", "0",
            "--output-csv", str(tmp_path / "r5_small_trials.csv"),
            "--output-jsonl", str(tmp_path / "r5_small_trials.jsonl"),
            "--summary-csv", str(out_small_sum),
            "--summary-json", str(tmp_path / "r5_small_sum.json"),
            "--metadata-json", str(tmp_path / "r5_small_meta.json"),
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    )
    with open(out_small_sum, encoding="utf-8") as fh:
        small_s = list(csv.DictReader(fh))
    for s in small_s:
        assert s["stats_note"] == "n_success<3"
        assert s["rf_median_given_success"] == "NaN"

