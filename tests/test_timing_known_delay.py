"""
Known-delay validation tests for distributed timing boundaries (n=40, k=2, NJ).

Verifies:
  a. Delay inside worker compute (via existing PHYLO_TEST_WORKER_SLEEP_ON_TASK_SEC
     test hook, off by default) increases t_wait and T_pipeline by ~0.5s while
     leaving t_merge unchanged.
  b. Delay inside coordinator merge stage increases t_merge and T_pipeline by
     ~0.3s while leaving t_wait unchanged.
  c. Delay in teardown after t1 leaves T_pipeline unchanged.
"""

import sys
import time
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import dist.coordinator as coordinator_mod
from dist.coordinator import STATUS_SUCCESS, run_distributed
from core.reconstruction import encode_sequences


def _make_synthetic_alignment(n_taxa: int = 40, seq_len: int = 300, seed: int = 42) -> tuple[list[str], np.ndarray]:
    rng = np.random.default_rng(seed)
    bases = np.array(["A", "C", "G", "T"])
    seqs = {}
    trunk = rng.integers(0, 4, size=seq_len, dtype=np.uint8)
    for i in range(n_taxa):
        mut_t = rng.random(seq_len) < 0.004
        trunk = trunk.copy()
        trunk[mut_t] = (trunk[mut_t] + rng.integers(1, 4, size=int(mut_t.sum()), dtype=np.uint8)) % 4
        tip = trunk.copy()
        mut_s = rng.random(seq_len) < 0.012
        tip[mut_s] = (tip[mut_s] + rng.integers(1, 4, size=int(mut_s.sum()), dtype=np.uint8)) % 4
        seqs[f"Tax_{i:03d}"] = "".join(bases[tip])
    return encode_sequences(seqs)


def _run_nj_k2(taxa: list[str], codes: np.ndarray, extra_worker_env: dict[str, str] | None = None):
    res = run_distributed(
        taxa=taxa,
        codes=codes,
        k_nominal=2,
        algorithm="NJ",
        strategy="agglomerative",
        seed=42,
        blas_threads=1,
        extra_worker_env=extra_worker_env,
    )
    assert res.status == STATUS_SUCCESS, f"Run failed: {res.status} - {res.error_message}"
    assert res.timings.is_timing_valid(), f"Timing invalid: t_other={res.timings.t_other}"
    return res


def test_known_delay_in_worker_compute():
    taxa, codes = _make_synthetic_alignment(n_taxa=40, seq_len=300, seed=42)
    base = _run_nj_k2(taxa, codes)
    delayed = _run_nj_k2(
        taxa,
        codes,
        extra_worker_env={"PHYLO_TEST_WORKER_SLEEP_ON_TASK_SEC": "0.5"},
    )

    dt_pipe = delayed.timings.t_pipeline - base.timings.t_pipeline
    dt_wait = delayed.timings.t_wait - base.timings.t_wait
    dt_merge = delayed.timings.t_merge - base.timings.t_merge

    assert dt_pipe == pytest.approx(0.5, abs=0.1)
    assert dt_wait == pytest.approx(0.5, abs=0.1)
    assert abs(dt_merge) < 0.05


def test_known_delay_in_coordinator_merge(monkeypatch):
    taxa, codes = _make_synthetic_alignment(n_taxa=40, seq_len=300, seed=42)
    base = _run_nj_k2(taxa, codes)

    orig_merge = coordinator_mod.neighbor_joining_core

    def delayed_merge(*args, **kwargs):
        time.sleep(0.3)
        return orig_merge(*args, **kwargs)

    monkeypatch.setattr(coordinator_mod, "neighbor_joining_core", delayed_merge)
    delayed = _run_nj_k2(taxa, codes)

    dt_merge = delayed.timings.t_merge - base.timings.t_merge
    dt_pipe = delayed.timings.t_pipeline - base.timings.t_pipeline
    dt_wait = delayed.timings.t_wait - base.timings.t_wait

    assert dt_merge == pytest.approx(0.3, abs=0.1)
    assert dt_pipe == pytest.approx(0.3, abs=0.1)
    assert abs(dt_wait) < 0.05


def test_known_delay_in_teardown_after_t1(monkeypatch):
    taxa, codes = _make_synthetic_alignment(n_taxa=40, seq_len=300, seed=42)
    base = _run_nj_k2(taxa, codes)

    orig_reap = coordinator_mod._reap_workers

    def delayed_reap(*args, **kwargs):
        time.sleep(0.5)
        return orig_reap(*args, **kwargs)

    monkeypatch.setattr(coordinator_mod, "_reap_workers", delayed_reap)
    ext_t0 = time.perf_counter()
    delayed = _run_nj_k2(taxa, codes)
    ext_elapsed = time.perf_counter() - ext_t0

    dt_pipe = delayed.timings.t_pipeline - base.timings.t_pipeline
    assert abs(dt_pipe) < 0.1
    assert ext_elapsed >= 0.5
