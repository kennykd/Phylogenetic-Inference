"""
Tests for Phase 6 preflight alignment sanity guards (Item B) and run_metadata helpers (Item F).
"""

import logging
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from benchmark.metadata import collect_run_metadata
from benchmark.preflight import (
    REAL_ALIGNMENT_FRAC_GT_03_LIMIT,
    REAL_ALIGNMENT_MAX_PDIST_LIMIT,
    PreflightError,
    check_real_alignment_sanity,
)


def test_preflight_refuses_archived_frameshifted_trimal(caplog):
    """
    Item B: Archived trimal_cleaned_output.fasta (1-bp frameshift) MUST be refused
    by the real-alignment preflight guard, with measured values logged.
    """
    trimal_path = REPO_ROOT / "tests" / "data" / "frameshifted_trimal.fasta"
    assert trimal_path.exists(), f"Expected archived fixture at {trimal_path}"

    caplog.set_level(logging.INFO, logger="phylo.preflight")
    with pytest.raises(PreflightError) as exc_info:
        check_real_alignment_sanity(str(trimal_path), raise_on_failure=True)

    err_msg = str(exc_info.value)
    assert "REFUSED" in err_msg
    assert "max pairwise p-distance" in err_msg
    assert "fraction of pairs with p-distance > 0.30" in err_msg

    # Verify structured report values and logged metrics
    report = check_real_alignment_sanity(str(trimal_path), raise_on_failure=False)
    assert report.passed is False
    assert report.max_pdist > REAL_ALIGNMENT_MAX_PDIST_LIMIT
    assert report.frac_pdist_gt_03 > REAL_ALIGNMENT_FRAC_GT_03_LIMIT
    assert len(report.reasons) == 2
    assert any("REFUSED" in rec.message and "frac_p_gt_0.3=" in rec.message for rec in caplog.records)


def test_preflight_accepts_primary_h3n2_qc_aligned(caplog):
    """Provisional primary real alignment h3n2_qc_aligned.fasta passes preflight guard."""
    qc_path = REPO_ROOT / "data" / "real" / "h3n2_qc_aligned.fasta"
    assert qc_path.exists()

    caplog.set_level(logging.INFO, logger="phylo.preflight")
    report = check_real_alignment_sanity(str(qc_path), raise_on_failure=True)
    assert report.passed is True
    assert report.n_taxa == 431
    assert report.seq_length == 1750
    assert report.max_pdist <= REAL_ALIGNMENT_MAX_PDIST_LIMIT
    assert report.frac_pdist_gt_03 <= REAL_ALIGNMENT_FRAC_GT_03_LIMIT
    assert report.n_pairs_gt_03 == 0
    assert any("status=PASS" in rec.message for rec in caplog.records)


def test_run_metadata_includes_cpu_governor_and_temperature():
    """Item F: run_metadata.json payload includes cpu_governor and cpu_temperature."""
    meta = collect_run_metadata(repo_root=str(REPO_ROOT))
    assert "cpu_governor" in meta
    assert "cpu_temperature" in meta
    assert "readable" in meta["cpu_governor"]
    assert "readable" in meta["cpu_temperature"]
    assert "cpu_topology" in meta
