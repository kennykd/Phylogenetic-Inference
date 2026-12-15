"""
Tests for S3 synthetic data generation and S4 evaluation metrics
(`rf_vs_truth` and `recovery_vs_resolvable_truth`).
"""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from evaluation.rf import (
    extract_canonical_splits,
    recovery_vs_resolvable_truth,
    rf_vs_truth,
)
from evaluation.trees import is_unrooted_binary, parse_newick_unrooted
from generate_synthetic import (
    DEFAULT_MANIFEST_PATH,
    generate_one_replicate,
    load_primary_calibration_from_manifest,
)
from core.nj_core import from_newick


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_s3_same_seed_byte_identical_and_tree_invariants(tmp_path):
    """
    S3 tests:
      - Same seed produces byte-identical aligned.fasta, true.nwk, true_resolvable.nwk.
      - Newick round-trip works for both true.nwk and true_resolvable.nwk.
      - true.nwk is strictly unrooted binary with n - 3 splits.
      - true_resolvable.nwk has exact split count (n - 3) - n_zero_sub_internal_edges
        and its splits are a subset of true.nwk splits.
      - achieved/target JC69 ratio and numpy_version are logged in provenance.json.
    """
    cal = load_primary_calibration_from_manifest(DEFAULT_MANIFEST_PATH)

    dir_a = tmp_path / "run_a"
    dir_b = tmp_path / "run_b"
    prov_a = generate_one_replicate(
        n_taxa=40,
        replicate=0,
        base_seed=42,
        calibration=cal,
        output_root=dir_a,
        ladder_prob=0.20,
        branch_gamma_shape=2.0,
    )
    prov_b = generate_one_replicate(
        n_taxa=40,
        replicate=0,
        base_seed=42,
        calibration=cal,
        output_root=dir_b,
        ladder_prob=0.20,
        branch_gamma_shape=2.0,
    )

    rep_a = dir_a / "synth_ladder_n40_r00"
    rep_b = dir_b / "synth_ladder_n40_r00"
    for fname in ("aligned.fasta", "true.nwk", "true_resolvable.nwk"):
        assert (rep_a / fname).read_bytes() == (rep_b / fname).read_bytes(), (
            f"{fname} was not byte-identical across same-seed runs"
        )

    # Newick round-trip & binary check
    true_nwk = (rep_a / "true.nwk").read_text(encoding="utf-8").strip()
    res_nwk = (rep_a / "true_resolvable.nwk").read_text(encoding="utf-8").strip()

    ts_true = from_newick(true_nwk)
    assert ts_true.n_tips == 40
    assert is_unrooted_binary(ts_true)

    ut_true = parse_newick_unrooted(true_nwk)
    ut_res = parse_newick_unrooted(res_nwk)
    assert ut_true.n_tips == 40
    assert ut_res.n_tips == 40
    assert ut_true.tip_names == ut_res.tip_names

    sorted_tips = sorted(ut_true.tip_names)
    s_true = extract_canonical_splits(ut_true, sorted_tips)
    s_res = extract_canonical_splits(ut_res, sorted_tips)
    assert len(s_true) == 40 - 3
    assert s_res.issubset(s_true)
    assert len(s_res) == (40 - 3) - prov_a["n_zero_sub_internal_edges"]

    # Provenance required fields
    prov_json = json.loads((rep_a / "provenance.json").read_text(encoding="utf-8"))
    for key in (
        "seed",
        "n",
        "L",
        "ladder_prob",
        "gamma_shape",
        "achieved_mean_jc69",
        "expected_mean_jc69",
        "achieved_to_target_jc69_ratio",
        "colless_raw",
        "colless_normalized",
        "n_internal_edges",
        "n_zero_sub_internal_edges",
        "frac_zero_sub_internal_edges",
        "mean_subs_per_internal_edge",
        "numpy_version",
    ):
        assert key in prov_json, f"Missing provenance key: {key}"
    assert prov_json["numpy_version"] == np.__version__
    assert prov_json["achieved_to_target_jc69_ratio"] == pytest.approx(
        prov_json["achieved_mean_jc69"] / cal["target_mean_jc69"], rel=1e-4
    )
    assert prov_a["fasta_sha256"] == prov_b["fasta_sha256"]


def test_s3_label_independence_of_truth_and_resolvable_metrics(tmp_path):
    """Permuting tip names does not change rf_vs_truth or recovery_vs_resolvable_truth."""
    cal = load_primary_calibration_from_manifest(DEFAULT_MANIFEST_PATH)
    generate_one_replicate(
        n_taxa=40,
        replicate=1,
        base_seed=42,
        calibration=cal,
        output_root=tmp_path,
        ladder_prob=0.20,
    )
    rep = tmp_path / "synth_ladder_n40_r01"
    true_nwk = (rep / "true.nwk").read_text(encoding="utf-8").strip()
    res_nwk = (rep / "true_resolvable.nwk").read_text(encoding="utf-8").strip()

    tips = sorted(parse_newick_unrooted(true_nwk).tip_names)
    rng = np.random.default_rng(123)
    perm = rng.permutation(len(tips))
    tip_map = {tips[i]: f"RENAMED_{perm[i]:04d}" for i in range(len(tips))}

    r_orig = rf_vs_truth(res_nwk, true_nwk)
    r_perm = rf_vs_truth(res_nwk, true_nwk, est_tip_map=tip_map, ref_tip_map=tip_map)
    assert r_orig == r_perm

    rec_orig = recovery_vs_resolvable_truth(true_nwk, res_nwk)
    rec_perm = recovery_vs_resolvable_truth(
        true_nwk, res_nwk, est_tip_map=tip_map, ref_tip_map=tip_map
    )
    assert rec_orig == rec_perm
    assert rec_orig.ref_split_recovery == 1.0


def test_s3_manifest_entries_and_sha256_integrity():
    """All generated synthetic datasets in data/manifest.json have valid SHA256s and rules."""
    manifest = json.loads(DEFAULT_MANIFEST_PATH.read_text(encoding="utf-8"))
    synth = manifest["synthetic_datasets"]
    assert len(synth) == 14  # 1 x n=40 + 10 x n=431 + 3 x n=1645

    for entry in synth:
        assert entry["kind"] == "true_tree"
        assert entry["collapse_zero_length"] is False
        fasta_p = REPO_ROOT / entry["fasta_path"]
        true_p = REPO_ROOT / entry["true_tree_path"]
        res_p = REPO_ROOT / entry["true_resolvable_tree_path"]
        prov_p = REPO_ROOT / entry["provenance_path"]
        assert fasta_p.exists() and true_p.exists() and res_p.exists() and prov_p.exists()
        assert _sha256(fasta_p) == entry["sha256"]
        assert _sha256(true_p) == entry["true_tree_sha256"]
        assert _sha256(res_p) == entry["true_resolvable_tree_sha256"]
        for ref in entry["reference_trees"]:
            assert ref["kind"] == "true_tree"
            assert ref["collapse_zero_length"] is False


def test_s4_hand_computed_rf_vs_truth_and_recovery_vs_resolvable_truth():
    """
    S4 hand-computed test cases for rf_vs_truth and recovery_vs_resolvable_truth:
      6 taxa A..F:
      - Full binary truth T_true: ((A,B),(C,(D,(E,F))));
        Non-trivial splits (3): {A,B}, {E,F}, {D,E,F}.
      - Resolvable truth T_res (collapse {D,E,F}): ((A,B),C,D,(E,F));
        Non-trivial splits (2): {A,B}, {E,F}.
      - T_alt1: ((A,B),(D,(C,(E,F)))); -> splits {A,B}, {E,F}, {C,E,F}
        vs T_true: shared=2 -> rf_raw=2, nrf=2/6=1/3, recovery=2/3
        vs T_res:  shared=2 -> recovery=2/2=1.0, rf_raw=1
      - T_alt2: ((A,C),(B,(D,(E,F)))); -> splits {A,C}, {E,F}, {D,E,F}
        vs T_res:  shared=1 ({E,F}) -> recovery=1/2=0.5
    """
    t_true = "((A:0.1,B:0.1):0.1,(C:0.1,(D:0.1,(E:0.1,F:0.1):0.1):0.1):0.1);"
    t_res = "((A:0.1,B:0.1):0.1,C:0.1,D:0.1,(E:0.1,F:0.1):0.1);"
    t_alt1 = "((A:0.1,B:0.1):0.1,(D:0.1,(C:0.1,(E:0.1,F:0.1):0.1):0.1):0.1);"
    t_alt2 = "((A:0.1,C:0.1):0.1,(B:0.1,(D:0.1,(E:0.1,F:0.1):0.1):0.1):0.1);"

    # Identical truth
    r_id = rf_vs_truth(t_true, t_true)
    assert r_id.rf_raw == 0
    assert r_id.nrf == 0.0
    assert r_id.ref_split_recovery == 1.0

    # Tree equal to resolvable truth scores recovery 1.0
    rec_self = recovery_vs_resolvable_truth(t_res, t_res)
    assert rec_self.ref_split_recovery == 1.0
    assert rec_self.rf_raw == 0
    assert rec_self.nrf == 0.0
    assert rec_self.n_splits_ref == 2

    # Binary refinement T_alt1 vs T_true and T_res
    r_alt1 = rf_vs_truth(t_alt1, t_true)
    assert r_alt1.shared_splits == 2
    assert r_alt1.rf_raw == 2
    assert r_alt1.nrf == pytest.approx(2.0 / 6.0)
    assert r_alt1.ref_split_recovery == pytest.approx(2.0 / 3.0)

    rec_alt1 = recovery_vs_resolvable_truth(t_alt1, t_res)
    assert rec_alt1.shared_splits == 2
    assert rec_alt1.n_splits_ref == 2
    assert rec_alt1.ref_split_recovery == 1.0
    assert rec_alt1.rf_raw == 1

    # Partial recovery T_alt2 vs T_res
    rec_alt2 = recovery_vs_resolvable_truth(t_alt2, t_res)
    assert rec_alt2.shared_splits == 1
    assert rec_alt2.n_splits_ref == 2
    assert rec_alt2.ref_split_recovery == pytest.approx(0.5)


def test_s4_resolvable_truth_self_recovery_on_generated_replicate():
    """On generated n=431 r00, true_resolvable.nwk vs itself scores recovery == 1.0."""
    rep = REPO_ROOT / "data" / "synthetic" / "synth_ladder_n431_r00"
    true_nwk = (rep / "true.nwk").read_text(encoding="utf-8").strip()
    res_nwk = (rep / "true_resolvable.nwk").read_text(encoding="utf-8").strip()

    rec_self = recovery_vs_resolvable_truth(res_nwk, res_nwk)
    assert rec_self.ref_split_recovery == 1.0
    assert rec_self.nrf == 0.0

    rec_full = recovery_vs_resolvable_truth(true_nwk, res_nwk)
    assert rec_full.ref_split_recovery == 1.0
