"""
Integrity checks for all 14 generated synthetic datasets (Task 2):
  a. Determinism: regenerating synth_ladder_n431_r00 into a temp folder gives
     byte-identical aligned.fasta, true.nwk, true_resolvable.nwk.
  b. true.nwk is a strictly binary tree on exactly n taxa; true_resolvable.nwk
     has the exact same taxon set.
  c. For ALL 14 replicates, evaluation.rf.compute_rf(true_newick,
     true_resolvable_newick, collapse_zero_length=False) yields
     ref_split_recovery == 1.0 and n_splits_ref == provenance resolved-edge count.
  d. SHA256 of every synthetic file equals the data/manifest.json entry.
"""

import hashlib
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from evaluation.rf import compute_rf
from evaluation.trees import is_unrooted_binary, parse_newick_unrooted
from generate_synthetic import (
    DEFAULT_MANIFEST_PATH,
    generate_one_replicate,
    load_primary_calibration_from_manifest,
)
from core.nj_core import from_newick


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_synthetic_entries():
    manifest = json.loads(DEFAULT_MANIFEST_PATH.read_text(encoding="utf-8"))
    return manifest["synthetic_datasets"]


def test_a_determinism_synth_ladder_n431_r00(tmp_path):
    """a. Regenerating synth_ladder_n431_r00 into a temp folder is byte-identical."""
    entries = {e["id"]: e for e in _load_synthetic_entries()}
    entry = entries["synth_ladder_n431_r00"]
    prov = json.loads((REPO_ROOT / entry["provenance_path"]).read_text(encoding="utf-8"))
    cal = load_primary_calibration_from_manifest(DEFAULT_MANIFEST_PATH)

    generate_one_replicate(
        n_taxa=int(prov["n_taxa"]),
        replicate=int(prov["replicate"]),
        base_seed=int(prov["base_seed"]),
        calibration=cal,
        output_root=tmp_path,
        ladder_prob=float(prov["ladder_prob"]),
        branch_gamma_shape=float(prov["branch_gamma_shape"]),
    )

    orig_dir = REPO_ROOT / Path(entry["fasta_path"]).parent
    regen_dir = tmp_path / "synth_ladder_n431_r00"
    for fname in ("aligned.fasta", "true.nwk", "true_resolvable.nwk"):
        assert (orig_dir / fname).read_bytes() == (regen_dir / fname).read_bytes(), (
            f"Determinism failure for {fname}"
        )


def test_b_true_is_binary_and_resolvable_has_same_taxa():
    """b. true.nwk is binary on exactly n taxa; true_resolvable.nwk has the same taxa."""
    entries = _load_synthetic_entries()
    assert len(entries) == 14, f"Expected 14 synthetic replicates, found {len(entries)}"

    for entry in entries:
        n_taxa = int(entry["n_taxa"])
        true_nwk = (REPO_ROOT / entry["true_tree_path"]).read_text(encoding="utf-8").strip()
        res_nwk = (REPO_ROOT / entry["true_resolvable_tree_path"]).read_text(encoding="utf-8").strip()

        ts_true = from_newick(true_nwk)
        assert ts_true.n_tips == n_taxa, f"{entry['id']}: expected {n_taxa} tips, got {ts_true.n_tips}"
        assert is_unrooted_binary(ts_true), f"{entry['id']}: true.nwk is not unrooted binary"

        ut_true = parse_newick_unrooted(true_nwk)
        ut_res = parse_newick_unrooted(res_nwk)
        assert ut_true.n_tips == n_taxa
        assert ut_res.n_tips == n_taxa
        assert ut_true.tip_names == ut_res.tip_names, (
            f"{entry['id']}: true_resolvable.nwk tip set differs from true.nwk"
        )


def test_c_resolvable_split_recovery_and_count_all_14_replicates():
    """c. All 14 replicates: ref_split_recovery == 1.0 and n_splits_ref == provenance resolved count."""
    entries = _load_synthetic_entries()
    assert len(entries) == 14, f"Expected 14 synthetic replicates, found {len(entries)}"

    header = (
        f"{'dataset_id':<26} | {'n':>4} | {'lp':>4} | {'ref_split_recovery':>18} | "
        f"{'n_splits_ref':>12} | {'prov_resolved':>13}"
    )
    print("\n" + header)
    print("-" * len(header))

    for entry in entries:
        true_nwk = (REPO_ROOT / entry["true_tree_path"]).read_text(encoding="utf-8").strip()
        res_nwk = (REPO_ROOT / entry["true_resolvable_tree_path"]).read_text(encoding="utf-8").strip()
        prov = json.loads((REPO_ROOT / entry["provenance_path"]).read_text(encoding="utf-8"))
        prov_resolved = int(prov["n_internal_edges"]) - int(prov["n_zero_sub_internal_edges"])

        rf = compute_rf(true_nwk, res_nwk, collapse_zero_length=False)
        print(
            f"{entry['id']:<26} | {int(entry['n_taxa']):>4} | {float(entry['ladder_prob']):>4.2f} | "
            f"{rf.ref_split_recovery:>18.6f} | {rf.n_splits_ref:>12d} | {prov_resolved:>13d}"
        )
        assert rf.ref_split_recovery == 1.0, (
            f"{entry['id']}: expected ref_split_recovery == 1.0, got {rf.ref_split_recovery}"
        )
        assert rf.n_splits_ref == prov_resolved, (
            f"{entry['id']}: n_splits_ref ({rf.n_splits_ref}) != provenance resolved ({prov_resolved})"
        )


def test_d_sha256_matches_manifest_for_all_synthetic_files():
    """d. SHA256 of every synthetic file equals its manifest entry."""
    entries = _load_synthetic_entries()
    assert len(entries) == 14, f"Expected 14 synthetic replicates, found {len(entries)}"

    for entry in entries:
        fasta_p = REPO_ROOT / entry["fasta_path"]
        true_p = REPO_ROOT / entry["true_tree_path"]
        res_p = REPO_ROOT / entry["true_resolvable_tree_path"]
        assert _sha256(fasta_p) == entry["sha256"], f"{entry['id']}: fasta sha256 mismatch"
        assert _sha256(true_p) == entry["true_tree_sha256"], f"{entry['id']}: true.nwk sha256 mismatch"
        assert _sha256(res_p) == entry["true_resolvable_tree_sha256"], (
            f"{entry['id']}: true_resolvable.nwk sha256 mismatch"
        )
        for ref in entry.get("reference_trees", []):
            ref_p = REPO_ROOT / ref["path"]
            assert _sha256(ref_p) == ref["sha256"], f"{ref['id']}: reference_trees sha256 mismatch"
