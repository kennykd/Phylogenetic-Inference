"""
Phase 4 tests for evaluation/rf.py and evaluation/trees.py:
  - Six hand-computed RF cases
  - Polytomous reference & ref_split_recovery (patched headline metric)
  - Branch length <= 1e-8 collapsing (reference with branch lengths ONLY)
  - Different taxon sets, < 4 shared taxa -> NaN + reason, tip_map renaming
  - 200 random binary-tree pairs (n = 5..60) verified against dendropy's
    unrooted symmetric_difference (run in isolated subprocess; test-only).
"""

import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from evaluation.rf import check_constraints_satisfied, compute_rf
from evaluation.trees import colless_index_from_newick, is_unrooted_binary
from core.nj_core import from_newick


# =====================================================================
# 1. SIX HAND-COMPUTED CASES
# =====================================================================

def test_rf_six_hand_computed_cases():
    # Case 1: Identical 5-taxon unrooted trees with different rootings and branch lengths
    r1 = compute_rf("(((A:0.1,B:0.2):0.3,C:0.4):0.5,(D:0.6,E:0.7):0.8);", "((D,E),((B,A),C));", collapse_zero_length=False)
    assert r1.n_shared_taxa == 5
    assert r1.n_splits_est == 2 and r1.n_splits_ref == 2
    assert r1.shared_splits == 2
    assert r1.rf_raw == 0
    assert r1.nrf == 0.0
    assert r1.ref_split_recovery == 1.0
    assert r1.n_collapsed == 0

    # Case 2: 4-taxon opposite quartets ((A,B),(C,D)) vs ((A,C),(B,D))
    r2 = compute_rf("((A,B),(C,D));", "((A,C),(B,D));", collapse_zero_length=False)
    assert r2.n_shared_taxa == 4
    assert r2.n_splits_est == 1 and r2.n_splits_ref == 1
    assert r2.shared_splits == 0
    assert r2.rf_raw == 2
    assert r2.nrf == 1.0
    assert r2.ref_split_recovery == 0.0

    # Case 3: 5-taxon sharing {A,B} split, differing on {D,E} vs {C,E}
    r3 = compute_rf("(((A,B),C),(D,E));", "(((A,B),D),(C,E));", collapse_zero_length=False)
    assert r3.n_shared_taxa == 5
    assert r3.n_splits_est == 2 and r3.n_splits_ref == 2
    assert r3.shared_splits == 1
    assert r3.rf_raw == 2
    assert r3.nrf == pytest.approx(0.5)
    assert r3.ref_split_recovery == pytest.approx(0.5)

    # Case 4: 6-taxon trees differing by 1 NNI swap (2 of 3 splits shared)
    r4 = compute_rf("(((A,B),C),(D,(E,F)));", "(((A,B),D),(C,(E,F)));", collapse_zero_length=False)
    assert r4.n_shared_taxa == 6
    assert r4.n_splits_est == 3 and r4.n_splits_ref == 3
    assert r4.shared_splits == 2
    assert r4.rf_raw == 2
    assert r4.nrf == pytest.approx(2.0 / 6.0)
    assert r4.ref_split_recovery == pytest.approx(2.0 / 3.0)

    # Case 5: Two unresolved star trees (both split sets empty -> nRF defined as 0.0)
    r5 = compute_rf("(A,B,C,D,E);", "(E,D,C,B,A);", collapse_zero_length=False)
    assert r5.n_shared_taxa == 5
    assert r5.n_splits_est == 0 and r5.n_splits_ref == 0
    assert r5.shared_splits == 0
    assert r5.rf_raw == 0
    assert r5.nrf == 0.0
    assert math.isnan(r5.ref_split_recovery)

    # Case 6: Binary estimated tree vs completely unresolved star reference
    r6 = compute_rf("(((A,B),C),(D,E));", "(A,B,C,D,E);", collapse_zero_length=False)
    assert r6.n_shared_taxa == 5
    assert r6.n_splits_est == 2 and r6.n_splits_ref == 0
    assert r6.shared_splits == 0
    assert r6.rf_raw == 2
    assert r6.nrf == 1.0
    assert math.isnan(r6.ref_split_recovery)


# =====================================================================
# 2. POLYTOMOUS REFERENCE, ROOTED REF, & BRANCH COLLAPSING (<= 1e-8)
# =====================================================================

def test_rf_polytomous_reference_and_ref_split_recovery():
    est_refine = "(((A,B),(C,D)),(E,F));"
    ref_poly = "((A,B),C,D,(E,F));"
    r_full = compute_rf(est_refine, ref_poly, collapse_zero_length=False)
    assert r_full.n_splits_est == 3 and r_full.n_splits_ref == 2
    assert r_full.shared_splits == 2
    assert r_full.rf_raw == 1
    assert r_full.nrf == pytest.approx(1.0 / 5.0)
    assert r_full.ref_split_recovery == pytest.approx(1.0)

    est_partial = "(((A,C),(B,D)),(E,F));"
    r_part = compute_rf(est_partial, ref_poly, collapse_zero_length=False)
    assert r_part.shared_splits == 1
    assert r_part.rf_raw == 3
    assert r_part.nrf == pytest.approx(3.0 / 5.0)
    assert r_part.ref_split_recovery == pytest.approx(0.5)


def test_rf_rooted_reference_matches_unrooted_same_tree():
    """Fix 3(a): A rooted reference (bifurcating root) gives RF=0 and equal split counts against the same tree unrooted."""
    rooted_ref = "(((A:0.1,B:0.1):0.2,C:0.3):0.4,((D:0.1,E:0.1):0.2,F:0.3):0.5);"
    unrooted_est = "((A:0.1,B:0.1):0.2,C:0.3,((D:0.1,E:0.1):0.2,F:0.3):0.9);"
    res = compute_rf(unrooted_est, rooted_ref, collapse_zero_length=False)
    assert res.n_shared_taxa == 6
    assert res.n_splits_est == res.n_splits_ref == 3
    assert res.shared_splits == 3
    assert res.rf_raw == 0
    assert res.nrf == 0.0
    assert res.ref_split_recovery == 1.0


def test_rf_collapse_short_internal_branches_reference_only():
    est_with_short = "(((A:0.1,B:0.1):0.0,D:0.1):1e-12,(C:0.1,(E:0.1,F:0.1):0.0):0.0);"
    ref_two_short = "(((A:0.1,B:0.1):1e-9,C:0.1):0.05,(D:0.1,(E:0.1,F:0.1):0.0):0.05);"

    # Fix 3(c): collapse_zero_length is required (no default argument)
    with pytest.raises(TypeError):
        compute_rf(est_with_short, ref_two_short)  # type: ignore[call-arg]

    r_col = compute_rf(est_with_short, ref_two_short, collapse_zero_length=True)
    assert r_col.n_collapsed == 2
    assert r_col.n_splits_ref == 1
    assert r_col.n_splits_est == 3

    r_nocol = compute_rf(est_with_short, ref_two_short, collapse_zero_length=False)
    assert r_nocol.n_collapsed == 0
    assert r_nocol.n_splits_ref == 3

    r_nobl = compute_rf(est_with_short, "(((A,B),C),(D,(E,F)));", collapse_zero_length=True)
    assert r_nobl.n_collapsed == 0
    assert r_nobl.n_splits_ref == 3


# =====================================================================
# 3. DIFFERENT TAXON SETS, < 4 SHARED TAXA, TIP RENAMING (est & ref)
# =====================================================================

def test_rf_different_taxon_sets_and_fewer_than_4_shared():
    est = "((((A,X),B),C),((D,Y),(E,F)));"
    ref = "(((A,B),(C,Z)),((D,W),(E,F)));"
    res = compute_rf(est, ref, collapse_zero_length=False)
    assert res.n_shared_taxa == 6
    assert res.rf_raw == 0
    assert res.nrf == 0.0
    assert res.ref_split_recovery == 1.0

    for n_sh, ref_t in [
        (0, "((W,X),(Y,Z));"),
        (2, "((A,B),(Y,Z));"),
        (3, "((A,B),(C,Z));"),
    ]:
        r_low = compute_rf("((A,B),(C,D));", ref_t, collapse_zero_length=False)
        assert r_low.n_shared_taxa == n_sh
        assert math.isnan(r_low.nrf)
        assert math.isnan(r_low.ref_split_recovery)
        assert r_low.rf_raw is None
        assert "fewer than 4" in r_low.reason

    # est_tip_map (accession -> Nextstrain strain)
    est_acc = "((ACC1,ACC2),(ACC3,ACC4));"
    ref_ns = "(('A/New York/1/2023':0.01,'A/Minnesota/2/2024':0.02):0.03,('A/Texas/3/2023':0.01,'A/Ohio/4/2024':0.02):0.03);"
    acc_to_strain = {
        "ACC1": "A/New York/1/2023",
        "ACC2": "A/Minnesota/2/2024",
        "ACC3": "A/Texas/3/2023",
        "ACC4": "A/Ohio/4/2024",
    }
    r_map = compute_rf(est_acc, ref_ns, collapse_zero_length=True, est_tip_map=acc_to_strain)
    assert r_map.n_shared_taxa == 4
    assert r_map.rf_raw == 0
    assert r_map.nrf == 0.0
    assert r_map.ref_split_recovery == 1.0


def test_rf_ref_tip_map_applied_before_shared_taxa():
    """Fix 3(b): ref_tip_map (strain -> accession) applied BEFORE computing shared taxa produces exact n_shared_taxa."""
    est_acc = "(((PQ1,PQ2),PQ3),(PQ4,(PQ5,EXTRA_ACC)));"
    ref_strain = (
        "((('A/Minnesota/1/2024':0.01,'A/New York/2/2024':0.01):0.02,'A/Texas/3/2024':0.02):0.03,"
        "('A/Ohio/4/2024':0.02,('A/Utah/5/2024':0.01,'A/Unmatched/99/2024':0.01):0.02):0.03);"
    )
    strain_to_acc = {
        "A/Minnesota/1/2024": "PQ1",
        "A/New York/2/2024": "PQ2",
        "A/Texas/3/2024": "PQ3",
        "A/Ohio/4/2024": "PQ4",
        "A/Utah/5/2024": "PQ5",
    }
    # Without ref_tip_map, 0 shared taxa
    r_unmapped = compute_rf(est_acc, ref_strain, collapse_zero_length=True)
    assert r_unmapped.n_shared_taxa == 0
    assert math.isnan(r_unmapped.nrf)

    # With ref_tip_map applied before shared taxa: exactly 5 shared taxa and RF == 0
    r_mapped = compute_rf(est_acc, ref_strain, collapse_zero_length=True, ref_tip_map=strain_to_acc)
    assert r_mapped.n_shared_taxa == 5
    assert r_mapped.rf_raw == 0
    assert r_mapped.nrf == 0.0
    assert r_mapped.ref_split_recovery == 1.0


def test_tree_helpers_binary_and_colless():
    assert is_unrooted_binary(from_newick("((A:0.1,B:0.1):0.1,(C:0.1,D:0.1):0.1);"))
    # Caterpillar on 5 leaves has maximum normalized Colless = 1.0
    raw_c, norm_c = colless_index_from_newick("((((A,B),C),D),E);")
    assert raw_c == pytest.approx(6.0)
    assert norm_c == pytest.approx(1.0)
    # Balanced 4-leaf tree has Colless = 0.0
    raw_b, norm_b = colless_index_from_newick("((A,B),(C,D));")
    assert raw_b == 0.0 and norm_b == 0.0
    # Constraints helper
    assert check_constraints_satisfied("(((A,B),C),(D,(E,F)));", ["((A,B),(E,F));", "((A,C),(D,F));"])
    assert not check_constraints_satisfied("(((A,B),C),(D,(E,F)));", ["((A,E),(B,F));"])


# =====================================================================
# 4. 200 RANDOM BINARY-TREE PAIRS (n = 5..60) vs DENDROPY (SUBPROCESS)
# =====================================================================

def test_rf_matches_dendropy_on_200_random_binary_tree_pairs():
    """
    Phase 4 requirement: verify evaluation/rf.py against dendropy's unrooted
    symmetric_difference across 200 random binary-tree pairs (n in 5..60).
    Runs in a subprocess so dendropy is never imported into the main process.
    """
    code = r"""
import json, sys
from pathlib import Path
import numpy as np
import dendropy
from dendropy.calculate.treecompare import symmetric_difference

sys.path.insert(0, str(Path.cwd()))
from evaluation.rf import compute_rf

def random_binary_newick(n_taxa: int, rng: np.random.Generator) -> str:
    taxa = [f"T{i:03d}" for i in range(n_taxa)]
    # Random stepwise insertion into unrooted edges -> random unrooted binary tree
    adj = {0: [n_taxa], 1: [n_taxa], 2: [n_taxa], n_taxa: [0, 1, 2]}
    edges = [(0, n_taxa), (1, n_taxa), (2, n_taxa)]
    nxt = n_taxa + 1
    for lf in range(3, n_taxa):
        ei = int(rng.integers(0, len(edges)))
        u, v = edges[ei]
        adj[u].remove(v)
        adj[v].remove(u)
        w = nxt
        nxt += 1
        adj[w] = [u, v, lf]
        adj[u].append(w)
        adj[v].append(w)
        adj[lf] = [w]
        edges[ei] = (u, w)
        edges.append((v, w))
        edges.append((lf, w))

    # Root at a random edge to stress arbitrary Newick rootings
    ru, rv = edges[int(rng.integers(0, len(edges)))]
    def _fmt(u: int, p: int) -> str:
        bl = float(rng.uniform(0.001, 0.5))
        if u < n_taxa:
            return f"{taxa[u]}:{bl:.6f}"
        ch = [nb for nb in adj[u] if nb != p]
        return "(" + ",".join(_fmt(c, u) for c in ch) + f"):{bl:.6f}"
    return f"({_fmt(ru, rv)},{_fmt(rv, ru)});"

rng = np.random.default_rng(20261201)
mismatches = []
for pair_idx in range(200):
    n = int(rng.integers(5, 61))
    nwk1 = random_binary_newick(n, rng)
    nwk2 = random_binary_newick(n, rng)
    our = compute_rf(nwk1, nwk2, collapse_zero_length=False)

    tns = dendropy.TaxonNamespace([f"T{i:03d}" for i in range(n)])
    dt1 = dendropy.Tree.get(data=nwk1, schema="newick", taxon_namespace=tns, rooting="force-unrooted")
    dt2 = dendropy.Tree.get(data=nwk2, schema="newick", taxon_namespace=tns, rooting="force-unrooted")
    dp_rf = int(symmetric_difference(dt1, dt2))

    expected_nrf = dp_rf / float(2 * (n - 3))
    expected_rec = 1.0 - expected_nrf
    if (
        our.rf_raw != dp_rf
        or abs(our.nrf - expected_nrf) > 1e-12
        or abs(our.ref_split_recovery - expected_rec) > 1e-12
    ):
        mismatches.append((pair_idx, n, our.rf_raw, dp_rf, our.nrf, expected_nrf))

print(json.dumps({"checked": 200, "mismatches": mismatches}))
"""
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
        timeout=120,
    )
    res = json.loads(proc.stdout.strip().splitlines()[-1])
    assert res["checked"] == 200
    assert res["mismatches"] == [], f"RF mismatches vs dendropy: {res['mismatches'][:5]}"
    assert "skbio" not in sys.modules
    assert "dendropy" not in sys.modules
