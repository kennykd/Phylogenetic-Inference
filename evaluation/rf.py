"""
Exact pure-Python unrooted Robinson-Foulds & reference split-recovery module
(Phase 4 + Patch; zero dependency on skbio or dendropy).

Specification implemented verbatim:
  1. Parse both trees. Shared = common leaf names. If fewer than 4 shared taxa,
     return NaN with a reason.
  2. Prune both trees to the shared taxa, suppress degree-2 nodes, ignore branch
     lengths, treat both as unrooted.
  3. Collapse internal branches with length <= 1e-8 ONLY in reference trees loaded
     from files with branch lengths (Nextstrain). Never collapse estimated trees
     or synthetic truth. Record `n_collapsed`.
  4. Each internal edge gives a bipartition of the shared taxa. Exclude trivial
     splits (one side has one taxon). Canonical form: the side NOT containing the
     alphabetically smallest shared taxon, stored as a bitmask over sorted names.
  5. S_est and S_ref are the split sets; shared_splits = |S_est intersect S_ref|.
  6. RF_raw = |S_est| + |S_ref| - 2 * shared_splits.
  7. nRF = RF_raw / (|S_est| + |S_ref|), defined as 0.0 if both are empty.
     For two fully binary trees on n taxa this equals RF_raw / (2 * (n - 3)).
  8. Patch metric: ref_split_recovery = shared_splits / |S_ref| (HEADLINE accuracy
     metric for real data where reference is polytomous; NaN if |S_ref| == 0).
     fp_rate and fn_rate are dropped per patch.
"""

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Set

from evaluation.trees import (
    UnrootedTree,
    collapse_short_internal_branches,
    parse_newick_unrooted,
    prune_unrooted_tree,
)


@dataclass(frozen=True)
class RFResult:
    nrf: float
    rf_raw: Optional[int]
    ref_split_recovery: float
    shared_splits: int
    n_splits_est: int
    n_splits_ref: int
    n_shared_taxa: int
    n_collapsed: int
    reason: str = ""


def extract_canonical_splits(
    tree: UnrootedTree,
    sorted_shared_taxa: List[str],
) -> Set[int]:
    """
    Extracts all non-trivial unrooted bipartitions of `tree` over
    `sorted_shared_taxa`.

    Canonical form (Phase 4, Step 4):
      - Bit i corresponds to `sorted_shared_taxa[i]`.
      - Exclude trivial splits (either side has <= 1 taxon).
      - Canonical bitmask = the side NOT containing `sorted_shared_taxa[0]`
        (bit 0 == 1).
    """
    n = len(sorted_shared_taxa)
    if n < 4:
        return set()

    taxon_to_bit = {name: (1 << i) for i, name in enumerate(sorted_shared_taxa)}
    full_mask = (1 << n) - 1

    # Pick the leaf corresponding to sorted_shared_taxa[0] as traversal root
    root_node: Optional[int] = None
    for u, lbl in tree.leaf_labels.items():
        if lbl == sorted_shared_taxa[0]:
            root_node = u
            break
    if root_node is None:
        raise ValueError("Pruned tree is missing alphabetically smallest shared taxon.")

    # Iterative DFS to get parent pointers and postorder
    parent: Dict[int, int] = {root_node: -1}
    order: List[int] = []
    stack = [root_node]
    while stack:
        u = stack.pop()
        order.append(u)
        for nb in tree.adj[u]:
            if nb != parent[u]:
                parent[nb] = u
                stack.append(nb)

    sub_mask: Dict[int, int] = {}
    splits: Set[int] = set()
    for u in reversed(order):
        if u in tree.leaf_labels:
            m = taxon_to_bit[tree.leaf_labels[u]]
        else:
            m = 0
            for nb in tree.adj[u]:
                if nb != parent[u]:
                    m |= sub_mask[nb]
        sub_mask[u] = m

        # Edge (u, parent[u]): since traversal is rooted at leaf 0 (bit 0),
        # `m` for every non-root node u is ALREADY the side NOT containing bit 0.
        if u != root_node:
            sz = m.bit_count()
            if 2 <= sz <= n - 2:
                canon = (full_mask ^ m) if (m & 1) else m
                splits.add(canon)

    return splits


def compute_rf(
    est_newick: str,
    ref_newick: str,
    *,
    collapse_zero_length: bool,
    collapse_threshold: float = 1e-8,
    est_tip_map: Optional[Dict[str, str]] = None,
    ref_tip_map: Optional[Dict[str, str]] = None,
) -> RFResult:
    """
    Computes unrooted RF_raw, nRF, and ref_split_recovery between an estimated
    tree and a reference tree (Phase 4 steps 1–7 + Patch).

    Parameters
    ----------
    est_newick : str
        Newick string of the estimated tree (never branch-collapsed).
    ref_newick : str
        Newick string of the reference tree.
    collapse_zero_length : bool
        Required explicit boolean (controlled by the manifest field
        `collapse_zero_length` per reference tree: True for Nextstrain,
        always False for synthetic truth and baseline comparisons). When True
        and the reference tree has numeric branch lengths, collapses internal
        branches <= `collapse_threshold` after pruning to shared taxa.
    collapse_threshold : float
        Branch-length collapse threshold (default 1e-8).
    est_tip_map : dict, optional
        Optional tip label renaming map for the estimated tree (applied BEFORE
        computing shared taxa).
    ref_tip_map : dict, optional
        Optional tip label renaming map for the reference tree (applied BEFORE
        computing shared taxa).
    """
    # Step 1: Parse both trees and find shared leaf names
    est_tree = parse_newick_unrooted(est_newick)
    ref_tree = parse_newick_unrooted(ref_newick)

    est_tips = {
        (est_tip_map.get(lbl, lbl) if est_tip_map is not None else lbl)
        for lbl in est_tree.leaf_labels.values()
    }
    ref_tips = {
        (ref_tip_map.get(lbl, lbl) if ref_tip_map is not None else lbl)
        for lbl in ref_tree.leaf_labels.values()
    }
    shared = est_tips & ref_tips
    n_shared = len(shared)
    if n_shared < 4:
        return RFResult(
            nrf=math.nan,
            rf_raw=None,
            ref_split_recovery=math.nan,
            shared_splits=0,
            n_splits_est=0,
            n_splits_ref=0,
            n_shared_taxa=n_shared,
            n_collapsed=0,
            reason=f"fewer than 4 shared taxa ({n_shared})",
        )

    sorted_shared = sorted(shared)

    # Step 2: Prune both trees to shared taxa, suppress degree-2 nodes, treat as unrooted
    est_pruned = prune_unrooted_tree(est_tree, shared, tip_map=est_tip_map)
    ref_pruned = prune_unrooted_tree(ref_tree, shared, tip_map=ref_tip_map)

    # Step 3: Collapse internal branches <= 1e-8 ONLY when manifest collapse_zero_length=True
    n_collapsed = 0
    if collapse_zero_length and ref_pruned.has_branch_lengths:
        ref_pruned, n_collapsed = collapse_short_internal_branches(
            ref_pruned, threshold=collapse_threshold
        )

    # Step 4: Canonical unrooted non-trivial splits (branch lengths ignored from here on)
    s_est = extract_canonical_splits(est_pruned, sorted_shared)
    s_ref = extract_canonical_splits(ref_pruned, sorted_shared)

    # Step 5: Shared splits
    shared_splits = len(s_est & s_ref)
    n_est = len(s_est)
    n_ref = len(s_ref)

    # Step 6: RF_raw
    rf_raw = n_est + n_ref - 2 * shared_splits

    # Step 7: nRF = RF_raw / (|S_est| + |S_ref|), 0.0 if both are empty
    denom = n_est + n_ref
    nrf = 0.0 if denom == 0 else (float(rf_raw) / float(denom))

    # Patch: ref_split_recovery = shared_splits / |S_ref|
    if n_ref == 0:
        recovery = math.nan
        reason = "reference tree has 0 non-trivial splits (star tree)"
    else:
        recovery = float(shared_splits) / float(n_ref)
        reason = ""

    return RFResult(
        nrf=nrf,
        rf_raw=rf_raw,
        ref_split_recovery=recovery,
        shared_splits=shared_splits,
        n_splits_est=n_est,
        n_splits_ref=n_ref,
        n_shared_taxa=n_shared,
        n_collapsed=n_collapsed,
        reason=reason,
    )


def rf_vs_truth(
    est_newick: str,
    true_newick: str,
    *,
    est_tip_map: Optional[Dict[str, str]] = None,
    ref_tip_map: Optional[Dict[str, str]] = None,
) -> RFResult:
    """
    Computes unrooted RF_raw, nRF, and split recovery of an estimated tree
    against a synthetic binary truth tree (`collapse_zero_length=False`).
    """
    return compute_rf(
        est_newick,
        true_newick,
        collapse_zero_length=False,
        est_tip_map=est_tip_map,
        ref_tip_map=ref_tip_map,
    )


def recovery_vs_resolvable_truth(
    est_newick: str,
    resolvable_true_newick: str,
    *,
    est_tip_map: Optional[Dict[str, str]] = None,
    ref_tip_map: Optional[Dict[str, str]] = None,
) -> RFResult:
    """
    Computes recall (`ref_split_recovery`) and RF metrics of an estimated tree
    against a synthetic resolvable truth tree (where zero-substitution internal
    edges were already contracted into polytomies; `collapse_zero_length=False`).
    """
    return compute_rf(
        est_newick,
        resolvable_true_newick,
        collapse_zero_length=False,
        est_tip_map=est_tip_map,
        ref_tip_map=ref_tip_map,
    )


def check_constraints_satisfied(
    merged_newick: str,
    subset_newicks: List[str],
) -> bool:
    """
    Verifies that `merged_newick` restricted to each subset's tip set equals that
    subset's constraint tree (nRF == 0.0 for every subset with >= 4 taxa).
    """
    for sub_nwk in subset_newicks:
        res = compute_rf(
            merged_newick,
            sub_nwk,
            collapse_zero_length=False,
        )
        if res.n_shared_taxa < 4:
            continue
        if res.rf_raw != 0 or res.nrf != 0.0:
            return False
    return True
