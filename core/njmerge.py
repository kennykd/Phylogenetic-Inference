"""
NJMerge interface module (ITEM 2 & Addendum B2).

Implements the divide-and-conquer tree merger from:
  Molloy, E. K., & Warnow, T. (2019). "Statistically consistent divide-and-conquer
  pipelines for phylogeny estimation using NJMerge." Algorithms for Molecular
  Biology, 14:14.
  Reference implementation: https://github.com/ekmolloy/njmerge (BSD 3-Clause).

Thin wrapper around `nj_core.neighbor_joining_core` so NJ and NJMerge share
the exact same vectorized Q-matrix, data structures, and tie-breaking.
"""

import time
from typing import Dict, List, Tuple

import numpy as np

from core.nj_core import (
    NJMergeFailure,
    TreeStruct,
    from_newick,
    neighbor_joining_core,
    to_newick,
)

__all__ = ["NJMergeFailure", "njmerge", "njmerge_with_timings"]


def njmerge_with_timings(
    taxa: List[str],
    D: np.ndarray,
    constraint_newicks: List[str],
) -> Tuple[str, Dict[str, float]]:
    """
    Merges unrooted binary constraint trees on pairwise disjoint subsets of
    `taxa` using dissimilarity matrix `D` via NJMerge.

    Returns (newick_str, timings_dict) with separate parse, merge_core, and
    serialize durations (per Addendum A6 / B4).

    Raises NJMergeFailure if no compatible siblinghood exists.
    """
    t0 = time.perf_counter()
    constraint_trees: List[TreeStruct] = [from_newick(nwk) for nwk in constraint_newicks]
    t1 = time.perf_counter()

    diag: Dict[str, int] = {}
    merged_tree = neighbor_joining_core(
        taxa=taxa,
        D=D,
        constraints=constraint_trees,
        diagnostics=diag,
    )
    t2 = time.perf_counter()

    merged_newick = to_newick(merged_tree)
    t3 = time.perf_counter()

    timings: Dict[str, float] = {
        "tree_parse_sec": t1 - t0,
        "merge_core_sec": t2 - t1,
        "tree_serialize_sec": t3 - t2,
        "njmerge_proposals_examined": diag.get("njmerge_proposals_examined", 0),
        "njmerge_rule1_rejections": diag.get("njmerge_rule1_rejections", 0),
        "njmerge_rule2_rejections": diag.get("njmerge_rule2_rejections", 0),
        "njmerge_compat_checks": diag.get("njmerge_compat_checks", 0),
    }
    return merged_newick, timings


def njmerge(
    taxa: List[str],
    D: np.ndarray,
    constraint_newicks: List[str],
) -> str:
    """
    Merges unrooted binary constraint trees on pairwise disjoint subsets covering
    all `taxa` using the full N x N dissimilarity matrix `D`.

    Parameters
    ----------
    taxa : List[str]
        Ordered taxon names matching rows/columns of D.
    D : np.ndarray
        (N, N) symmetric float64 dissimilarity matrix.
    constraint_newicks : List[str]
        Unrooted constraint trees (Newick strings) on pairwise disjoint subsets
        whose union equals `taxa`. Subsets of size 1 or 2 are supported.

    Returns
    -------
    str
        Merged unrooted tree in Newick format.

    Raises
    ------
    NJMergeFailure
        If NJMerge reaches a state with no compatible sibling pair.
    """
    merged_newick, _ = njmerge_with_timings(taxa, D, constraint_newicks)
    return merged_newick
