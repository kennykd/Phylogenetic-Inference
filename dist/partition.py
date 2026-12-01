"""
Taxon partitioning strategies for divide-and-conquer phylogenetic inference (Phase 2).

Supported strategies (per D4 & patch):
  - "random": numpy default_rng(seed) permutation split into k near-equal parts.
  - "agglomerative": scipy average-linkage hierarchical clustering on the condensed
    global distance matrix, fcluster(..., maxclust=k), then merging any cluster
    smaller than `min_cluster_size` (default 3) into the nearest cluster by mean
    pairwise distance.

Invariants enforced on every returned partition:
  - Disjoint subsets covering all indices 0..n-1 exactly once.
  - Taxa inside every subset are in strictly ascending global index order.
  - `cluster_sizes_premerge`, `cluster_sizes`, and `effective_k` are recorded.
"""

from dataclasses import dataclass
from typing import List

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform


SUPPORTED_STRATEGIES = ("random", "agglomerative")


@dataclass(frozen=True)
class PartitionResult:
    subsets: List[List[int]]
    cluster_sizes_premerge: List[int]
    cluster_sizes: List[int]
    effective_k: int
    k_nominal: int
    strategy: str


def validate_partition(subsets: List[List[int]], n_taxa: int) -> None:
    """Validates disjointness, full coverage of 0..n_taxa-1, and ascending order."""
    if not subsets:
        raise ValueError("Partition has zero subsets.")
    seen = set()
    for idx, sub in enumerate(subsets):
        if not sub:
            raise ValueError(f"Subset {idx} is empty.")
        if sub != sorted(sub):
            raise ValueError(f"Subset {idx} is not in ascending global index order.")
        for gid in sub:
            if not (0 <= gid < n_taxa):
                raise ValueError(f"Subset {idx} contains out-of-range index {gid} (n={n_taxa}).")
            if gid in seen:
                raise ValueError(f"Duplicate taxon index {gid} across subsets.")
            seen.add(gid)
    if len(seen) != n_taxa:
        raise ValueError(f"Partition covers {len(seen)} taxa, expected {n_taxa}.")


def _partition_random(n_taxa: int, k: int, seed: int) -> PartitionResult:
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n_taxa)
    raw_parts = np.array_split(perm, k)
    subsets = [sorted(int(x) for x in part) for part in raw_parts if len(part) > 0]
    sizes = [len(s) for s in subsets]
    return PartitionResult(
        subsets=subsets,
        cluster_sizes_premerge=list(sizes),
        cluster_sizes=list(sizes),
        effective_k=len(subsets),
        k_nominal=k,
        strategy="random",
    )


def _partition_agglomerative(
    dm: np.ndarray, k: int, min_cluster_size: int = 3
) -> PartitionResult:
    n_taxa = dm.shape[0]
    if k <= 1 or n_taxa <= min_cluster_size:
        sub = list(range(n_taxa))
        return PartitionResult(
            subsets=[sub],
            cluster_sizes_premerge=[n_taxa],
            cluster_sizes=[n_taxa],
            effective_k=1,
            k_nominal=k,
            strategy="agglomerative",
        )

    dm_clean = np.maximum(0.0, 0.5 * (dm + dm.T))
    np.fill_diagonal(dm_clean, 0.0)
    condensed = squareform(dm_clean, checks=False)
    Z = linkage(condensed, method="average")
    labels = fcluster(Z, t=k, criterion="maxclust")

    # Group indices by label, preserving deterministic cluster ordering by label ID
    label_to_members = {}
    for idx, lbl in enumerate(labels):
        label_to_members.setdefault(int(lbl), []).append(idx)

    clusters: List[List[int]] = [
        sorted(members) for _, members in sorted(label_to_members.items())
    ]
    premerge_sizes = [len(c) for c in clusters]

    # Merge any cluster smaller than min_cluster_size into nearest cluster by mean distance
    while len(clusters) > 1:
        small_candidates = [
            (len(c), c[0], idx)
            for idx, c in enumerate(clusters)
            if len(c) < min_cluster_size
        ]
        if not small_candidates:
            break
        small_candidates.sort()
        _, _, small_idx = small_candidates[0]
        small_members = clusters[small_idx]

        best_target = -1
        best_key = (float("inf"), n_taxa)
        for other_idx, other_members in enumerate(clusters):
            if other_idx == small_idx:
                continue
            mean_d = float(np.mean(dm_clean[np.ix_(small_members, other_members)]))
            key = (mean_d, other_members[0])
            if key < best_key:
                best_key = key
                best_target = other_idx

        clusters[best_target] = sorted(clusters[best_target] + small_members)
        del clusters[small_idx]

    final_sizes = [len(c) for c in clusters]
    return PartitionResult(
        subsets=clusters,
        cluster_sizes_premerge=premerge_sizes,
        cluster_sizes=final_sizes,
        effective_k=len(clusters),
        k_nominal=k,
        strategy="agglomerative",
    )


def partition_taxa(
    dm: np.ndarray,
    k: int,
    strategy: str,
    seed: int = 42,
    min_cluster_size: int = 3,
) -> PartitionResult:
    """
    Partitions taxa 0..n-1 into disjoint subsets with strictly ascending global IDs.

    Parameters
    ----------
    dm : np.ndarray
        (n, n) symmetric float64 global distance matrix.
    k : int
        Nominal number of partitions (k >= 1).
    strategy : str
        "random" or "agglomerative".
    seed : int
        RNG seed (used by "random"; ignored by deterministic "agglomerative").
    min_cluster_size : int
        Minimum cluster size for agglomerative post-merge (default 3).
    """
    n_taxa = int(dm.shape[0])
    if dm.ndim != 2 or dm.shape[0] != dm.shape[1]:
        raise ValueError(f"Expected square distance matrix, got shape {dm.shape}.")
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}.")

    strat = strategy.strip().lower()
    if strat == "random":
        res = _partition_random(n_taxa=n_taxa, k=k, seed=seed)
    elif strat == "agglomerative":
        res = _partition_agglomerative(dm=dm, k=k, min_cluster_size=min_cluster_size)
    else:
        raise ValueError(
            f"Unsupported strategy '{strategy}'. Allowed: {SUPPORTED_STRATEGIES}."
        )

    validate_partition(res.subsets, n_taxa)
    return res
