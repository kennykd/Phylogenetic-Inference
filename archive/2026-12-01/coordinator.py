"""
Distributed ZeroMQ ROUTER coordinator for divide-and-conquer phylogenetic inference.

Features:
  - Parallel or serial global distance matrix computation (`dm_mode in {"parallel", "serial"}`)
    using the shared fast `matmul` (or reference `naive`) DM kernel.
  - Reuses the same k OS worker processes across DM_TASK and TASK phases (no second spawn).
  - Partitioning strategies: `random`, `agglomerative` (deterministic, with
    `--min-cluster-size` merging of tiny clusters into nearest by average DM distance),
    and `pivot`.
  - Merging methods:
      * `merge="njmerge"` (default): strictly disjoint partitions (no outgroup added),
        merged via NJMerge (Molloy & Warnow 2019). Catches NJMergeFailure explicitly
        and flags `merge_failed=True` with NO silent fallback.
      * `merge="graft"`: anchor/outgroup backbone grafting in pure Python + NumPy.
  - Validates every returned tree's tip set exactly (raises InvalidOutputError on mismatch).
  - Tracks spawn-inclusive timing, per-stage timings (parse, merge core, serialize),
    ZeroMQ bytes sent/received, cluster diagnostics, and sequence duplicate counts.
"""

import thread_env  # noqa: F401  # Must precede numpy/scipy imports (Part 7.1)

import argparse
import json
import os
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import msgpack
import numpy as np
import zmq
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

from nj_core import InvalidOutputError, NJMergeFailure, TreeStruct, from_newick, to_newick
from njmerge import njmerge_with_timings
from reconstruction import (
    align_fasta_with_mafft,
    compute_distance_matrix,
    configure_blas_threads,
    count_sequence_duplicates,
    encode_sequences,
    reconstruct_tree_from_distance_matrix,
)
from thread_env import (
    get_cpu_topology,
    get_threadpool_info,
    get_usable_cpu_count,
    verify_thread_limit,
)
from tree_methods import build_bme, build_nj, robinson_foulds, validate_tree_tips


# =====================================================================
# 1. PARTITIONING STRATEGIES & GLOBAL DISTANCE MATRIX SLICING
# =====================================================================

def _cluster_medoid(cluster_indices: List[int], global_dm: np.ndarray) -> int:
    """Returns the global index of the medoid (most central taxon) in a cluster."""
    if len(cluster_indices) == 1:
        return cluster_indices[0]
    sub = global_dm[np.ix_(cluster_indices, cluster_indices)]
    return cluster_indices[int(np.argmin(np.sum(sub, axis=1)))]


def _build_clusters_random(
    n: int, k_partitions: int, seed: int = 42
) -> List[List[int]]:
    """Randomly partitions N taxon indices into k balanced disjoint clusters."""
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n).tolist()
    clusters: List[List[int]] = [[] for _ in range(k_partitions)]
    for pos, idx in enumerate(perm):
        clusters[pos % k_partitions].append(idx)
    return clusters


def _enforce_min_cluster_size(
    clusters: List[List[int]],
    global_dm: np.ndarray,
    min_cluster_size: int,
) -> Tuple[List[List[int]], int]:
    """
    Merges any cluster smaller than `min_cluster_size` into its nearest cluster
    by average pairwise DM distance (deterministic lowest-index tie-breaking).
    Returns (updated_clusters, n_small_clusters_merged).
    """
    if min_cluster_size <= 1 or len(clusters) <= 1:
        return clusters, 0

    merged_count = 0
    work = [list(c) for c in clusters]

    while len(work) > 1:
        sizes = [len(c) for c in work]
        min_idx = int(np.argmin(sizes))
        if sizes[min_idx] >= min_cluster_size:
            break

        small = work.pop(min_idx)
        best_target = 0
        best_avg_dist = float("inf")
        for j, cand in enumerate(work):
            avg_d = float(np.mean(global_dm[np.ix_(small, cand)]))
            if avg_d < best_avg_dist:
                best_avg_dist = avg_d
                best_target = j

        work[best_target].extend(small)
        merged_count += 1

    return work, merged_count


def _build_clusters_agglomerative(
    global_dm: np.ndarray,
    k_partitions: int,
    min_cluster_size: int = 3,
) -> Tuple[List[List[int]], int]:
    """
    Partitions N taxa into disjoint clusters using Agglomerative Hierarchical
    Clustering (UPGMA / average linkage) on the pre-computed global distance matrix.

    NOTE (ITEM 4): Agglomerative hierarchical clustering is strictly deterministic;
    random seeds do NOT affect its output.

    If any cluster has size < `min_cluster_size`, each small cluster is merged
    into its nearest cluster by average DM distance (and the merge count is logged).
    """
    sym_dm = 0.5 * (global_dm + global_dm.T)
    np.fill_diagonal(sym_dm, 0.0)
    condensed = squareform(sym_dm, checks=False)
    Z = linkage(condensed, method="average")
    labels = fcluster(Z, t=k_partitions, criterion="maxclust")

    label_map: Dict[int, List[int]] = {}
    for idx, lbl in enumerate(labels):
        label_map.setdefault(int(lbl), []).append(idx)
    clusters = [label_map[k_lbl] for k_lbl in sorted(label_map.keys())]

    # If ties caused more than k_partitions clusters, merge smallest into nearest
    while len(clusters) > k_partitions:
        sizes = [len(c) for c in clusters]
        sm_idx = int(np.argmin(sizes))
        small = clusters.pop(sm_idx)
        best_t = 0
        best_d = float("inf")
        for j, cand in enumerate(clusters):
            d = float(np.mean(global_dm[np.ix_(small, cand)]))
            if d < best_d:
                best_d = d
                best_t = j
        clusters[best_t].extend(small)

    # Preserve pre-merge cluster sizes (R9 amendment: expose singleton outlier splitting)
    premerge_sizes = [len(c) for c in clusters]

    # Enforce minimum cluster size (Item 4)
    clusters, small_merged = _enforce_min_cluster_size(
        clusters, global_dm, min_cluster_size=min_cluster_size
    )
    if small_merged > 0:
        print(
            f"[PARTITION] Agglomerative merged {small_merged} cluster(s) smaller than "
            f"min_cluster_size={min_cluster_size} into nearest clusters "
            f"(premerge={premerge_sizes} -> final={[len(c) for c in clusters]})."
        )

    return clusters, small_merged, premerge_sizes


def _build_clusters_nj_centroid(
    global_taxa: List[str],
    global_dm: np.ndarray,
    k_partitions: int,
    oracle_tree: Optional[TreeStruct] = None,
) -> List[List[int]]:
    """
    Optional oracle-partition control (Round 2 R8: strategy='nj-centroid').
    Performs recursive centroid-edge decomposition of the baseline NJ tree into
    pairwise-disjoint leaf subsets of size at most ceil(n / k), as in Molloy &
    Warnow (2019). Uses the baseline NJ tree -> callers mark partition_oracle=True.
    """
    n = len(global_taxa)
    if k_partitions <= 1 or n <= 1:
        return [list(range(n))]

    tree = oracle_tree if oracle_tree is not None else build_nj(global_taxa, global_dm)
    taxon_to_idx = {t: i for i, t in enumerate(global_taxa)}
    max_subset = (n + k_partitions - 1) // k_partitions  # ceil(n / k)

    # Build undirected adjacency of tree (node IDs 0..n_nodes-1; tips 0..n-1)
    n_nodes = tree.n_nodes
    adj: List[List[int]] = [[] for _ in range(n_nodes)]
    for u in range(n_nodes):
        for ch in tree.children[u]:
            adj[u].append(ch)
            adj[ch].append(u)

    def _split_component(comp_nodes: set) -> Tuple[set, set]:
        # Count tips in component and run iterative DFS to find centroid edge
        tip_in_comp = {u for u in comp_nodes if u < tree.n_tips}
        total_tips = len(tip_in_comp)
        start = next(iter(comp_nodes))
        parent_map = {start: -1}
        order = [start]
        stack = [start]
        while stack:
            u = stack.pop()
            for nb in adj[u]:
                if nb in comp_nodes and nb not in parent_map:
                    parent_map[nb] = u
                    order.append(nb)
                    stack.append(nb)

        sub_tips = {u: (1 if u < tree.n_tips else 0) for u in order}
        best_u = -1
        best_min_side = -1
        for u in reversed(order):
            p = parent_map[u]
            if p != -1:
                sub_tips[p] += sub_tips[u]
                side_a = sub_tips[u]
                side_b = total_tips - side_a
                ms = min(side_a, side_b)
                if ms > best_min_side:
                    best_min_side = ms
                    best_u = u

        # Collect nodes in best_u's subtree vs complement
        part_a = set()
        st2 = [best_u]
        blocked = parent_map[best_u]
        while st2:
            u = st2.pop()
            part_a.add(u)
            for nb in adj[u]:
                if nb in comp_nodes and nb != blocked and nb not in part_a:
                    st2.append(nb)
        part_b = comp_nodes - part_a
        return part_a, part_b

    components: List[set] = [set(range(n_nodes))]
    while True:
        # Find largest component (by leaf count) exceeding max_subset
        best_idx = -1
        best_sz = max_subset
        for i, comp in enumerate(components):
            sz = sum(1 for u in comp if u < tree.n_tips)
            if sz > best_sz:
                best_sz = sz
                best_idx = i
        if best_idx < 0:
            break
        comp = components.pop(best_idx)
        ca, cb = _split_component(comp)
        components.append(ca)
        components.append(cb)

    clusters: List[List[int]] = []
    for comp in components:
        idxs = sorted(taxon_to_idx[tree.tip_names[u]] for u in comp if u < tree.n_tips)
        if idxs:
            clusters.append(idxs)
    clusters.sort(key=lambda c: c[0])
    return clusters


def _build_clusters_pivot(
    sequences: Dict[str, str],
    global_taxa: List[str],
    global_dm: np.ndarray,
    k_partitions: int,
) -> Tuple[List[List[int]], List[int]]:
    """
    Load-balanced farthest-first pivot clustering on global_dm.
    Returns (clusters, pivot_indices).
    """
    n = len(global_taxa)
    valid_counts = [
        sum(1 for ch in sequences[t] if ch in ("A", "C", "G", "T"))
        for t in global_taxa
    ]
    first_pivot = int(np.argmax(valid_counts))
    pivot_indices = [first_pivot]
    min_dist_to_pivots = global_dm[first_pivot].copy()

    for _ in range(1, k_partitions):
        for idx in pivot_indices:
            min_dist_to_pivots[idx] = -1.0
        next_pivot = int(np.argmax(min_dist_to_pivots))
        pivot_indices.append(next_pivot)
        min_dist_to_pivots = np.minimum(min_dist_to_pivots, global_dm[next_pivot])

    dist_to_pivots = global_dm[pivot_indices, :]
    base_cap = n // k_partitions
    capacities = [
        base_cap + (1 if c < (n % k_partitions) else 0)
        for c in range(k_partitions)
    ]
    clusters: List[List[int]] = [[] for _ in range(k_partitions)]
    assigned = np.zeros(n, dtype=bool)

    for c, p_idx in enumerate(pivot_indices):
        clusters[c].append(p_idx)
        assigned[p_idx] = True

    remaining = [i for i in range(n) if not assigned[i]]
    sorted_dists = np.sort(dist_to_pivots[:, remaining], axis=0)
    margins = sorted_dists[1] - sorted_dists[0]
    order = [remaining[i] for i in np.argsort(-margins)]

    for idx in order:
        pref_clusters = np.argsort(dist_to_pivots[:, idx])
        for c in pref_clusters:
            if len(clusters[int(c)]) < capacities[int(c)]:
                clusters[int(c)].append(idx)
                assigned[idx] = True
                break

    return clusters, pivot_indices


def partition_and_slice_detailed(
    sequences: Dict[str, str],
    global_taxa: List[str],
    global_dm: np.ndarray,
    k_partitions: int,
    strategy: str = "agglomerative",
    seed: int = 42,
    merge: str = "njmerge",
    min_cluster_size: int = 3,
    oracle_tree: Optional[TreeStruct] = None,
) -> Dict[str, Any]:
    """
    Detailed partitioning and global-DM slicing helper returning pre-merge and
    post-merge cluster diagnostics alongside per-worker slices (R4 & R8).
    """
    n = len(global_taxa)
    strat = strategy.lower()
    is_oracle = strat == "nj-centroid"

    if k_partitions <= 1:
        return {
            "partition_seq_dicts": [sequences],
            "partition_taxa_lists": [list(global_taxa)],
            "partition_sub_dms": [np.ascontiguousarray(global_dm, dtype=np.float64)],
            "anchors": [global_taxa[0]],
            "outgroups": [],
            "cluster_sizes": [n],
            "cluster_sizes_premerge": [n],
            "small_clusters_merged": 0,
            "partition_oracle": is_oracle,
        }

    small_merged = 0
    if strat == "random":
        clusters = _build_clusters_random(n, k_partitions, seed=seed)
        premerge_sizes = [len(c) for c in clusters]
        anchor_indices = [_cluster_medoid(c, global_dm) for c in clusters]
    elif strat in ("agglomerative", "ahc", "hierarchical"):
        clusters, small_merged, premerge_sizes = _build_clusters_agglomerative(
            global_dm, k_partitions, min_cluster_size=min_cluster_size
        )
        anchor_indices = [_cluster_medoid(c, global_dm) for c in clusters]
    elif strat == "pivot":
        clusters, anchor_indices = _build_clusters_pivot(
            sequences, global_taxa, global_dm, k_partitions
        )
        premerge_sizes = [len(c) for c in clusters]
    elif strat == "nj-centroid":
        clusters = _build_clusters_nj_centroid(
            global_taxa, global_dm, k_partitions, oracle_tree=oracle_tree
        )
        premerge_sizes = [len(c) for c in clusters]
        anchor_indices = [_cluster_medoid(c, global_dm) for c in clusters]
    else:
        raise ValueError(f"Unknown partitioning strategy: {strategy}")

    actual_k = len(clusters)
    cluster_sizes = [len(c) for c in clusters]
    anchors = [global_taxa[p_idx] for p_idx in anchor_indices]
    outgroups: List[str] = []
    partition_seq_dicts: List[Dict[str, str]] = []
    partition_taxa_lists: List[List[str]] = []
    partition_sub_dms: List[np.ndarray] = []

    use_outgroup = merge.lower() == "graft" and actual_k > 1

    for c in range(actual_k):
        if use_outgroup:
            a_idx = anchor_indices[c]
            best_other_idx = None
            best_dist = float("inf")
            for other_c in range(actual_k):
                if other_c == c:
                    continue
                other_a_idx = anchor_indices[other_c]
                d = float(global_dm[a_idx, other_a_idx])
                if d < best_dist:
                    best_dist = d
                    best_other_idx = other_a_idx
            outgroups.append(global_taxa[best_other_idx])
            # Preserve global taxon index order (Part 5.4)
            part_indices = sorted(clusters[c] + [best_other_idx])
        else:
            # Strictly disjoint partition for NJMerge, preserving global taxon index order (Part 5.4)
            part_indices = sorted(clusters[c])

        part_taxa = [global_taxa[idx] for idx in part_indices]
        part_seqs = {t: sequences[t] for t in part_taxa}
        sub_dm = np.ascontiguousarray(
            global_dm[np.ix_(part_indices, part_indices)], dtype=np.float64
        )

        partition_seq_dicts.append(part_seqs)
        partition_taxa_lists.append(part_taxa)
        partition_sub_dms.append(sub_dm)

    return {
        "partition_seq_dicts": partition_seq_dicts,
        "partition_taxa_lists": partition_taxa_lists,
        "partition_sub_dms": partition_sub_dms,
        "anchors": anchors,
        "outgroups": outgroups,
        "cluster_sizes": cluster_sizes,
        "cluster_sizes_premerge": premerge_sizes,
        "small_clusters_merged": small_merged,
        "partition_oracle": is_oracle,
    }


def partition_and_slice(
    sequences: Dict[str, str],
    global_taxa: List[str],
    global_dm: np.ndarray,
    k_partitions: int,
    strategy: str = "agglomerative",
    seed: int = 42,
    merge: str = "njmerge",
    min_cluster_size: int = 3,
    oracle_tree: Optional[TreeStruct] = None,
) -> Tuple[
    List[Dict[str, str]],
    List[List[str]],
    List[np.ndarray],
    List[str],
    List[str],
    List[int],
    int,
]:
    """Backward-compatible 7-tuple wrapper around `partition_and_slice_detailed`."""
    d = partition_and_slice_detailed(
        sequences=sequences,
        global_taxa=global_taxa,
        global_dm=global_dm,
        k_partitions=k_partitions,
        strategy=strategy,
        seed=seed,
        merge=merge,
        min_cluster_size=min_cluster_size,
        oracle_tree=oracle_tree,
    )
    return (
        d["partition_seq_dicts"],
        d["partition_taxa_lists"],
        d["partition_sub_dms"],
        d["anchors"],
        d["outgroups"],
        d["cluster_sizes"],
        d["small_clusters_merged"],
    )


# =====================================================================
# 2. PURE PYTHON + NUMPY GRAFT MERGE (KEPT AS merge="graft" COMPARATOR)
# =====================================================================

def _extract_rooted_clade_struct(
    tree: TreeStruct, outgroup_taxon: str
) -> Tuple[List[List[Tuple[int, float]]], int, Dict[int, str], float]:
    """
    Given a worker TreeStruct containing cluster C_i plus outgroup r_i,
    removes r_i and returns a directed rooted representation of C_i:
      (children_with_len, clade_root_id, tip_label_map, bridge_len)
    Pure Python (no skbio), iterative (no recursion limit).
    """
    n_nodes = tree.n_nodes
    adj: List[List[Tuple[int, float]]] = [[] for _ in range(n_nodes)]
    for u in range(n_nodes):
        for ch in tree.children[u]:
            bl = float(tree.branch_lengths[ch])
            adj[u].append((ch, bl))
            adj[ch].append((u, bl))

    # Suppress degree-2 root if present (unrooted representation)
    if len(adj[tree.root]) == 2:
        (a, la), (b, lb) = adj[tree.root]
        comb = la + lb
        adj[a] = [(x, l) for x, l in adj[a] if x != tree.root] + [(b, comb)]
        adj[b] = [(x, l) for x, l in adj[b] if x != tree.root] + [(a, comb)]
        adj[tree.root] = []

    out_idx = tree.tip_names.index(outgroup_taxon)
    if len(adj[out_idx]) != 1:
        raise InvalidOutputError(
            f"Outgroup tip '{outgroup_taxon}' has unexpected degree {len(adj[out_idx])}."
        )
    attach_node, bridge_len = adj[out_idx][0]
    adj[attach_node] = [(x, l) for x, l in adj[attach_node] if x != out_idx]
    adj[out_idx] = []

    # Direct remaining component outward from attach_node
    directed_kids: List[List[Tuple[int, float]]] = [[] for _ in range(n_nodes)]
    visited = [False] * n_nodes
    visited[attach_node] = True
    queue = [attach_node]
    head = 0
    while head < len(queue):
        u = queue[head]
        head += 1
        for nb, bl in adj[u]:
            if not visited[nb]:
                visited[nb] = True
                directed_kids[u].append((nb, bl))
                queue.append(nb)

    clade_root = attach_node
    # Collapse unary root if attach_node is an internal node with 1 child
    while clade_root >= tree.n_tips and len(directed_kids[clade_root]) == 1:
        only_ch, extra_l = directed_kids[clade_root][0]
        bridge_len += extra_l
        clade_root = only_ch

    tip_labels = {
        i: tree.tip_names[i]
        for i in range(tree.n_tips)
        if i != out_idx and visited[i]
    }
    return directed_kids, clade_root, tip_labels, bridge_len


def merge_subtrees_graft(
    worker_newicks: List[str],
    anchors: List[str],
    outgroups: List[str],
    global_taxa: List[str],
    global_dm: np.ndarray,
    algorithm: str = "NJ",
    bme_max_nni_passes: Optional[int] = None,
) -> Tuple[str, Dict[str, float]]:
    """
    Merges k worker subtrees via backbone anchor grafting in pure Python + NumPy.
    Returns (merged_newick, timings_dict) with separate parse, merge_core, serialize.
    """
    t0 = time.perf_counter()
    worker_trees = [from_newick(nwk) for nwk in worker_newicks]
    t1 = time.perf_counter()

    k = len(anchors)
    if k == 1:
        nwk = to_newick(worker_trees[0])
        t2 = time.perf_counter()
        return nwk, {
            "tree_parse_sec": t1 - t0,
            "merge_core_sec": 0.0,
            "tree_serialize_sec": t2 - t1,
        }

    # Build backbone TreeStruct over the k anchors
    taxon_to_idx = {t: i for i, t in enumerate(global_taxa)}
    anchor_indices = [taxon_to_idx[a] for a in anchors]
    anchor_dm = np.ascontiguousarray(
        global_dm[np.ix_(anchor_indices, anchor_indices)], dtype=np.float64
    )
    algo = algorithm.upper()
    if algo == "NJ":
        backbone = build_nj(anchors, anchor_dm)
    elif algo == "BME":
        backbone = build_bme(anchors, anchor_dm, nni=True, max_nni_passes=bme_max_nni_passes)
    else:
        raise ValueError(f"Unknown algorithm: {algorithm}")

    # Assemble combined tree in temporary node arrays
    tmp_children: List[List[int]] = [list(ch) for ch in backbone.children]
    tmp_parent: List[int] = [int(p) for p in backbone.parent]
    tmp_bl: List[float] = [float(b) for b in backbone.branch_lengths]
    tmp_label: List[str] = [
        backbone.tip_names[i] if i < backbone.n_tips else ""
        for i in range(backbone.n_nodes)
    ]

    for i in range(k):
        anchor_id = anchors[i]
        outgroup_id = outgroups[i]
        clade_kids, clade_root, tip_labels, _ = _extract_rooted_clade_struct(
            worker_trees[i], outgroup_id
        )

        # Copy clade nodes into tmp_* arrays iteratively
        local_to_global: Dict[int, int] = {}
        stack = [clade_root]
        while stack:
            u = stack.pop()
            g_u = len(tmp_children)
            local_to_global[u] = g_u
            tmp_children.append([])
            tmp_parent.append(-1)
            tmp_bl.append(0.0)
            tmp_label.append(tip_labels.get(u, ""))
            for ch, _ in clade_kids[u]:
                stack.append(ch)

        anchor_global_in_clade = -1
        for u, g_u in local_to_global.items():
            if tip_labels.get(u) == anchor_id:
                anchor_global_in_clade = g_u
            for ch, bl in clade_kids[u]:
                g_ch = local_to_global[ch]
                tmp_children[g_u].append(g_ch)
                tmp_parent[g_ch] = g_u
                tmp_bl[g_ch] = bl

        g_clade_root = local_to_global[clade_root]

        # Compute depth of anchor_id within its clade
        depth_in_clade = 0.0
        curr = anchor_global_in_clade
        while curr >= 0 and curr != g_clade_root:
            depth_in_clade += tmp_bl[curr]
            curr = tmp_parent[curr]

        # Replace backbone leaf i (which corresponds to anchors[i]) with g_clade_root
        bb_leaf = i
        bb_parent = tmp_parent[bb_leaf]
        anchor_branch_len = tmp_bl[bb_leaf]
        tmp_bl[g_clade_root] = max(0.0, anchor_branch_len - depth_in_clade)
        tmp_parent[g_clade_root] = bb_parent
        pos = tmp_children[bb_parent].index(bb_leaf)
        tmp_children[bb_parent][pos] = g_clade_root
        tmp_parent[bb_leaf] = -1

    # Repack reachable nodes into canonical TreeStruct (tips 0..N-1)
    leaf_nodes: List[int] = []
    internal_nodes: List[int] = []
    stack = [backbone.root]
    while stack:
        u = stack.pop()
        if not tmp_children[u]:
            leaf_nodes.append(u)
        else:
            internal_nodes.append(u)
            for ch in reversed(tmp_children[u]):
                stack.append(ch)

    old_to_new: Dict[int, int] = {}
    tip_names: List[str] = []
    for new_i, old_u in enumerate(leaf_nodes):
        old_to_new[old_u] = new_i
        tip_names.append(tmp_label[old_u])

    offset = len(leaf_nodes)
    for idx_i, old_u in enumerate(internal_nodes):
        old_to_new[old_u] = offset + idx_i

    total = offset + len(internal_nodes)
    parent_arr = np.full(total, -1, dtype=np.int32)
    bl_arr = np.zeros(total, dtype=np.float64)
    children_list: List[List[int]] = [[] for _ in range(total)]

    for old_u, new_u in old_to_new.items():
        if old_u != backbone.root:
            parent_arr[new_u] = old_to_new[tmp_parent[old_u]]
            bl_arr[new_u] = tmp_bl[old_u]
        children_list[new_u] = [old_to_new[ch] for ch in tmp_children[old_u]]

    merged_tree = TreeStruct(
        tip_names=tip_names,
        parent=parent_arr,
        children=children_list,
        branch_lengths=bl_arr,
        root=old_to_new[backbone.root],
    )
    t2 = time.perf_counter()

    merged_newick = to_newick(merged_tree)
    t3 = time.perf_counter()

    return merged_newick, {
        "tree_parse_sec": t1 - t0,
        "merge_core_sec": t2 - t1,
        "tree_serialize_sec": t3 - t2,
    }


# =====================================================================
# 3. PARALLEL DM OVER ZEROMQ HELPER (ITEM 5)
# =====================================================================

def compute_parallel_dm_via_workers(
    router: zmq.Socket,
    ready_workers: List[bytes],
    sequences: Dict[str, str],
    distance_model: str = "jc69",
    dm_kernel: str = "matmul",
) -> Tuple[List[str], np.ndarray, int, int]:
    """
    Splits rows 0..N into k equal row blocks, sends DM_TASK MsgPack payloads
    to the k ready workers, receives DM_RESULT blocks, assembles the N x N
    matrix, asserts max asymmetry < 1e-12, and symmetrizes.

    Returns (global_taxa, global_dm, bytes_sent, bytes_received).
    """
    global_taxa, codes = encode_sequences(sequences)
    n = len(global_taxa)
    k = len(ready_workers)
    codes_bytes = codes.tobytes()
    codes_shape = list(codes.shape)

    bytes_sent = 0
    bytes_received = 0

    # Split rows [0, N) into k nearly-equal contiguous row blocks
    base_rows = n // k
    rem = n % k
    row_ranges: List[Tuple[int, int]] = []
    curr = 0
    for i in range(k):
        cnt = base_rows + (1 if i < rem else 0)
        row_ranges.append((curr, curr + cnt))
        curr += cnt

    # Dispatch DM_TASK to each worker
    for task_id, (worker_identity, (r_start, r_end)) in enumerate(
        zip(ready_workers, row_ranges)
    ):
        payload = msgpack.packb(
            {
                "type": "DM_TASK",
                "task_id": task_id,
                "codes_bytes": codes_bytes,
                "codes_shape": codes_shape,
                "row_start": r_start,
                "row_end": r_end,
                "distance_model": distance_model,
                "dm_kernel": dm_kernel,
            },
            use_bin_type=True,
        )
        bytes_sent += len(payload)
        router.send_multipart([worker_identity, payload])

    # Collect DM_RESULT blocks
    global_dm = np.empty((n, n), dtype=np.float64)
    received = 0
    while received < k:
        _, packed_msg = router.recv_multipart()
        bytes_received += len(packed_msg)
        msg = msgpack.unpackb(packed_msg, raw=False)
        if msg.get("type") != "DM_RESULT":
            continue
        if msg.get("status") != "SUCCESS":
            raise RuntimeError(
                f"Worker {msg.get('worker_id')} failed on DM_TASK {msg.get('task_id')}: "
                f"{msg.get('error')}"
            )
        r_start = int(msg["row_start"])
        r_end = int(msg["row_end"])
        blk_shape = tuple(msg["dm_block_shape"])
        blk = np.frombuffer(msg["dm_block_bytes"], dtype=np.float64).reshape(blk_shape)
        global_dm[r_start:r_end, :] = blk
        received += 1

    # Verify symmetry before symmetrizing (Item 5)
    max_asym = float(np.max(np.abs(global_dm - global_dm.T))) if n > 0 else 0.0
    if max_asym >= 1e-12:
        raise AssertionError(
            f"Parallel DM asymmetry {max_asym:.3e} >= 1e-12!"
        )
    global_dm = 0.5 * (global_dm + global_dm.T)
    np.fill_diagonal(global_dm, 0.0)
    return global_taxa, global_dm, bytes_sent, bytes_received


# =====================================================================
# 4. ZEROMQ DISTRIBUTED COORDINATOR PIPELINE
# =====================================================================

def run_distributed_pipeline(
    fasta_path: str,
    output_prefix: str,
    k_partitions: int = 4,
    algorithm: str = "NJ",
    distance_model: str = "jc69",
    strategy: str = "agglomerative",
    seed: int = 42,
    port: int = 5555,
    prealigned_sequences: Optional[Dict[str, str]] = None,
    merge: str = "njmerge",
    dm_mode: str = "parallel",
    dm_kernel: str = "matmul",
    min_cluster_size: int = 3,
    blas_threads: int = 1,
    bme_max_nni_passes: Optional[int] = None,
    oracle_tree: Optional[TreeStruct] = None,
) -> Tuple[Optional[str], Dict[str, Any]]:
    """
    Spawns k ZeroMQ worker processes, computes global DM (parallel or serial),
    partitions taxa & slices sub-matrices, reuses the same workers for subtree
    building (NJ or BME), merges subtrees (NJMerge or graft), validates tip set,
    and cleanly terminates workers.

    If NJMerge raises NJMergeFailure, returns (None, metrics) with
    metrics["merge_failed"] = True and NO silent fallback tree.

    Raises InvalidOutputError if a returned tree's tip set does not match the
    full taxon set exactly.
    """
    if merge not in ("njmerge", "graft"):
        raise ValueError(f"Unknown merge method: {merge}. Expected 'njmerge' or 'graft'.")
    if dm_mode not in ("parallel", "serial"):
        raise ValueError(f"Unknown dm_mode: {dm_mode}. Expected 'parallel' or 'serial'.")

    env_updates = configure_blas_threads(blas_threads)
    worker_env = os.environ.copy()
    worker_env.update(env_updates)

    cpu_topo = get_cpu_topology()
    usable_cpus = int(cpu_topo["logical_cores"])
    phys_cores = cpu_topo["physical_cores"]
    oversubscribed = k_partitions > usable_cpus
    oversubscribed_physical = (
        bool(k_partitions > phys_cores) if isinstance(phys_cores, int) else None
    )
    if oversubscribed:
        print(
            f"[WARNING] Oversubscribed run: k_partitions={k_partitions} > "
            f"usable_cpus={usable_cpus}. Results measure scheduling contention, not scaling."
        )

    coord_thread_info = get_threadpool_info()
    verify_thread_limit(blas_threads, coord_thread_info)

    if prealigned_sequences is not None:
        sequences = prealigned_sequences
    else:
        aligned_fasta = f"{output_prefix}_aligned.fasta"
        sequences = align_fasta_with_mafft(fasta_path, aligned_fasta)

    n_unique_seqs, n_duplicate_seqs = count_sequence_duplicates(sequences)

    context = zmq.Context()
    router = context.socket(zmq.ROUTER)
    router.bind(f"tcp://127.0.0.1:{port}")

    bytes_sent = 0
    bytes_received = 0
    worker_script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "worker.py")

    # Spawn k independent OS worker processes and time spawn+READY handshake
    t_spawn0 = time.perf_counter()
    workers: List[subprocess.Popen] = []
    for i in range(k_partitions):
        w_id = f"worker-{i + 1}"
        proc = subprocess.Popen(
            [sys.executable, worker_script, w_id, str(port)],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            env=worker_env,
        )
        workers.append(proc)

    merged_newick: Optional[str] = None
    merge_failed = False
    merge_error = ""
    worker_thread_infos: Dict[str, Any] = {}

    try:
        # 1. Wait for all k workers to send READY
        ready_workers: List[bytes] = []
        while len(ready_workers) < k_partitions:
            identity, packed_msg = router.recv_multipart()
            bytes_received += len(packed_msg)
            msg = msgpack.unpackb(packed_msg, raw=False)
            if msg.get("type") == "READY":
                ready_workers.append(identity)
                w_tp = msg.get("threadpool_info")
                if w_tp is not None:
                    verify_thread_limit(blas_threads, w_tp)
                    worker_thread_infos[str(msg.get("worker_id", identity.decode("utf-8", errors="replace")))] = w_tp
        t_spawn1 = time.perf_counter()
        spawn_ready_sec = t_spawn1 - t_spawn0

        # Wall-clock timer starts AFTER workers are READY (preserves existing meaning)
        t_start = time.perf_counter()

        # 2. Compute global pairwise-deletion distance matrix (parallel or serial)
        t_dm0 = time.perf_counter()
        if dm_mode == "parallel":
            global_taxa, global_dm, dm_sent, dm_recv = compute_parallel_dm_via_workers(
                router=router,
                ready_workers=ready_workers,
                sequences=sequences,
                distance_model=distance_model,
                dm_kernel=dm_kernel,
            )
            bytes_sent += dm_sent
            bytes_received += dm_recv
        else:
            global_taxa, global_dm = compute_distance_matrix(
                sequences, model=distance_model, kernel=dm_kernel
            )
        t_dm1 = time.perf_counter()

        # 3. Partition sequences & slice global_dm into sub-matrices
        t_part0 = time.perf_counter()
        p_info = partition_and_slice_detailed(
            sequences=sequences,
            global_taxa=global_taxa,
            global_dm=global_dm,
            k_partitions=k_partitions,
            strategy=strategy,
            seed=seed,
            merge=merge,
            min_cluster_size=min_cluster_size,
            oracle_tree=oracle_tree,
        )
        t_part1 = time.perf_counter()

        partition_seq_dicts = p_info["partition_seq_dicts"]
        partition_taxa_lists = p_info["partition_taxa_lists"]
        partition_sub_dms = p_info["partition_sub_dms"]
        anchors = p_info["anchors"]
        outgroups = p_info["outgroups"]
        cluster_sizes = p_info["cluster_sizes"]
        cluster_sizes_premerge = p_info["cluster_sizes_premerge"]
        small_clusters_merged = p_info["small_clusters_merged"]
        partition_oracle = bool(p_info["partition_oracle"])

        effective_k = len(partition_taxa_lists)
        idle_workers = max(0, k_partitions - effective_k)
        if idle_workers > 0:
            print(
                f"[WORKERS] {idle_workers} worker(s) idle "
                f"(effective_k={effective_k} < nominal k={k_partitions})."
            )
        largest_cluster_fraction = (
            max(cluster_sizes) / float(len(global_taxa)) if global_taxa else 0.0
        )
        cluster_size_min = min(cluster_sizes) if cluster_sizes else 0
        cluster_size_max = max(cluster_sizes) if cluster_sizes else 0
        mean_cluster_sz = float(np.mean(cluster_sizes)) if cluster_sizes else 0.0
        size_imbalance = (
            (cluster_size_max / mean_cluster_sz) if mean_cluster_sz > 0.0 else 1.0
        )

        # 4. Dispatch TREE TASK payloads to the SAME workers (reused, no second spawn)
        t_tree_disp0 = time.perf_counter()
        # Handle nj-centroid where effective_k may exceed nominal k_partitions by 1..2
        # by round-robin queuing tasks across the spawned worker pool cleanly.
        worker_newicks_map: Dict[int, str] = {}
        worker_timings: List[Dict[str, Any]] = []
        next_task_idx = 0
        in_flight = 0

        def _send_tree_task(w_ident: bytes, t_id: int) -> None:
            nonlocal bytes_sent
            part_seqs = partition_seq_dicts[t_id]
            part_taxa = partition_taxa_lists[t_id]
            sub_dm = partition_sub_dms[t_id]
            payload = msgpack.packb(
                {
                    "type": "TASK",
                    "task_id": t_id,
                    "sequences": part_seqs,
                    "taxa": part_taxa,
                    "distance_matrix_bytes": sub_dm.tobytes(),
                    "distance_matrix_shape": list(sub_dm.shape),
                    "algorithm": algorithm,
                    "distance_model": distance_model,
                    "dm_kernel": dm_kernel,
                    "bme_max_nni_passes": bme_max_nni_passes,
                },
                use_bin_type=True,
            )
            bytes_sent += len(payload)
            router.send_multipart([w_ident, payload])

        initial_batch = min(effective_k, len(ready_workers))
        for slot in range(initial_batch):
            _send_tree_task(ready_workers[slot], next_task_idx)
            next_task_idx += 1
            in_flight += 1

        # 5. Collect RESULT payloads from all active workers (dispatching queued tasks if effective_k > k)
        while len(worker_newicks_map) < effective_k:
            w_ident, packed_msg = router.recv_multipart()
            bytes_received += len(packed_msg)
            msg = msgpack.unpackb(packed_msg, raw=False)
            if msg.get("type") == "RESULT":
                in_flight -= 1
                if msg.get("status") != "SUCCESS":
                    raise RuntimeError(
                        f"Worker {msg.get('worker_id')} failed on task {msg.get('task_id')}: "
                        f"{msg.get('error')}"
                    )
                t_id = int(msg["task_id"])
                worker_newicks_map[t_id] = msg["newick"]
                worker_timings.append(msg["timings"])
                if next_task_idx < effective_k:
                    _send_tree_task(w_ident, next_task_idx)
                    next_task_idx += 1
                    in_flight += 1

        t_workers_done = time.perf_counter()
        worker_newicks = [worker_newicks_map[i] for i in range(effective_k)]

        # 6. Merge subtrees (NJMerge or graft)
        t_merge0 = time.perf_counter()
        merge_timings: Dict[str, Any] = {
            "tree_parse_sec": 0.0,
            "merge_core_sec": 0.0,
            "tree_serialize_sec": 0.0,
            "njmerge_proposals_examined": 0,
            "njmerge_rule1_rejections": 0,
            "njmerge_rule2_rejections": 0,
            "njmerge_compat_checks": 0,
        }

        if merge == "njmerge":
            try:
                merged_newick, merge_timings = njmerge_with_timings(
                    taxa=global_taxa,
                    D=global_dm,
                    constraint_newicks=worker_newicks,
                )
            except NJMergeFailure as exc:
                # Defensive catch: flag merge_failed=True, NO silent fallback tree!
                merge_failed = True
                merge_error = str(exc)
                merged_newick = None
                if getattr(exc, "diagnostics", None):
                    merge_timings.update(exc.diagnostics)
        else:
            merged_newick, graft_timings = merge_subtrees_graft(
                worker_newicks=worker_newicks,
                anchors=anchors,
                outgroups=outgroups,
                global_taxa=global_taxa,
                global_dm=global_dm,
                algorithm=algorithm,
                bme_max_nni_passes=bme_max_nni_passes,
            )
            merge_timings.update(graft_timings)
        t_merge1 = time.perf_counter()

        # Distributed wall-clock timer ends right after final Newick serialization (Part 6.2 & 6.3).
        # Tip-set validation, STOP messages, RF scoring, and file writes are OUTSIDE the timer.
        t_end = time.perf_counter()

        # Runtime proof (Part 1.3): compiled tree libraries must not be loaded in timed path
        assert "skbio" not in sys.modules, "skbio must not be imported during distributed pipeline!"
        assert "dendropy" not in sys.modules, "dendropy must not be imported during distributed pipeline!"

        # 7. Validate every returned tree OUTSIDE timer: tip set must equal full taxon set exactly
        if merged_newick is not None:
            parsed_final = from_newick(merged_newick)
            validate_tree_tips(parsed_final, global_taxa)

        # 8. Send STOP to all k workers
        stop_msg = msgpack.packb({"type": "STOP"}, use_bin_type=True)
        for worker_identity in ready_workers:
            bytes_sent += len(stop_msg)
            router.send_multipart([worker_identity, stop_msg])

    finally:
        for proc in workers:
            try:
                rc = proc.wait(timeout=5)
                if rc != 0:
                    out_txt = proc.stdout.read() if proc.stdout else ""
                    raise RuntimeError(f"Worker process exited with code {rc}: {out_txt}")
            except subprocess.TimeoutExpired:
                proc.kill()
        router.close()
        context.term()

    max_worker_sec = max((float(t["total_worker_sec"]) for t in worker_timings), default=0.0)
    worker_computes = [float(t.get("tree_compute_sec", 0.0)) for t in worker_timings]
    worker_build_sum_sec = float(sum(worker_computes))
    worker_build_max_sec = float(max(worker_computes, default=0.0))
    worker_build_mean_sec = (
        worker_build_sum_sec / float(effective_k) if effective_k > 0 else 0.0
    )
    load_imbalance = (
        worker_build_max_sec / worker_build_mean_sec
        if worker_build_mean_sec > 0.0
        else 1.0
    )
    parallel_efficiency = (
        worker_build_sum_sec / (float(effective_k) * worker_build_max_sec)
        if (effective_k > 0 and worker_build_max_sec > 0.0)
        else 1.0
    )
    max_worker_serialize = max((float(t.get("tree_serialize_sec", 0.0)) for t in worker_timings), default=0.0)
    max_bme_passes = max((int(t.get("bme_nni_passes", 0)) for t in worker_timings), default=0)
    sum_bme_swaps = sum((int(t.get("bme_nni_swaps", 0)) for t in worker_timings), 0)
    all_bme_converged = all(bool(t.get("bme_converged", True)) for t in worker_timings)
    bme_pass_cap = max((int(t.get("bme_nni_pass_cap", 0)) for t in worker_timings), default=0)

    dm_sec = t_dm1 - t_dm0
    part_sec = t_part1 - t_part0
    tree_disp_sec = t_workers_done - t_tree_disp0
    merge_sec = t_merge1 - t_merge0
    total_dist_sec = t_end - t_start
    total_with_spawn_sec = spawn_ready_sec + total_dist_sec

    metrics: Dict[str, Any] = {
        "execution_mode": "parallel",
        "spawn_ready_sec": spawn_ready_sec,
        "global_dm_sec": dm_sec,
        "dm_parallel_sec": dm_sec if dm_mode == "parallel" else 0.0,
        "partition_sec": part_sec,
        "parallel_dispatch_sec": tree_disp_sec,
        "tree_dispatch_sec": tree_disp_sec,
        "max_worker_sec": max_worker_sec,
        "tree_compute_sec": worker_build_max_sec,
        "worker_build_sum_sec": worker_build_sum_sec,
        "worker_build_max_sec": worker_build_max_sec,
        "load_imbalance": load_imbalance,
        "parallel_efficiency": parallel_efficiency,
        "tree_serialize_sec": max_worker_serialize + float(merge_timings["tree_serialize_sec"]),
        "tree_parse_sec": float(merge_timings["tree_parse_sec"]),
        "merge_core_sec": float(merge_timings["merge_core_sec"]),
        "merge_sec": merge_sec,
        "total_distributed_sec": total_dist_sec,
        "wall_clock_with_spawn_sec": total_with_spawn_sec,
        "bytes_sent": bytes_sent,
        "bytes_received": bytes_received,
        "merge_method": merge,
        "dm_mode": dm_mode,
        "dm_kernel": dm_kernel,
        "effective_k": effective_k,
        "idle_workers": idle_workers,
        "cluster_sizes": cluster_sizes,
        "cluster_sizes_json": json.dumps(cluster_sizes),
        "cluster_sizes_premerge": cluster_sizes_premerge,
        "cluster_sizes_premerge_json": json.dumps(cluster_sizes_premerge),
        "cluster_size_min": cluster_size_min,
        "cluster_size_max": cluster_size_max,
        "size_imbalance": size_imbalance,
        "largest_cluster_fraction": largest_cluster_fraction,
        "small_clusters_merged": small_clusters_merged,
        "n_clusters_merged_by_min_size": small_clusters_merged,
        "partition_oracle": partition_oracle,
        "n_unique_sequences": n_unique_seqs,
        "n_duplicate_sequences": n_duplicate_seqs,
        "cpu_count": usable_cpus,
        "blas_threads": blas_threads,
        "oversubscribed": oversubscribed,
        "oversubscribed_physical": oversubscribed_physical,
        "bme_nni_passes": max_bme_passes,
        "bme_nni_swaps": sum_bme_swaps,
        "bme_converged": all_bme_converged,
        "bme_nni_pass_cap": bme_pass_cap,
        "njmerge_proposals_examined": int(merge_timings.get("njmerge_proposals_examined", 0)),
        "njmerge_rule1_rejections": int(merge_timings.get("njmerge_rule1_rejections", 0)),
        "njmerge_rule2_rejections": int(merge_timings.get("njmerge_rule2_rejections", 0)),
        "njmerge_compat_checks": int(merge_timings.get("njmerge_compat_checks", 0)),
        "thread_info": {
            "coordinator": coord_thread_info,
            "workers": worker_thread_infos,
        },
        "merge_failed": merge_failed,
        "merge_error": merge_error,
    }
    return merged_newick, metrics


def run_serial_subsets_pipeline(
    fasta_path: str,
    output_prefix: str,
    k_partitions: int = 4,
    algorithm: str = "NJ",
    distance_model: str = "jc69",
    strategy: str = "agglomerative",
    seed: int = 42,
    prealigned_sequences: Optional[Dict[str, str]] = None,
    merge: str = "njmerge",
    dm_kernel: str = "matmul",
    min_cluster_size: int = 3,
    blas_threads: int = 1,
    bme_max_nni_passes: Optional[int] = None,
    oracle_tree: Optional[TreeStruct] = None,
) -> Tuple[Optional[str], Dict[str, Any]]:
    """
    Speedup-decomposition comparator (Round 2 R6: --execution serial-subsets).

    Executes the EXACT same DM, partitioning, subset tree builders, BLAS thread
    limit, and supertree merge as `run_distributed_pipeline`, except all subset
    trees are built sequentially in the coordinator process (no ZeroMQ, no
    worker subprocesses). Allows cleanly separating algorithmic decomposition
    speedup (`baseline / serial-subsets`) from parallel execution speedup
    (`serial-subsets / parallel`).
    """
    if merge not in ("njmerge", "graft"):
        raise ValueError(f"Unknown merge method: {merge}. Expected 'njmerge' or 'graft'.")

    configure_blas_threads(blas_threads)
    cpu_topo = get_cpu_topology()
    usable_cpus = int(cpu_topo["logical_cores"])
    coord_thread_info = get_threadpool_info()
    verify_thread_limit(blas_threads, coord_thread_info)

    if prealigned_sequences is not None:
        sequences = prealigned_sequences
    else:
        aligned_fasta = f"{output_prefix}_aligned.fasta"
        sequences = align_fasta_with_mafft(fasta_path, aligned_fasta)

    n_unique_seqs, n_duplicate_seqs = count_sequence_duplicates(sequences)

    t_start = time.perf_counter()

    # 1. Serial global distance matrix
    t_dm0 = time.perf_counter()
    global_taxa, global_dm = compute_distance_matrix(
        sequences, model=distance_model, kernel=dm_kernel
    )
    t_dm1 = time.perf_counter()

    # 2. Identical partitioning & slicing
    t_part0 = time.perf_counter()
    p_info = partition_and_slice_detailed(
        sequences=sequences,
        global_taxa=global_taxa,
        global_dm=global_dm,
        k_partitions=k_partitions,
        strategy=strategy,
        seed=seed,
        merge=merge,
        min_cluster_size=min_cluster_size,
        oracle_tree=oracle_tree,
    )
    t_part1 = time.perf_counter()

    partition_taxa_lists = p_info["partition_taxa_lists"]
    partition_sub_dms = p_info["partition_sub_dms"]
    anchors = p_info["anchors"]
    outgroups = p_info["outgroups"]
    cluster_sizes = p_info["cluster_sizes"]
    cluster_sizes_premerge = p_info["cluster_sizes_premerge"]
    small_clusters_merged = p_info["small_clusters_merged"]
    partition_oracle = bool(p_info["partition_oracle"])

    effective_k = len(partition_taxa_lists)
    largest_cluster_fraction = (
        max(cluster_sizes) / float(len(global_taxa)) if global_taxa else 0.0
    )
    cluster_size_min = min(cluster_sizes) if cluster_sizes else 0
    cluster_size_max = max(cluster_sizes) if cluster_sizes else 0
    mean_cluster_sz = float(np.mean(cluster_sizes)) if cluster_sizes else 0.0
    size_imbalance = (
        (cluster_size_max / mean_cluster_sz) if mean_cluster_sz > 0.0 else 1.0
    )

    # 3. Sequential in-process subset tree construction
    t_sub0 = time.perf_counter()
    worker_newicks: List[str] = []
    worker_timings: List[Dict[str, Any]] = []
    for part_taxa, sub_dm in zip(partition_taxa_lists, partition_sub_dms):
        nwk, tm = reconstruct_tree_from_distance_matrix(
            taxa=part_taxa,
            dm=sub_dm,
            algorithm=algorithm,
            bme_max_nni_passes=bme_max_nni_passes,
        )
        worker_newicks.append(nwk)
        worker_timings.append(tm)
    t_sub1 = time.perf_counter()

    # 4. Identical merge
    t_merge0 = time.perf_counter()
    merged_newick: Optional[str] = None
    merge_failed = False
    merge_error = ""
    merge_timings: Dict[str, Any] = {
        "tree_parse_sec": 0.0,
        "merge_core_sec": 0.0,
        "tree_serialize_sec": 0.0,
        "njmerge_proposals_examined": 0,
        "njmerge_rule1_rejections": 0,
        "njmerge_rule2_rejections": 0,
        "njmerge_compat_checks": 0,
    }
    if merge == "njmerge":
        try:
            merged_newick, merge_timings = njmerge_with_timings(
                taxa=global_taxa,
                D=global_dm,
                constraint_newicks=worker_newicks,
            )
        except NJMergeFailure as exc:
            merge_failed = True
            merge_error = str(exc)
            merged_newick = None
            if getattr(exc, "diagnostics", None):
                merge_timings.update(exc.diagnostics)
    else:
        merged_newick, graft_timings = merge_subtrees_graft(
            worker_newicks=worker_newicks,
            anchors=anchors,
            outgroups=outgroups,
            global_taxa=global_taxa,
            global_dm=global_dm,
            algorithm=algorithm,
            bme_max_nni_passes=bme_max_nni_passes,
        )
        merge_timings.update(graft_timings)
    t_merge1 = time.perf_counter()

    t_end = time.perf_counter()

    assert "skbio" not in sys.modules, "skbio must not be imported during serial-subsets pipeline!"
    assert "dendropy" not in sys.modules, "dendropy must not be imported during serial-subsets pipeline!"

    # Validate tip set OUTSIDE timer
    if merged_newick is not None:
        parsed_final = from_newick(merged_newick)
        validate_tree_tips(parsed_final, global_taxa)

    worker_computes = [float(t.get("tree_compute_sec", 0.0)) for t in worker_timings]
    worker_build_sum_sec = float(sum(worker_computes))
    worker_build_max_sec = float(max(worker_computes, default=0.0))
    worker_build_mean_sec = (
        worker_build_sum_sec / float(effective_k) if effective_k > 0 else 0.0
    )
    load_imbalance = (
        worker_build_max_sec / worker_build_mean_sec
        if worker_build_mean_sec > 0.0
        else 1.0
    )
    parallel_efficiency = (
        worker_build_sum_sec / (float(effective_k) * worker_build_max_sec)
        if (effective_k > 0 and worker_build_max_sec > 0.0)
        else 1.0
    )
    sum_serialize = sum(float(t.get("tree_serialize_sec", 0.0)) for t in worker_timings)
    max_bme_passes = max((int(t.get("bme_nni_passes", 0)) for t in worker_timings), default=0)
    sum_bme_swaps = sum((int(t.get("bme_nni_swaps", 0)) for t in worker_timings), 0)
    all_bme_converged = all(bool(t.get("bme_converged", True)) for t in worker_timings)
    bme_pass_cap = max((int(t.get("bme_nni_pass_cap", 0)) for t in worker_timings), default=0)

    dm_sec = t_dm1 - t_dm0
    part_sec = t_part1 - t_part0
    sub_sec = t_sub1 - t_sub0
    merge_sec = t_merge1 - t_merge0
    total_sec = t_end - t_start

    metrics: Dict[str, Any] = {
        "execution_mode": "serial-subsets",
        "spawn_ready_sec": 0.0,
        "global_dm_sec": dm_sec,
        "dm_parallel_sec": 0.0,
        "partition_sec": part_sec,
        "parallel_dispatch_sec": sub_sec,
        "tree_dispatch_sec": sub_sec,
        "max_worker_sec": max((float(t["total_worker_sec"]) for t in worker_timings), default=0.0),
        "tree_compute_sec": worker_build_sum_sec,
        "worker_build_sum_sec": worker_build_sum_sec,
        "worker_build_max_sec": worker_build_max_sec,
        "load_imbalance": load_imbalance,
        "parallel_efficiency": parallel_efficiency,
        "tree_serialize_sec": sum_serialize + float(merge_timings["tree_serialize_sec"]),
        "tree_parse_sec": float(merge_timings["tree_parse_sec"]),
        "merge_core_sec": float(merge_timings["merge_core_sec"]),
        "merge_sec": merge_sec,
        "total_distributed_sec": total_sec,
        "wall_clock_with_spawn_sec": total_sec,
        "bytes_sent": 0,
        "bytes_received": 0,
        "merge_method": merge,
        "dm_mode": "serial",
        "dm_kernel": dm_kernel,
        "effective_k": effective_k,
        "idle_workers": 0,
        "cluster_sizes": cluster_sizes,
        "cluster_sizes_json": json.dumps(cluster_sizes),
        "cluster_sizes_premerge": cluster_sizes_premerge,
        "cluster_sizes_premerge_json": json.dumps(cluster_sizes_premerge),
        "cluster_size_min": cluster_size_min,
        "cluster_size_max": cluster_size_max,
        "size_imbalance": size_imbalance,
        "largest_cluster_fraction": largest_cluster_fraction,
        "small_clusters_merged": small_clusters_merged,
        "n_clusters_merged_by_min_size": small_clusters_merged,
        "partition_oracle": partition_oracle,
        "n_unique_sequences": n_unique_seqs,
        "n_duplicate_sequences": n_duplicate_seqs,
        "cpu_count": usable_cpus,
        "blas_threads": blas_threads,
        "oversubscribed": False,
        "oversubscribed_physical": False,
        "bme_nni_passes": max_bme_passes,
        "bme_nni_swaps": sum_bme_swaps,
        "bme_converged": all_bme_converged,
        "bme_nni_pass_cap": bme_pass_cap,
        "njmerge_proposals_examined": int(merge_timings.get("njmerge_proposals_examined", 0)),
        "njmerge_rule1_rejections": int(merge_timings.get("njmerge_rule1_rejections", 0)),
        "njmerge_rule2_rejections": int(merge_timings.get("njmerge_rule2_rejections", 0)),
        "njmerge_compat_checks": int(merge_timings.get("njmerge_compat_checks", 0)),
        "thread_info": {
            "coordinator": coord_thread_info,
            "workers": {},
        },
        "merge_failed": merge_failed,
        "merge_error": merge_error,
    }
    return merged_newick, metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Distributed ZeroMQ Phylogenetic Tree Coordinator"
    )
    parser.add_argument(
        "--fasta",
        default=None,
        help="Optional single FASTA file to run (defaults to h3n2_raw.fasta and h3n2_qc.fasta).",
    )
    parser.add_argument(
        "--k", type=int, default=4, help="Number of worker partitions (default: 4)"
    )
    parser.add_argument(
        "--strategy",
        choices=["agglomerative", "random", "pivot"],
        default="agglomerative",
        help="Partitioning strategy (default: agglomerative).",
    )
    parser.add_argument(
        "--merge",
        choices=["njmerge", "graft"],
        default="njmerge",
        help="Supertree merge method (default: njmerge).",
    )
    parser.add_argument(
        "--dm-mode",
        choices=["parallel", "serial"],
        default="parallel",
        help="Distance matrix execution mode (default: parallel).",
    )
    parser.add_argument(
        "--dm-kernel",
        choices=["matmul", "naive"],
        default="matmul",
        help="Distance matrix kernel (default: matmul).",
    )
    parser.add_argument(
        "--min-cluster-size",
        type=int,
        default=3,
        help="Minimum agglomerative cluster size before merging into nearest (default: 3).",
    )
    parser.add_argument(
        "--blas-threads",
        type=int,
        default=1,
        help="BLAS/OpenMP threads for coordinator and workers (default: 1).",
    )
    parser.add_argument(
        "--bme-max-nni-passes",
        type=int,
        default=None,
        help="Optional cap on BME NNI passes (default: unlimited).",
    )
    parser.add_argument(
        "--seed", type=int, default=42, help="Random seed for random partitioning (default: 42)."
    )
    parser.add_argument(
        "--port", type=int, default=5555, help="ZeroMQ ROUTER port (default: 5555)"
    )
    args = parser.parse_args()

    if args.fasta:
        fasta_files = [(args.fasta, os.path.splitext(os.path.basename(args.fasta))[0])]
    else:
        fasta_files = [
            ("h3n2_raw.fasta", "h3n2_raw"),
            ("h3n2_qc.fasta", "h3n2_qc"),
        ]

    for fasta_file, prefix in fasta_files:
        if not os.path.exists(fasta_file):
            continue

        for algo in ["NJ", "BME"]:
            print(
                f"\n[COORDINATOR] Running Distributed {algo} (k={args.k}, strategy={args.strategy}, "
                f"merge={args.merge}, dm_mode={args.dm_mode}, dm_kernel={args.dm_kernel}) "
                f"on '{fasta_file}'..."
            )
            dist_newick, metrics = run_distributed_pipeline(
                fasta_path=fasta_file,
                output_prefix=prefix,
                k_partitions=args.k,
                algorithm=algo,
                distance_model="jc69",
                strategy=args.strategy,
                seed=args.seed,
                port=args.port,
                merge=args.merge,
                dm_mode=args.dm_mode,
                dm_kernel=args.dm_kernel,
                min_cluster_size=args.min_cluster_size,
                blas_threads=args.blas_threads,
                bme_max_nni_passes=args.bme_max_nni_passes,
            )

            if metrics["merge_failed"] or dist_newick is None:
                print(
                    f"  -> MERGE_FAILED: {metrics['merge_error']} | "
                    f"Clusters: {metrics['cluster_sizes']}"
                )
                continue

            out_file = f"{prefix}_distributed_{algo.lower()}_{args.merge}_k{args.k}.nwk"
            with open(out_file, "w") as f:
                f.write(dist_newick + "\n")

            dist_tree = from_newick(dist_newick)
            rf_str = ""
            baseline_file = f"{prefix}_{algo.lower()}.nwk"
            if os.path.exists(baseline_file):
                base_tree = from_newick(open(baseline_file).read())
                _, rf_val, _ = robinson_foulds(base_tree, dist_tree)
                rf_str = f" | Norm RF vs baseline: {rf_val:.4f}"

            print(
                f"  -> Saved {out_file} ({dist_tree.n_tips} tips) | "
                f"Spawn: {metrics['spawn_ready_sec']:.4f}s | "
                f"DM({args.dm_mode}): {metrics['global_dm_sec']:.4f}s | "
                f"Part: {metrics['partition_sec']:.4f}s | "
                f"Workers: {metrics['tree_dispatch_sec']:.4f}s | "
                f"Merge: {metrics['merge_sec']:.4f}s | "
                f"Total: {metrics['total_distributed_sec']:.4f}s "
                f"(w/ spawn: {metrics['wall_clock_with_spawn_sec']:.4f}s) | "
                f"Clusters: {metrics['cluster_sizes']}"
                f"{rf_str}"
            )
