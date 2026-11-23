import argparse
import os
import subprocess
import sys
import time
from typing import Dict, List, Optional, Tuple
import msgpack
import numpy as np
import zmq
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from skbio import TreeNode
from skbio.tree import rf_dists

from reconstruction import (
    align_fasta_with_mafft,
    compute_distance_matrix,
    reconstruct_tree_from_distance_matrix,
)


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


def _build_clusters_agglomerative(
    global_dm: np.ndarray, k_partitions: int
) -> List[List[int]]:
    """
    Partitions N taxa into k disjoint clusters using Agglomerative Hierarchical
    Clustering (UPGMA / average linkage) on the pre-computed global distance matrix.
    """
    n = global_dm.shape[0]
    sym_dm = 0.5 * (global_dm + global_dm.T)
    np.fill_diagonal(sym_dm, 0.0)
    condensed = squareform(sym_dm, checks=False)
    Z = linkage(condensed, method="average")
    labels = fcluster(Z, t=k_partitions, criterion="maxclust")

    label_map: Dict[int, List[int]] = {}
    for idx, lbl in enumerate(labels):
        label_map.setdefault(int(lbl), []).append(idx)
    clusters = list(label_map.values())

    # Guarantee exactly k_partitions non-empty clusters if ties caused fewer groups
    while len(clusters) < k_partitions:
        largest_i = int(np.argmax([len(c) for c in clusters]))
        big = clusters.pop(largest_i)
        mid = len(big) // 2
        clusters.append(big[:mid])
        clusters.append(big[mid:])

    # If fcluster returned > k_partitions due to zero-distance ties, merge smallest
    while len(clusters) > k_partitions:
        clusters.sort(key=len)
        smallest = clusters.pop(0)
        clusters[0].extend(smallest)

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


def partition_and_slice(
    sequences: Dict[str, str],
    global_taxa: List[str],
    global_dm: np.ndarray,
    k_partitions: int,
    strategy: str = "agglomerative",
    seed: int = 42,
) -> Tuple[List[Dict[str, str]], List[List[str]], List[np.ndarray], List[str], List[str]]:
    """
    Partitions N aligned sequences into k clusters using the requested strategy
    ('random', 'agglomerative', or 'pivot') and slices the pre-computed global
    distance matrix into k corresponding sub-matrices.

    Each partition i contains:
      - Its disjoint cluster C_i (including primary anchor a_i in C_i)
      - One external outgroup anchor r_i (closest anchor from another cluster)
        so the worker's unrooted subtree can be rooted and grafted onto the
        backbone tree of anchors.
    """
    n = len(global_taxa)
    if k_partitions <= 1:
        return (
            [sequences],
            [list(global_taxa)],
            [np.ascontiguousarray(global_dm, dtype=np.float64)],
            [global_taxa[0]],
            [],
        )

    strat = strategy.lower()
    if strat == "random":
        clusters = _build_clusters_random(n, k_partitions, seed=seed)
        anchor_indices = [_cluster_medoid(c, global_dm) for c in clusters]
    elif strat in ("agglomerative", "ahc", "hierarchical"):
        clusters = _build_clusters_agglomerative(global_dm, k_partitions)
        anchor_indices = [_cluster_medoid(c, global_dm) for c in clusters]
    elif strat == "pivot":
        clusters, anchor_indices = _build_clusters_pivot(
            sequences, global_taxa, global_dm, k_partitions
        )
    else:
        raise ValueError(f"Unknown partitioning strategy: {strategy}")

    # Pick external reference outgroup anchor r_c (nearest anchor from another cluster)
    # and slice both sequences & global_dm for each worker
    anchors = [global_taxa[p_idx] for p_idx in anchor_indices]
    outgroups: List[str] = []
    partition_seq_dicts: List[Dict[str, str]] = []
    partition_taxa_lists: List[List[str]] = []
    partition_sub_dms: List[np.ndarray] = []

    for c in range(k_partitions):
        a_idx = anchor_indices[c]
        best_other_idx = None
        best_dist = float("inf")
        for other_c in range(k_partitions):
            if other_c == c:
                continue
            other_a_idx = anchor_indices[other_c]
            d = float(global_dm[a_idx, other_a_idx])
            if d < best_dist:
                best_dist = d
                best_other_idx = other_a_idx
        outgroups.append(global_taxa[best_other_idx])

        part_indices = clusters[c] + [best_other_idx]
        part_taxa = [global_taxa[idx] for idx in part_indices]
        part_seqs = {t: sequences[t] for t in part_taxa}
        sub_dm = np.ascontiguousarray(
            global_dm[np.ix_(part_indices, part_indices)], dtype=np.float64
        )

        partition_seq_dicts.append(part_seqs)
        partition_taxa_lists.append(part_taxa)
        partition_sub_dms.append(sub_dm)

    return (
        partition_seq_dicts,
        partition_taxa_lists,
        partition_sub_dms,
        anchors,
        outgroups,
    )


# =====================================================================
# 2. SUBTREE ROOTING & BACKBONE GRAFTING (SUPERTREE MERGE)
# =====================================================================

def _extract_rooted_cluster_clade(
    subtree_newick: str, outgroup_taxon: str
) -> Tuple[TreeNode, float]:
    """
    Given an unrooted worker subtree containing cluster C_i plus outgroup r_i,
    roots the subtree at r_i and prunes r_i to return the rooted clade for C_i
    along with the bridge branch length connecting r_i to C_i.
    """
    tree = TreeNode.read([subtree_newick])
    out_tip = tree.find(outgroup_taxon)
    bridge_len = float(out_tip.length or 0.0)

    # Root the unrooted tree at the parent of out_tip so out_tip is a direct child of root
    if out_tip.parent is not None and out_tip.parent is not tree:
        tree = tree.root_at(out_tip.parent)
        out_tip = tree.find(outgroup_taxon)

    # Remove the outgroup tip from the root
    root = out_tip.parent
    root.remove(out_tip)

    # If the root now has a single child, collapse the unary root
    if len(root.children) == 1:
        clade = root.children[0]
        clade.parent = None
        bridge_len += float(clade.length or 0.0)
    else:
        clade = root
        clade.parent = None

    return clade, bridge_len


def merge_subtrees(
    worker_newicks: Dict[int, str],
    anchors: List[str],
    outgroups: List[str],
    global_taxa: List[str],
    global_dm: np.ndarray,
    algorithm: str = "NJ",
) -> str:
    """
    Merges k worker subtrees into a unified global phylogenetic tree:
      1. Slices the k x k anchor sub-matrix from global_dm and builds the backbone tree.
      2. Roots each worker's subtree at its external outgroup anchor r_i and prunes r_i.
      3. Grafts each rooted cluster clade into its corresponding anchor position
         on the backbone tree.
    """
    k = len(anchors)
    if k == 1:
        return worker_newicks[0]

    # Slice the k x k anchor distance sub-matrix from the pre-computed global_dm
    taxon_to_idx = {t: i for i, t in enumerate(global_taxa)}
    anchor_indices = [taxon_to_idx[a] for a in anchors]
    anchor_dm = np.ascontiguousarray(
        global_dm[np.ix_(anchor_indices, anchor_indices)], dtype=np.float64
    )
    backbone_nwk, _ = reconstruct_tree_from_distance_matrix(
        taxa=anchors, dm=anchor_dm, algorithm=algorithm
    )
    backbone_tree = TreeNode.read([backbone_nwk])

    for i in range(k):
        anchor_id = anchors[i]
        outgroup_id = outgroups[i]
        clade, _ = _extract_rooted_cluster_clade(worker_newicks[i], outgroup_id)

        # Find the anchor leaf in the backbone tree and replace it with the rooted clade
        anchor_leaf = backbone_tree.find(anchor_id)
        parent = anchor_leaf.parent
        anchor_branch_len = float(anchor_leaf.length or 0.0)

        # Estimate internal eccentricity of anchor_id within its clade so backbone distances match
        internal_anchor = clade.find(anchor_id)
        depth_in_clade = 0.0
        curr = internal_anchor
        while curr is not None and curr is not clade:
            depth_in_clade += float(curr.length or 0.0)
            curr = curr.parent

        clade.length = max(0.0, anchor_branch_len - depth_in_clade)

        idx = parent.children.index(anchor_leaf)
        parent.children[idx] = clade
        clade.parent = parent
        anchor_leaf.parent = None

    return str(backbone_tree).strip()


# =====================================================================
# 3. ZEROMQ DISTRIBUTED COORDINATOR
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
) -> Tuple[str, Dict[str, float]]:
    """
    Spawns k ZeroMQ worker processes, pre-computes the global distance matrix,
    partitions sequences & slices sub-matrices, dispatches MsgPack tasks in
    parallel, merges the returned subtrees, and terminates the workers.
    """
    if prealigned_sequences is not None:
        sequences = prealigned_sequences
    else:
        aligned_fasta = f"{output_prefix}_aligned.fasta"
        sequences = align_fasta_with_mafft(fasta_path, aligned_fasta)

    context = zmq.Context()
    router = context.socket(zmq.ROUTER)
    router.bind(f"tcp://127.0.0.1:{port}")

    # Spawn k independent OS worker processes
    workers = []
    for i in range(k_partitions):
        w_id = f"worker-{i + 1}"
        proc = subprocess.Popen(
            [sys.executable, "worker.py", w_id, str(port)],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        workers.append(proc)

    try:
        # 1. Wait for all k workers to send READY
        ready_workers: List[bytes] = []
        while len(ready_workers) < k_partitions:
            identity, packed_msg = router.recv_multipart()
            msg = msgpack.unpackb(packed_msg, raw=False)
            if msg.get("type") == "READY":
                ready_workers.append(identity)

        t_start = time.perf_counter()

        # 2. Pre-compute 1x global pairwise-deletion distance matrix on Coordinator
        t_dm0 = time.perf_counter()
        global_taxa, global_dm = compute_distance_matrix(
            sequences, model=distance_model
        )
        t_dm1 = time.perf_counter()

        # 3. Partition sequences & slice global_dm into k sub-matrices
        t_part0 = time.perf_counter()
        (
            partition_seq_dicts,
            partition_taxa_lists,
            partition_sub_dms,
            anchors,
            outgroups,
        ) = partition_and_slice(
            sequences=sequences,
            global_taxa=global_taxa,
            global_dm=global_dm,
            k_partitions=k_partitions,
            strategy=strategy,
            seed=seed,
        )
        t_part1 = time.perf_counter()

        # 4. Dispatch TASK payloads (sequence chunks + sliced sub-matrices) via MsgPack
        for task_id, (worker_identity, part_seqs, part_taxa, sub_dm) in enumerate(
            zip(
                ready_workers,
                partition_seq_dicts,
                partition_taxa_lists,
                partition_sub_dms,
            )
        ):
            task_payload = {
                "type": "TASK",
                "task_id": task_id,
                "sequences": part_seqs,
                "taxa": part_taxa,
                "distance_matrix_bytes": sub_dm.tobytes(),
                "distance_matrix_shape": list(sub_dm.shape),
                "algorithm": algorithm,
                "distance_model": distance_model,
            }
            router.send_multipart(
                [worker_identity, msgpack.packb(task_payload, use_bin_type=True)]
            )

        # 5. Collect RESULT payloads from all k workers
        worker_newicks: Dict[int, str] = {}
        worker_timings: List[Dict[str, float]] = []

        while len(worker_newicks) < k_partitions:
            identity, packed_msg = router.recv_multipart()
            msg = msgpack.unpackb(packed_msg, raw=False)
            if msg.get("type") == "RESULT":
                if msg.get("status") != "SUCCESS":
                    raise RuntimeError(
                        f"Worker {msg.get('worker_id')} failed on task {msg.get('task_id')}: "
                        f"{msg.get('error')}"
                    )
                t_id = int(msg["task_id"])
                worker_newicks[t_id] = msg["newick"]
                worker_timings.append(msg["timings"])

        t_workers_done = time.perf_counter()

        # 6. Merge subtrees into global tree
        merged_newick = merge_subtrees(
            worker_newicks=worker_newicks,
            anchors=anchors,
            outgroups=outgroups,
            global_taxa=global_taxa,
            global_dm=global_dm,
            algorithm=algorithm,
        )
        t_end = time.perf_counter()

        # 7. Send STOP to all workers
        stop_msg = msgpack.packb({"type": "STOP"}, use_bin_type=True)
        for worker_identity in ready_workers:
            router.send_multipart([worker_identity, stop_msg])

    finally:
        for proc in workers:
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
        router.close()
        context.term()

    max_worker_sec = max(t["total_worker_sec"] for t in worker_timings)
    metrics = {
        "global_dm_sec": t_dm1 - t_dm0,
        "partition_sec": t_part1 - t_part0,
        "parallel_dispatch_sec": t_workers_done - t_part1,
        "max_worker_sec": max_worker_sec,
        "merge_sec": t_end - t_workers_done,
        "total_distributed_sec": t_end - t_start,
    }
    return merged_newick, metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Distributed ZeroMQ Phylogenetic Tree Coordinator"
    )
    parser.add_argument(
        "--k", type=int, default=4, help="Number of worker partitions (default: 4)"
    )
    parser.add_argument(
        "--port", type=int, default=5555, help="ZeroMQ ROUTER port (default: 5555)"
    )
    args = parser.parse_args()

    fasta_files = [
        ("h3n2_raw.fasta", "h3n2_raw"),
        ("h3n2_qc.fasta", "h3n2_qc"),
    ]

    for fasta_file, prefix in fasta_files:
        if not os.path.exists(fasta_file):
            continue

        for algo in ["NJ", "FastME"]:
            print(
                f"\n[COORDINATOR] Running Distributed {algo} (k={args.k} workers) "
                f"on '{fasta_file}'..."
            )
            dist_newick, metrics = run_distributed_pipeline(
                fasta_path=fasta_file,
                output_prefix=prefix,
                k_partitions=args.k,
                algorithm=algo,
                distance_model="jc69",
                port=args.port,
            )

            out_file = f"{prefix}_distributed_{algo.lower()}_k{args.k}.nwk"
            with open(out_file, "w") as f:
                f.write(dist_newick + "\n")

            # Verify taxon count & compare with baseline tree if available
            dist_tree = TreeNode.read([dist_newick])
            n_tips = dist_tree.count(tips=True)
            rf_str = ""
            baseline_file = f"{prefix}_{algo.lower()}.nwk"
            if os.path.exists(baseline_file):
                base_tree = TreeNode.read(baseline_file)
                rf_val = float(rf_dists([base_tree, dist_tree], proportion=True)[0, 1])
                rf_str = f" | Norm RF vs baseline: {rf_val:.4f}"

            print(
                f"  -> Saved {out_file} ({n_tips} tips) | "
                f"Global DM: {metrics['global_dm_sec']:.4f}s | "
                f"Partition+Slice: {metrics['partition_sec']:.4f}s | "
                f"Workers (wall): {metrics['parallel_dispatch_sec']:.4f}s "
                f"(max worker: {metrics['max_worker_sec']:.4f}s) | "
                f"Merge: {metrics['merge_sec']:.4f}s | "
                f"Total: {metrics['total_distributed_sec']:.4f}s"
                f"{rf_str}"
            )
