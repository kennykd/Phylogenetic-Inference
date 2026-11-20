import argparse
import os
import subprocess
import sys
import time
from typing import Dict, List, Tuple
import msgpack
import numpy as np
import zmq
from skbio import TreeNode
from skbio.tree import rf_dists

from reconstruction import (
    align_fasta_with_mafft,
    compute_distance_matrix,
    reconstruct_tree_from_sequences,
)


# =====================================================================
# 1. BALANCED EVOLUTIONARY PARTITIONING (O(k * N) PIVOT CLUSTERING)
# =====================================================================

def _pairwise_jc69_from_row(
    row_seq: np.ndarray,
    row_valid: np.ndarray,
    all_seqs: np.ndarray,
    all_valid: np.ndarray,
    model: str = "jc69",
) -> np.ndarray:
    """
    Computes pairwise distances from a single sequence to all N sequences.
    Runs in O(N * L) time without allocating the full N x N distance matrix.
    """
    valid_both = row_valid & all_valid
    comparable = np.sum(valid_both, axis=1)
    mismatches = (row_seq != all_seqs) & valid_both
    diffs = np.sum(mismatches, axis=1)

    with np.errstate(divide="ignore", invalid="ignore"):
        p_dist = np.where(comparable > 0, diffs / comparable, 0.0)

    if model == "jc69":
        p_clamped = np.clip(p_dist, 0.0, 0.7499)
        dist = np.abs(-0.75 * np.log(1.0 - (4.0 / 3.0) * p_clamped))
    else:
        dist = p_dist
    return dist


def partition_sequences(
    sequences: Dict[str, str],
    k_partitions: int,
    distance_model: str = "jc69",
) -> Tuple[List[Dict[str, str]], List[str], List[str]]:
    """
    Partitions N aligned sequences into k load-balanced evolutionary clusters
    using farthest-point pivot seeding in O(k * N * L) time.

    Each partition i contains:
      - Its disjoint cluster C_i (including primary anchor a_i in C_i)
      - One external outgroup anchor r_i (closest anchor from another cluster)
        so the worker's unrooted subtree can be rooted and grafted onto the
        backbone tree of anchors.

    Returns:
        partition_dicts: List of k sequence dicts (each of size |C_i| + 1)
        anchors: List of k primary anchor taxon IDs [a_0, ..., a_{k-1}]
        outgroups: List of k external outgroup taxon IDs [r_0, ..., r_{k-1}]
    """
    taxa = list(sequences.keys())
    n = len(taxa)
    if k_partitions <= 1:
        return [sequences], [taxa[0]], []

    seq_matrix = np.array([list(sequences[t]) for t in taxa], dtype="S1")
    valid_mask = np.isin(seq_matrix, [b"A", b"C", b"G", b"T"])

    # Step 1: Select k diverse pivot indices via Farthest-First Traversal
    # Start with the taxon having the most unambiguous bases
    first_pivot = int(np.argmax(np.sum(valid_mask, axis=1)))
    pivot_indices = [first_pivot]
    pivot_dist_rows = [
        _pairwise_jc69_from_row(
            seq_matrix[first_pivot],
            valid_mask[first_pivot],
            seq_matrix,
            valid_mask,
            model=distance_model,
        )
    ]
    min_dist_to_pivots = pivot_dist_rows[0].copy()

    for _ in range(1, k_partitions):
        # Mask already chosen pivots
        for idx in pivot_indices:
            min_dist_to_pivots[idx] = -1.0
        next_pivot = int(np.argmax(min_dist_to_pivots))
        pivot_indices.append(next_pivot)
        d_row = _pairwise_jc69_from_row(
            seq_matrix[next_pivot],
            valid_mask[next_pivot],
            seq_matrix,
            valid_mask,
            model=distance_model,
        )
        pivot_dist_rows.append(d_row)
        min_dist_to_pivots = np.minimum(min_dist_to_pivots, d_row)

    # Distance matrix of shape (k, N): dist_to_pivots[c, idx]
    dist_to_pivots = np.vstack(pivot_dist_rows)

    # Step 2: Assign each taxon to its nearest pivot with capacity bounds
    # so worker partitions stay load-balanced while preserving clade locality
    base_cap = n // k_partitions
    capacities = [
        base_cap + (1 if c < (n % k_partitions) else 0)
        for c in range(k_partitions)
    ]
    clusters: List[List[int]] = [[] for _ in range(k_partitions)]
    assigned = np.zeros(n, dtype=bool)

    # Always lock each pivot into its own cluster first
    for c, p_idx in enumerate(pivot_indices):
        clusters[c].append(p_idx)
        assigned[p_idx] = True

    # Sort remaining taxa by their preference margin (closest vs second-closest pivot)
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

    # Step 3: Pick external reference anchor r_c (nearest pivot p_j, j != c)
    anchors = [taxa[p_idx] for p_idx in pivot_indices]
    outgroups = []
    partition_dicts = []

    for c in range(k_partitions):
        p_idx = pivot_indices[c]
        best_other = None
        best_dist = float("inf")
        for other_c in range(k_partitions):
            if other_c == c:
                continue
            other_p_idx = pivot_indices[other_c]
            d = float(dist_to_pivots[c, other_p_idx])
            if d < best_dist:
                best_dist = d
                best_other = anchors[other_c]
        outgroups.append(best_other)

        part_seqs = {taxa[idx]: sequences[taxa[idx]] for idx in clusters[c]}
        # Add the external reference outgroup anchor for rooting/grafting
        part_seqs[best_other] = sequences[best_other]
        partition_dicts.append(part_seqs)

    return partition_dicts, anchors, outgroups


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
    all_sequences: Dict[str, str],
    algorithm: str = "NJ",
    distance_model: str = "jc69",
) -> str:
    """
    Merges k worker subtrees into a unified global phylogenetic tree:
      1. Builds the backbone tree on the k primary anchor sequences.
      2. Roots each worker's subtree at its external outgroup anchor r_i and prunes r_i.
      3. Grafts each rooted cluster clade into its corresponding anchor position
         on the backbone tree.
    """
    k = len(anchors)
    if k == 1:
        return worker_newicks[0]

    # Reconstruct backbone tree over the k anchor sequences
    anchor_seqs = {a: all_sequences[a] for a in anchors}
    backbone_nwk, _ = reconstruct_tree_from_sequences(
        anchor_seqs, algorithm=algorithm, distance_model=distance_model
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
    port: int = 5555,
) -> Tuple[str, Dict[str, float]]:
    """
    Spawns k ZeroMQ worker processes, partitions the aligned FASTA sequences,
    dispatches reconstruction tasks in parallel, merges the returned subtrees,
    and terminates the workers.
    """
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

        # 2. Partition sequences into k overlapping anchor-guided subsets
        t_part0 = time.perf_counter()
        partition_dicts, anchors, outgroups = partition_sequences(
            sequences, k_partitions=k_partitions, distance_model=distance_model
        )
        t_part1 = time.perf_counter()

        # 3. Dispatch TASK messages to all workers simultaneously
        for task_id, (worker_identity, part_seqs) in enumerate(
            zip(ready_workers, partition_dicts)
        ):
            task_payload = {
                "type": "TASK",
                "task_id": task_id,
                "sequences": part_seqs,
                "algorithm": algorithm,
                "distance_model": distance_model,
            }
            router.send_multipart(
                [worker_identity, msgpack.packb(task_payload, use_bin_type=True)]
            )

        # 4. Collect RESULT payloads from all k workers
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

        # 5. Merge subtrees into global tree
        merged_newick = merge_subtrees(
            worker_newicks=worker_newicks,
            anchors=anchors,
            outgroups=outgroups,
            all_sequences=sequences,
            algorithm=algorithm,
            distance_model=distance_model,
        )
        t_end = time.perf_counter()

        # 6. Send STOP to all workers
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
                f"Partition: {metrics['partition_sec']:.4f}s | "
                f"Workers (wall): {metrics['parallel_dispatch_sec']:.4f}s "
                f"(max worker: {metrics['max_worker_sec']:.4f}s) | "
                f"Merge: {metrics['merge_sec']:.4f}s | "
                f"Total: {metrics['total_distributed_sec']:.4f}s"
                f"{rf_str}"
            )
