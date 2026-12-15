#!/usr/bin/env python3
"""
Phase 5 synthetic dataset generator (ladder-like tree model + exact JC69 in NumPy).

Design contract:
  - Reads `target_L` (`seq_length`) and `target_mean_jc69` (`mean_jc69`) from the
    primary real dataset entry in `data/manifest.json` at generation time.
    No hardcoded target length or divergence values.
  - Tree model: single influenza-like ladder model (`ladder`: biased trunk-extension
    + side-clade speciation, producing elevated Colless imbalance).
  - Exact JC69 continuous-time Markov substitution simulation in pure NumPy.
  - Logs per replicate:
      * fraction of unrooted internal edges with zero simulated substitutions
      * Colless index (raw and normalized)
      * mean pairwise JC69 achieved (and target)
  - Deterministic seeding: `seed = base_seed + 1000 * size_index + replicate`.
  - Saves per replicate: `aligned.fasta`, `true_tree.nwk`, `provenance.json`,
    and updates `data/manifest.json` (`collapse_zero_length: false` for all
    synthetic truth trees).
"""

from core import thread_env  # noqa: F401

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from benchmark.preflight import check_real_alignment_sanity
from benchmark.timing import compute_dm_from_codes, prepare_alignment
from evaluation.trees import colless_index_from_newick

REPO_ROOT = Path(__file__).resolve().parent
DEFAULT_MANIFEST_PATH = REPO_ROOT / "data" / "manifest.json"
DEFAULT_SYNTH_DIR = REPO_ROOT / "data" / "synthetic"

BASES = np.array(["A", "C", "G", "T"])

# Size index map for deterministic seed = base_seed + 1000 * size_index + replicate.
# With base_seed=42:
#   - n=40   (size_index=0): seeds 42, 43, ... (smoke)
#   - n=431  (size_index=1): seeds 1042, 1043, ... (pilot used seed 1042)
#   - n=1000 (size_index=2): seeds 2042, 2043, ... (historical)
#   - n=1645 (size_index=3): seeds 3042, 3043, ... (matches primary real dataset h3n2_union_unique)
SIZE_INDEX_MAP = {
    40: 0,
    431: 1,
    1000: 2,
    1645: 3,
}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def init_manifest_from_real_data(
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    primary_fasta: Path = REPO_ROOT / "data" / "real" / "h3n2_union_unique.fasta",
    qc_secondary_fasta: Path = REPO_ROOT / "data" / "real" / "h3n2_qc_aligned.fasta",
    raw_secondary_fasta: Path = REPO_ROOT / "data" / "real" / "h3n2_raw_aligned.fasta",
) -> Dict[str, Any]:
    """
    Creates or refreshes the real-dataset section of `data/manifest.json` by
    measuring alignment statistics directly from the real FASTA files via the
    preflight sanity guard. No hardcoded lengths or JC69 targets.
    """
    primary_rep = check_real_alignment_sanity(str(primary_fasta), raise_on_failure=True)
    qc_rep = check_real_alignment_sanity(str(qc_secondary_fasta), raise_on_failure=True)
    raw_rep = check_real_alignment_sanity(str(raw_secondary_fasta), raise_on_failure=True)

    existing_synth: List[Dict[str, Any]] = []
    if manifest_path.exists():
        try:
            old = json.loads(manifest_path.read_text(encoding="utf-8"))
            existing_synth = old.get("synthetic_datasets", [])
        except Exception:
            existing_synth = []

    manifest: Dict[str, Any] = {
        "schema_version": 1,
        "real_datasets": [
            {
                "id": "h3n2_union_unique",
                "role": "primary",
                "provisional": False,
                "fasta_path": str(primary_fasta.relative_to(REPO_ROOT)),
                "sha256": _sha256_file(primary_fasta),
                "n_taxa": primary_rep.n_taxa,
                "seq_length": primary_rep.seq_length,
                "mean_pdist": round(primary_rep.mean_pdist, 8),
                "median_pdist": round(primary_rep.median_pdist, 8),
                "max_pdist": round(primary_rep.max_pdist, 8),
                "frac_pdist_gt_03": round(primary_rep.frac_pdist_gt_03, 8),
                "mean_jc69": round(primary_rep.mean_jc69, 8),
                "median_jc69": round(primary_rep.median_jc69, 8),
                "max_jc69": round(primary_rep.max_jc69, 8),
                "reference_trees": [
                    {
                        "id": "nextclade_flu_h3n2_ha_CY163680",
                        "kind": "nextstrain",
                        "path": "data/real/nextstrain_nextclade_nextstrain_flu_h3n2_ha_CY163680_tree.nwk",
                        "collapse_zero_length": True,
                    }
                ],
            },
            {
                "id": "h3n2_qc_aligned",
                "role": "secondary",
                "provisional": False,
                "fasta_path": str(qc_secondary_fasta.relative_to(REPO_ROOT)),
                "unaligned_fasta_path": "data/real/h3n2_qc.fasta",
                "sha256": _sha256_file(qc_secondary_fasta),
                "n_taxa": qc_rep.n_taxa,
                "seq_length": qc_rep.seq_length,
                "mean_pdist": round(qc_rep.mean_pdist, 8),
                "median_pdist": round(qc_rep.median_pdist, 8),
                "max_pdist": round(qc_rep.max_pdist, 8),
                "frac_pdist_gt_03": round(qc_rep.frac_pdist_gt_03, 8),
                "mean_jc69": round(qc_rep.mean_jc69, 8),
                "median_jc69": round(qc_rep.median_jc69, 8),
                "max_jc69": round(qc_rep.max_jc69, 8),
                "reference_trees": [
                    {
                        "id": "nextstrain_h3n2_ha_12y",
                        "kind": "nextstrain",
                        "path": "data/real/nextstrain_h3n2_ha_12y.nwk",
                        "alt_json_path": "data/real/nextstrain_h3n2_ha_12y.json",
                        "tip_map_path": "data/real/accession_to_strain.tsv",
                        "collapse_zero_length": True,
                        "status": "BLOCKED_MISSING_REFERENCE",
                    }
                ],
            },
            {
                "id": "h3n2_raw_aligned",
                "role": "secondary",
                "provisional": False,
                "fasta_path": str(raw_secondary_fasta.relative_to(REPO_ROOT)),
                "unaligned_fasta_path": "data/real/h3n2_raw.fasta",
                "sha256": _sha256_file(raw_secondary_fasta),
                "n_taxa": raw_rep.n_taxa,
                "seq_length": raw_rep.seq_length,
                "mean_pdist": round(raw_rep.mean_pdist, 8),
                "median_pdist": round(raw_rep.median_pdist, 8),
                "max_pdist": round(raw_rep.max_pdist, 8),
                "frac_pdist_gt_03": round(raw_rep.frac_pdist_gt_03, 8),
                "mean_jc69": round(raw_rep.mean_jc69, 8),
                "median_jc69": round(raw_rep.median_jc69, 8),
                "max_jc69": round(raw_rep.max_jc69, 8),
                "reference_trees": [],
            },
        ],
        "synthetic_datasets": existing_synth,
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def load_primary_calibration_from_manifest(
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
) -> Dict[str, Any]:
    """
    Reads `target_L` (`seq_length`) and `target_mean_jc69` (`mean_jc69`) from
    the manifest's primary real dataset entry. Fails loudly if missing.
    """
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Manifest not found at {manifest_path}. Run with --init-manifest first."
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    primaries = [d for d in manifest.get("real_datasets", []) if d.get("role") == "primary"]
    if len(primaries) != 1:
        raise ValueError(
            f"Expected exactly 1 primary real dataset in {manifest_path}, found {len(primaries)}."
        )
    primary = primaries[0]
    if "seq_length" not in primary or "mean_jc69" not in primary:
        raise ValueError(
            f"Primary real dataset '{primary.get('id')}' in {manifest_path} "
            f"must define 'seq_length' and 'mean_jc69'."
        )
    return {
        "primary_id": str(primary["id"]),
        "primary_fasta_path": str(primary["fasta_path"]),
        "primary_sha256": str(primary.get("sha256", "")),
        "target_L": int(primary["seq_length"]),
        "target_mean_jc69": float(primary["mean_jc69"]),
    }


def generate_ladder_tree(
    n_taxa: int,
    rng: np.random.Generator,
    ladder_prob: float = 0.65,
    branch_gamma_shape: float = 2.0,
) -> Tuple[int, List[List[int]], List[int], np.ndarray, List[str]]:
    """
    Generates a rooted strictly binary influenza-like ladder tree with `n_taxa`
    leaves.

    Growth process:
      - Start with root 0 having 2 leaf children: 1 (active trunk) and 2 (side).
      - Repeatedly until `n_taxa` leaves exist:
          * With probability `ladder_prob`, bifurcate the active trunk leaf
            (one child continues the trunk, the other buds off as a side lineage).
          * Otherwise, bifurcate a uniformly chosen existing leaf (local clade).
      - Raw branch lengths are drawn i.i.d. from Gamma(shape=branch_gamma_shape, scale=1/shape)
        so mean raw branch length = 1.0 with reduced near-zero mass vs Exp(1).

    Returns (root, children, parent, branch_lengths, tip_names_by_node_id) where
    leaves are remapped to indices 0..n_taxa-1 and internals to n_taxa..2*n_taxa-2.
    """
    if n_taxa < 4:
        raise ValueError(f"n_taxa must be >= 4, got {n_taxa}.")
    if not (0.0 <= ladder_prob <= 1.0):
        raise ValueError(f"ladder_prob must be in [0, 1], got {ladder_prob}.")

    # Build raw tree dynamically
    raw_children: Dict[int, List[int]] = {0: [1, 2], 1: [], 2: []}
    raw_parent: Dict[int, int] = {0: -1, 1: 0, 2: 0}
    active_leaves: List[int] = [1, 2]
    trunk_leaf = 1
    next_id = 3

    while len(active_leaves) < n_taxa:
        if rng.random() < ladder_prob:
            target = trunk_leaf
            is_trunk_split = True
        else:
            pick_idx = int(rng.integers(0, len(active_leaves)))
            target = active_leaves[pick_idx]
            is_trunk_split = (target == trunk_leaf)

        c1 = next_id
        c2 = next_id + 1
        next_id += 2
        raw_children[target] = [c1, c2]
        raw_children[c1] = []
        raw_children[c2] = []
        raw_parent[c1] = target
        raw_parent[c2] = target

        active_leaves.remove(target)
        active_leaves.append(c1)
        active_leaves.append(c2)
        if is_trunk_split:
            trunk_leaf = c1

    # Remap so leaves are 0..n_taxa-1 and internals are n_taxa..2*n_taxa-2
    leaf_set = set(active_leaves)
    ordered_leaves = sorted(active_leaves)
    ordered_internals = [u for u in range(next_id) if u not in leaf_set]
    assert len(ordered_leaves) == n_taxa
    assert len(ordered_internals) == n_taxa - 1

    old_to_new: Dict[int, int] = {}
    for idx, old_u in enumerate(ordered_leaves):
        old_to_new[old_u] = idx
    for offset, old_u in enumerate(ordered_internals):
        old_to_new[old_u] = n_taxa + offset

    n_total = 2 * n_taxa - 1
    root = old_to_new[0]
    children: List[List[int]] = [[] for _ in range(n_total)]
    parent: List[int] = [-1] * n_total
    for old_u in range(next_id):
        nu = old_to_new[old_u]
        old_p = raw_parent[old_u]
        parent[nu] = -1 if old_p == -1 else old_to_new[old_p]
        children[nu] = [old_to_new[c] for c in raw_children[old_u]]

    # Draw positive branch lengths for all non-root nodes
    bl = np.zeros(n_total, dtype=np.float64)
    scale_gamma = 1.0 / float(branch_gamma_shape)
    for u in range(n_total):
        if u != root:
            bl[u] = float(rng.gamma(shape=branch_gamma_shape, scale=scale_gamma))

    tip_names = [f"T{i:04d}" for i in range(n_taxa)]
    return root, children, parent, bl, tip_names


def _mean_pairwise_patristic_distance(
    root: int,
    children: List[List[int]],
    bl: np.ndarray,
    n_taxa: int,
) -> float:
    """
    Computes exact mean pairwise patristic distance across all C(n_taxa, 2)
    leaf pairs in O(n) time:
        sum_{i<j} d(i, j) = sum_{u != root} bl[u] * L_u * (n_taxa - L_u)
    where L_u is the number of leaves in the subtree rooted at u.
    """
    order: List[int] = []
    stack = [root]
    while stack:
        u = stack.pop()
        order.append(u)
        for c in children[u]:
            stack.append(c)

    leaf_count = np.zeros(len(children), dtype=np.int64)
    for u in reversed(order):
        if not children[u]:
            leaf_count[u] = 1
        else:
            leaf_count[u] = sum(leaf_count[c] for c in children[u])

    total_pair_dist = 0.0
    for u in range(len(children)):
        if u == root:
            continue
        lu = int(leaf_count[u])
        total_pair_dist += float(bl[u]) * lu * (n_taxa - lu)

    n_pairs = n_taxa * (n_taxa - 1) // 2
    return total_pair_dist / float(n_pairs)


def _rooted_tree_to_newick(
    root: int,
    children: List[List[int]],
    bl: np.ndarray,
    tip_names: List[str],
) -> str:
    """Iterative serializer for a rooted binary tree with branch lengths."""
    n_taxa = len(tip_names)
    # Post-order build
    order: List[int] = []
    stack = [root]
    while stack:
        u = stack.pop()
        order.append(u)
        for c in children[u]:
            stack.append(c)

    sub_str: Dict[int, str] = {}
    for u in reversed(order):
        if not children[u]:
            name = tip_names[u]
            sub_str[u] = f"{name}:{bl[u]:.10f}"
        else:
            inner = ",".join(sub_str[c] for c in children[u])
            if u == root:
                sub_str[u] = f"({inner});"
            else:
                sub_str[u] = f"({inner}):{bl[u]:.10f}"
    return sub_str[root]


def _unrooted_adj_to_newick(
    adj: Dict[int, Dict[int, float]],
    leaf_labels: Dict[int, str],
) -> str:
    """Iterative Newick serializer for an unrooted tree (binary or polytomous)."""
    # Pick smallest internal node as traversal root (deterministic)
    internal_nodes = sorted(u for u in adj if u not in leaf_labels)
    if not internal_nodes:
        leaves = sorted(leaf_labels.keys())
        if len(leaves) == 2:
            a, b = leaves
            w = adj[a][b]
            return f"({leaf_labels[a]}:{w:.10f},{leaf_labels[b]}:0.0000000000);"
        raise ValueError("Cannot serialize empty tree.")
    root = internal_nodes[0]

    parent: Dict[int, int] = {root: -1}
    children: Dict[int, List[int]] = {u: [] for u in adj}
    order: List[int] = []
    stack = [root]
    while stack:
        u = stack.pop()
        order.append(u)
        for nb in sorted(adj[u].keys()):
            if nb != parent[u]:
                parent[nb] = u
                children[u].append(nb)
                stack.append(nb)

    sub_str: Dict[int, str] = {}
    for u in reversed(order):
        if u in leaf_labels:
            w = adj[u][parent[u]]
            sub_str[u] = f"{leaf_labels[u]}:{w:.10f}"
        else:
            inner = ",".join(sub_str[c] for c in children[u])
            if u == root:
                sub_str[u] = f"({inner});"
            else:
                w = adj[u][parent[u]]
                sub_str[u] = f"({inner}):{w:.10f}"
    return sub_str[root]


def _build_resolvable_truth_newick(
    root: int,
    children: List[List[int]],
    bl: np.ndarray,
    tip_names: List[str],
    edge_subs: Dict[int, int],
    root_edge_subs: int,
) -> str:
    """
    Contracts all unrooted internal edges with zero simulated substitutions
    into polytomies and serializes the resulting resolvable truth tree to Newick.
    """
    n_taxa = len(tip_names)
    n_total = len(children)
    leaf_labels = {i: tip_names[i] for i in range(n_taxa)}

    # Build unrooted adjacency + substitution counts per edge, suppressing degree-2 root
    adj: Dict[int, Dict[int, float]] = {u: {} for u in range(n_total) if u != root}
    subs_adj: Dict[int, Dict[int, int]] = {u: {} for u in range(n_total) if u != root}

    root_kids = children[root]
    assert len(root_kids) == 2
    c1, c2 = root_kids[0], root_kids[1]
    w_root = float(bl[c1]) + float(bl[c2])
    adj[c1][c2] = w_root
    adj[c2][c1] = w_root
    subs_adj[c1][c2] = int(root_edge_subs)
    subs_adj[c2][c1] = int(root_edge_subs)

    for u in range(n_total):
        if u == root:
            continue
        for v in children[u]:
            w = float(bl[v])
            s = int(edge_subs[v])
            adj[u][v] = w
            adj[v][u] = w
            subs_adj[u][v] = s
            subs_adj[v][u] = s

    # Contract all internal edges (both endpoints non-leaf) with 0 simulated substitutions
    changed = True
    while changed:
        changed = False
        for u in sorted(adj.keys()):
            if u not in adj or u in leaf_labels:
                continue
            for v in sorted(adj[u].keys()):
                if v in leaf_labels or v <= u:
                    continue
                if subs_adj[u][v] == 0:
                    del adj[u][v]
                    del adj[v][u]
                    del subs_adj[u][v]
                    del subs_adj[v][u]
                    for w_node, w_len in list(adj[v].items()):
                        w_sub = subs_adj[v][w_node]
                        del adj[w_node][v]
                        del subs_adj[w_node][v]
                        adj[u][w_node] = w_len
                        adj[w_node][u] = w_len
                        subs_adj[u][w_node] = w_sub
                        subs_adj[w_node][u] = w_sub
                    del adj[v]
                    del subs_adj[v]
                    changed = True
                    break
            if changed:
                break

    return _unrooted_adj_to_newick(adj, leaf_labels)


def simulate_jc69_alignment(
    root: int,
    children: List[List[int]],
    bl: np.ndarray,
    n_taxa: int,
    seq_length: int,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Simulates DNA sequences of length `seq_length` under the exact continuous-time
    JC69 substitution model along the rooted binary tree.

    Returns:
      - leaf_codes: (n_taxa, seq_length) uint8 array in {0,1,2,3}
      - sub_stats: dict with exact unrooted internal-edge zero-substitution stats
        and edge substitution counts needed to construct `true_resolvable.nwk`.
    """
    n_total = len(children)
    node_seqs = np.empty((n_total, seq_length), dtype=np.uint8)
    node_seqs[root] = rng.integers(0, 4, size=seq_length, dtype=np.uint8)

    # Pre-order traversal from root
    edge_subs: Dict[int, int] = {}
    stack = [root]
    while stack:
        u = stack.pop()
        parent_seq = node_seqs[u]
        for v in children[u]:
            b = float(bl[v])
            p_change = 0.75 * (1.0 - math.exp(-4.0 * b / 3.0))
            mut_mask = rng.random(seq_length) < p_change
            child_seq = parent_seq.copy()
            n_mut = int(np.sum(mut_mask))
            if n_mut > 0:
                shifts = rng.integers(1, 4, size=n_mut, dtype=np.uint8)
                child_seq[mut_mask] = (child_seq[mut_mask] + shifts) % 4
            node_seqs[v] = child_seq
            edge_subs[v] = n_mut
            stack.append(v)

    root_kids = children[root]
    assert len(root_kids) == 2
    c1, c2 = root_kids[0], root_kids[1]
    n_diff_root_edge = int(np.sum(node_seqs[c1] != node_seqs[c2]))

    internal_edge_subs: List[int] = []
    if children[c1] and children[c2]:
        internal_edge_subs.append(n_diff_root_edge)

    for u in range(n_total):
        if u == root or u == c1 or u == c2:
            continue
        if children[u]:
            internal_edge_subs.append(edge_subs[u])

    expected_n_internal = n_taxa - 3
    assert len(internal_edge_subs) == expected_n_internal, (
        f"Expected {expected_n_internal} unrooted internal edges, got {len(internal_edge_subs)}"
    )

    arr_subs = np.array(internal_edge_subs, dtype=np.int64)
    n_zero = int(np.sum(arr_subs == 0))
    frac_zero = float(n_zero / expected_n_internal)

    sub_stats = {
        "n_internal_edges": expected_n_internal,
        "n_zero_sub_internal_edges": n_zero,
        "frac_zero_sub_internal_edges": frac_zero,
        "mean_subs_per_internal_edge": float(np.mean(arr_subs)),
        "median_subs_per_internal_edge": float(np.median(arr_subs)),
        "max_subs_per_internal_edge": int(np.max(arr_subs)),
        "_edge_subs": edge_subs,
        "_root_edge_subs": n_diff_root_edge,
    }
    return node_seqs[:n_taxa].copy(), sub_stats


def _write_fasta(path: Path, tip_names: List[str], leaf_codes: np.ndarray) -> None:
    lines: List[str] = []
    for name, row in zip(tip_names, leaf_codes):
        seq_str = "".join(BASES[row].tolist())
        lines.append(f">{name}\n{seq_str}\n")
    path.write_text("".join(lines), encoding="utf-8")


def _rel_or_abs(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(REPO_ROOT.resolve()))
    except ValueError:
        return str(path)


def generate_one_replicate(
    n_taxa: int,
    replicate: int,
    base_seed: int,
    calibration: Dict[str, Any],
    output_root: Path = DEFAULT_SYNTH_DIR,
    ladder_prob: float = 0.20,
    branch_gamma_shape: float = 2.0,
) -> Dict[str, Any]:
    """
    Generates one synthetic replicate (`aligned.fasta`, `true.nwk`,
    `true_resolvable.nwk`, `provenance.json`) calibrated strictly from
    `calibration` (loaded from `data/manifest.json`).
    """
    if n_taxa not in SIZE_INDEX_MAP:
        raise ValueError(f"Unsupported n_taxa={n_taxa}. Supported: {sorted(SIZE_INDEX_MAP)}")
    size_index = SIZE_INDEX_MAP[n_taxa]
    seed = int(base_seed + 1000 * size_index + replicate)
    rng = np.random.default_rng(seed)

    target_L = int(calibration["target_L"])
    target_mean_jc69 = float(calibration["target_mean_jc69"])

    root, children, parent, raw_bl, tip_names = generate_ladder_tree(
        n_taxa=n_taxa,
        rng=rng,
        ladder_prob=ladder_prob,
        branch_gamma_shape=branch_gamma_shape,
    )

    raw_mean_patristic = _mean_pairwise_patristic_distance(root, children, raw_bl, n_taxa)
    scale_factor = target_mean_jc69 / raw_mean_patristic
    bl = raw_bl * scale_factor

    scaled_mean_patristic = _mean_pairwise_patristic_distance(root, children, bl, n_taxa)
    true_newick = _rooted_tree_to_newick(root, children, bl, tip_names)
    colless_raw, colless_norm = colless_index_from_newick(true_newick)

    leaf_codes, sub_stats = simulate_jc69_alignment(
        root=root,
        children=children,
        bl=bl,
        n_taxa=n_taxa,
        seq_length=target_L,
        rng=rng,
    )
    resolvable_newick = _build_resolvable_truth_newick(
        root=root,
        children=children,
        bl=bl,
        tip_names=tip_names,
        edge_subs=sub_stats["_edge_subs"],
        root_edge_subs=sub_stats["_root_edge_subs"],
    )

    rep_id = f"synth_ladder_n{n_taxa}_r{replicate:02d}"
    rep_dir = output_root / rep_id
    rep_dir.mkdir(parents=True, exist_ok=True)
    fasta_path = rep_dir / "aligned.fasta"
    tree_path = rep_dir / "true.nwk"
    resolvable_path = rep_dir / "true_resolvable.nwk"
    prov_path = rep_dir / "provenance.json"

    _write_fasta(fasta_path, tip_names, leaf_codes)
    tree_path.write_text(true_newick + "\n", encoding="utf-8")
    resolvable_path.write_text(resolvable_newick + "\n", encoding="utf-8")

    # Measure achieved JC69 and p-distance directly via the production kernel
    prep = prepare_alignment(str(fasta_path))
    dm_jc = compute_dm_from_codes(prep.codes, model="jc69", kernel="matmul")
    dm_p = compute_dm_from_codes(prep.codes, model="p-distance", kernel="matmul")
    iu = np.triu_indices(n_taxa, k=1)
    jc_vals = dm_jc[iu]
    p_vals = dm_p[iu]

    achieved_mean_jc69 = float(np.mean(jc_vals))
    achieved_to_target_ratio = achieved_mean_jc69 / target_mean_jc69

    provenance: Dict[str, Any] = {
        "id": rep_id,
        "tree_model": "ladder",
        "n": n_taxa,
        "n_taxa": n_taxa,
        "L": target_L,
        "seq_length": target_L,
        "replicate": replicate,
        "base_seed": base_seed,
        "size_index": size_index,
        "seed": seed,
        "ladder_prob": ladder_prob,
        "gamma_shape": branch_gamma_shape,
        "branch_gamma_shape": branch_gamma_shape,
        "numpy_version": np.__version__,
        "calibration_source": {
            "manifest_primary_id": calibration["primary_id"],
            "manifest_primary_fasta": calibration["primary_fasta_path"],
            "manifest_primary_sha256": calibration["primary_sha256"],
            "target_L": target_L,
            "target_mean_jc69": target_mean_jc69,
        },
        "expected_mean_jc69": round(scaled_mean_patristic, 8),
        "expected_mean_patristic": round(scaled_mean_patristic, 8),
        "achieved_mean_jc69": round(achieved_mean_jc69, 8),
        "achieved_to_target_jc69_ratio": round(achieved_to_target_ratio, 6),
        "achieved_median_jc69": round(float(np.median(jc_vals)), 8),
        "achieved_max_jc69": round(float(np.max(jc_vals)), 8),
        "achieved_mean_pdist": round(float(np.mean(p_vals)), 8),
        "achieved_max_pdist": round(float(np.max(p_vals)), 8),
        "colless_raw": float(colless_raw),
        "colless_normalized": round(float(colless_norm), 6),
        "n_internal_edges": sub_stats["n_internal_edges"],
        "n_zero_sub_internal_edges": sub_stats["n_zero_sub_internal_edges"],
        "frac_zero_sub_internal_edges": round(sub_stats["frac_zero_sub_internal_edges"], 6),
        "n_resolved_internal_edges": sub_stats["n_internal_edges"] - sub_stats["n_zero_sub_internal_edges"],
        "frac_resolved_internal_edges": round(1.0 - sub_stats["frac_zero_sub_internal_edges"], 6),
        "mean_subs_per_internal_edge": round(sub_stats["mean_subs_per_internal_edge"], 4),
        "median_subs_per_internal_edge": round(sub_stats["median_subs_per_internal_edge"], 4),
        "max_subs_per_internal_edge": sub_stats["max_subs_per_internal_edge"],
        "fasta_path": _rel_or_abs(fasta_path),
        "true_tree_path": _rel_or_abs(tree_path),
        "true_resolvable_tree_path": _rel_or_abs(resolvable_path),
        "collapse_zero_length": False,
        "fasta_sha256": _sha256_file(fasta_path),
        "true_tree_sha256": _sha256_file(tree_path),
        "true_resolvable_tree_sha256": _sha256_file(resolvable_path),
    }
    prov_path.write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")

    print(
        f"[synth] {rep_id} seed={seed} n={n_taxa} L={target_L} lp={ladder_prob:.2f} "
        f"target_jc69={target_mean_jc69:.6f} achieved_jc69={provenance['achieved_mean_jc69']:.6f} "
        f"(ratio={achieved_to_target_ratio:.4f}) "
        f"colless_raw={colless_raw:.0f} colless_norm={colless_norm:.4f} "
        f"zero_sub={sub_stats['n_zero_sub_internal_edges']}/{sub_stats['n_internal_edges']} "
        f"({100.0 * sub_stats['frac_zero_sub_internal_edges']:.2f}%) "
        f"resolved={100.0 * (1.0 - sub_stats['frac_zero_sub_internal_edges']):.2f}% "
        f"mean_subs/edge={sub_stats['mean_subs_per_internal_edge']:.2f}"
    )
    return provenance


def upsert_synthetic_into_manifest(
    manifest_path: Path,
    entries: List[Dict[str, Any]],
    replace_existing: bool = False,
) -> None:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    by_id = {} if replace_existing else {d["id"]: d for d in manifest.get("synthetic_datasets", [])}
    for e in entries:
        by_id[e["id"]] = {
            "id": e["id"],
            "role": "pilot" if e.get("is_pilot") else ("smoke" if e["n_taxa"] == 40 else "synthetic"),
            "kind": "true_tree",
            "tree_model": e["tree_model"],
            "n_taxa": e["n_taxa"],
            "replicate": e["replicate"],
            "seed": e["seed"],
            "ladder_prob": e["ladder_prob"],
            "gamma_shape": e["gamma_shape"],
            "seq_length": e["seq_length"],
            "target_mean_jc69": e["calibration_source"]["target_mean_jc69"],
            "achieved_mean_jc69": e["achieved_mean_jc69"],
            "achieved_to_target_jc69_ratio": e["achieved_to_target_jc69_ratio"],
            "colless_raw": e["colless_raw"],
            "colless_normalized": e["colless_normalized"],
            "frac_zero_sub_internal_edges": e["frac_zero_sub_internal_edges"],
            "fasta_path": e["fasta_path"],
            "sha256": e["fasta_sha256"],
            "true_tree_path": e["true_tree_path"],
            "true_tree_sha256": e["true_tree_sha256"],
            "true_resolvable_tree_path": e["true_resolvable_tree_path"],
            "true_resolvable_tree_sha256": e["true_resolvable_tree_sha256"],
            "provenance_path": str(Path(e["fasta_path"]).parent / "provenance.json"),
            "collapse_zero_length": False,
            "reference_trees": [
                {
                    "id": f"{e['id']}_true",
                    "kind": "true_tree",
                    "path": e["true_tree_path"],
                    "sha256": e["true_tree_sha256"],
                    "collapse_zero_length": False,
                },
                {
                    "id": f"{e['id']}_true_resolvable",
                    "kind": "true_tree",
                    "path": e["true_resolvable_tree_path"],
                    "sha256": e["true_resolvable_tree_sha256"],
                    "collapse_zero_length": False,
                },
            ],
        }
    manifest["synthetic_datasets"] = [by_id[k] for k in sorted(by_id.keys())]
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate ladder-like JC69 synthetic datasets calibrated from data/manifest.json."
    )
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_SYNTH_DIR)
    parser.add_argument("--base-seed", type=int, default=42)
    parser.add_argument(
        "--ladder-prob",
        type=float,
        required=True,
        help="Required ladder probability (no default; must be passed explicitly).",
    )
    parser.add_argument("--branch-gamma-shape", type=float, default=2.0)
    parser.add_argument(
        "--init-manifest",
        action="store_true",
        help="Initialize/refresh real dataset entries in data/manifest.json first.",
    )
    parser.add_argument(
        "--replace-synthetic",
        action="store_true",
        help="Replace existing synthetic_datasets entries in manifest instead of merging.",
    )
    parser.add_argument(
        "--pilot-only",
        action="store_true",
        help="Generate ONLY ONE pilot replicate at n=431 (replicate 0) and stop.",
    )
    parser.add_argument("--reps-40", type=int, default=0)
    parser.add_argument("--reps-431", type=int, default=10)
    parser.add_argument("--reps-1645", type=int, default=3)
    args = parser.parse_args()

    if args.init_manifest or not args.manifest.exists():
        init_manifest_from_real_data(manifest_path=args.manifest)

    calibration = load_primary_calibration_from_manifest(args.manifest)
    print(
        f"[synth] Loaded calibration from {args.manifest} primary='{calibration['primary_id']}': "
        f"target_L={calibration['target_L']}, target_mean_jc69={calibration['target_mean_jc69']:.8f}"
    )

    generated: List[Dict[str, Any]] = []
    if args.pilot_only:
        prov = generate_one_replicate(
            n_taxa=431,
            replicate=0,
            base_seed=args.base_seed,
            calibration=calibration,
            output_root=args.output_dir,
            ladder_prob=args.ladder_prob,
            branch_gamma_shape=args.branch_gamma_shape,
        )
        prov["is_pilot"] = True
        generated.append(prov)
    else:
        plan = [
            (40, args.reps_40),
            (431, args.reps_431),
            (1645, args.reps_1645),
        ]
        for n_taxa, n_reps in plan:
            for rep in range(n_reps):
                prov = generate_one_replicate(
                    n_taxa=n_taxa,
                    replicate=rep,
                    base_seed=args.base_seed,
                    calibration=calibration,
                    output_root=args.output_dir,
                    ladder_prob=args.ladder_prob,
                    branch_gamma_shape=args.branch_gamma_shape,
                )
                generated.append(prov)

    upsert_synthetic_into_manifest(
        args.manifest,
        generated,
        replace_existing=args.replace_synthetic,
    )
    print(f"[synth] Updated {args.manifest} with {len(generated)} synthetic replicate(s).")


if __name__ == "__main__":
    main()
