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

import thread_env  # noqa: F401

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

# Size index map for deterministic seed = base_seed + 1000 * size_index + replicate
SIZE_INDEX_MAP = {
    40: 0,
    431: 1,
    1000: 2,
}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def init_manifest_from_real_data(
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    primary_fasta: Path = REPO_ROOT / "data" / "real" / "h3n2_qc_aligned.fasta",
    secondary_fasta: Path = REPO_ROOT / "data" / "real" / "h3n2_raw_aligned.fasta",
) -> Dict[str, Any]:
    """
    Creates or refreshes the real-dataset section of `data/manifest.json` by
    measuring alignment statistics directly from the real FASTA files via the
    preflight sanity guard. No hardcoded lengths or JC69 targets.
    """
    primary_rep = check_real_alignment_sanity(str(primary_fasta), raise_on_failure=True)
    secondary_rep = check_real_alignment_sanity(str(secondary_fasta), raise_on_failure=True)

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
                "id": "h3n2_qc_aligned",
                "role": "primary",
                "provisional": True,
                "fasta_path": str(primary_fasta.relative_to(REPO_ROOT)),
                "unaligned_fasta_path": "data/real/h3n2_qc.fasta",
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
                "fasta_path": str(secondary_fasta.relative_to(REPO_ROOT)),
                "unaligned_fasta_path": "data/real/h3n2_raw.fasta",
                "sha256": _sha256_file(secondary_fasta),
                "n_taxa": secondary_rep.n_taxa,
                "seq_length": secondary_rep.seq_length,
                "mean_pdist": round(secondary_rep.mean_pdist, 8),
                "median_pdist": round(secondary_rep.median_pdist, 8),
                "max_pdist": round(secondary_rep.max_pdist, 8),
                "frac_pdist_gt_03": round(secondary_rep.frac_pdist_gt_03, 8),
                "mean_jc69": round(secondary_rep.mean_jc69, 8),
                "median_jc69": round(secondary_rep.median_jc69, 8),
                "max_jc69": round(secondary_rep.max_jc69, 8),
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
      - sub_stats: dict with exact unrooted internal-edge zero-substitution stats.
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

    # Unrooted internal edges of a rooted binary tree:
    #   - Every non-root internal node v whose parent is NOT root contributes its
    #     directed edge (parent[v] -> v) as an unrooted internal edge.
    #   - The root's two children (c1, c2) merge into ONE unrooted edge (c1 -- c2);
    #     that edge is internal iff BOTH c1 and c2 are internal nodes (otherwise
    #     it is a pendant edge incident to a leaf).
    # Total unrooted internal edges is ALWAYS exactly n_taxa - 3.
    root_kids = children[root]
    assert len(root_kids) == 2
    c1, c2 = root_kids[0], root_kids[1]

    internal_edge_subs: List[int] = []
    # Root-bridging edge (c1 -- c2)
    if children[c1] and children[c2]:
        n_diff_root_edge = int(np.sum(node_seqs[c1] != node_seqs[c2]))
        internal_edge_subs.append(n_diff_root_edge)

    # All non-root internal edges not incident to root
    for u in range(n_total):
        if u == root or u == c1 or u == c2:
            continue
        if children[u]:  # u is internal, and its parent is not root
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
    }
    return node_seqs[:n_taxa].copy(), sub_stats


def _write_fasta(path: Path, tip_names: List[str], leaf_codes: np.ndarray) -> None:
    lines: List[str] = []
    for name, row in zip(tip_names, leaf_codes):
        seq_str = "".join(BASES[row].tolist())
        lines.append(f">{name}\n{seq_str}\n")
    path.write_text("".join(lines), encoding="utf-8")


def generate_one_replicate(
    n_taxa: int,
    replicate: int,
    base_seed: int,
    calibration: Dict[str, Any],
    output_root: Path = DEFAULT_SYNTH_DIR,
    ladder_prob: float = 0.65,
    branch_gamma_shape: float = 2.0,
) -> Dict[str, Any]:
    """
    Generates one synthetic replicate (`aligned.fasta`, `true_tree.nwk`, `provenance.json`)
    calibrated strictly from `calibration` (loaded from `data/manifest.json`).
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

    rep_id = f"synth_ladder_n{n_taxa}_r{replicate:02d}"
    rep_dir = output_root / rep_id
    rep_dir.mkdir(parents=True, exist_ok=True)
    fasta_path = rep_dir / "aligned.fasta"
    tree_path = rep_dir / "true_tree.nwk"
    prov_path = rep_dir / "provenance.json"

    _write_fasta(fasta_path, tip_names, leaf_codes)
    tree_path.write_text(true_newick + "\n", encoding="utf-8")

    # Measure achieved JC69 and p-distance directly via the production kernel
    prep = prepare_alignment(str(fasta_path))
    dm_jc = compute_dm_from_codes(prep.codes, model="jc69", kernel="matmul")
    dm_p = compute_dm_from_codes(prep.codes, model="p-distance", kernel="matmul")
    iu = np.triu_indices(n_taxa, k=1)
    jc_vals = dm_jc[iu]
    p_vals = dm_p[iu]

    provenance: Dict[str, Any] = {
        "id": rep_id,
        "tree_model": "ladder",
        "n_taxa": n_taxa,
        "replicate": replicate,
        "base_seed": base_seed,
        "size_index": size_index,
        "seed": seed,
        "ladder_prob": ladder_prob,
        "branch_gamma_shape": branch_gamma_shape,
        "calibration_source": {
            "manifest_primary_id": calibration["primary_id"],
            "manifest_primary_fasta": calibration["primary_fasta_path"],
            "manifest_primary_sha256": calibration["primary_sha256"],
            "target_L": target_L,
            "target_mean_jc69": target_mean_jc69,
        },
        "seq_length": target_L,
        "expected_mean_patristic": round(scaled_mean_patristic, 8),
        "achieved_mean_jc69": round(float(np.mean(jc_vals)), 8),
        "achieved_median_jc69": round(float(np.median(jc_vals)), 8),
        "achieved_max_jc69": round(float(np.max(jc_vals)), 8),
        "achieved_mean_pdist": round(float(np.mean(p_vals)), 8),
        "achieved_max_pdist": round(float(np.max(p_vals)), 8),
        "colless_raw": float(colless_raw),
        "colless_normalized": round(float(colless_norm), 6),
        "n_internal_edges": sub_stats["n_internal_edges"],
        "n_zero_sub_internal_edges": sub_stats["n_zero_sub_internal_edges"],
        "frac_zero_sub_internal_edges": round(sub_stats["frac_zero_sub_internal_edges"], 6),
        "mean_subs_per_internal_edge": round(sub_stats["mean_subs_per_internal_edge"], 4),
        "median_subs_per_internal_edge": round(sub_stats["median_subs_per_internal_edge"], 4),
        "max_subs_per_internal_edge": sub_stats["max_subs_per_internal_edge"],
        "fasta_path": str(fasta_path.relative_to(REPO_ROOT)),
        "true_tree_path": str(tree_path.relative_to(REPO_ROOT)),
        "collapse_zero_length": False,
        "fasta_sha256": _sha256_file(fasta_path),
        "true_tree_sha256": _sha256_file(tree_path),
    }
    prov_path.write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")

    print(
        f"[synth] {rep_id} seed={seed} n={n_taxa} L={target_L} "
        f"target_jc69={target_mean_jc69:.6f} achieved_jc69={provenance['achieved_mean_jc69']:.6f} "
        f"colless_raw={colless_raw:.0f} colless_norm={colless_norm:.4f} "
        f"zero_sub_internal_edges={sub_stats['n_zero_sub_internal_edges']}/{sub_stats['n_internal_edges']} "
        f"({100.0 * sub_stats['frac_zero_sub_internal_edges']:.2f}%) "
        f"mean_subs/internal_edge={sub_stats['mean_subs_per_internal_edge']:.2f}"
    )
    return provenance


def upsert_synthetic_into_manifest(
    manifest_path: Path,
    entries: List[Dict[str, Any]],
) -> None:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    by_id = {d["id"]: d for d in manifest.get("synthetic_datasets", [])}
    for e in entries:
        by_id[e["id"]] = {
            "id": e["id"],
            "role": "pilot" if e.get("is_pilot") else ("smoke" if e["n_taxa"] == 40 else "synthetic"),
            "tree_model": e["tree_model"],
            "n_taxa": e["n_taxa"],
            "replicate": e["replicate"],
            "seed": e["seed"],
            "seq_length": e["seq_length"],
            "target_mean_jc69": e["calibration_source"]["target_mean_jc69"],
            "achieved_mean_jc69": e["achieved_mean_jc69"],
            "colless_raw": e["colless_raw"],
            "colless_normalized": e["colless_normalized"],
            "frac_zero_sub_internal_edges": e["frac_zero_sub_internal_edges"],
            "fasta_path": e["fasta_path"],
            "true_tree_path": e["true_tree_path"],
            "provenance_path": str(Path(e["fasta_path"]).parent / "provenance.json"),
            "collapse_zero_length": False,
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
    parser.add_argument("--ladder-prob", type=float, default=0.65)
    parser.add_argument("--branch-gamma-shape", type=float, default=2.0)
    parser.add_argument(
        "--init-manifest",
        action="store_true",
        help="Initialize/refresh real dataset entries in data/manifest.json first.",
    )
    parser.add_argument(
        "--pilot-only",
        action="store_true",
        help="Generate ONLY ONE pilot replicate at n=431 (replicate 0) and stop.",
    )
    parser.add_argument("--reps-40", type=int, default=1)
    parser.add_argument("--reps-431", type=int, default=10)
    parser.add_argument("--reps-1000", type=int, default=3)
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
            (1000, args.reps_1000),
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

    upsert_synthetic_into_manifest(args.manifest, generated)
    print(f"[synth] Updated {args.manifest} with {len(generated)} synthetic replicate(s).")


if __name__ == "__main__":
    main()
