"""
Synthetic phylogenetic dataset generator with known ground-truth trees (ITEM 8 & B5).

Supports two tree topologies:
  - 'yule': pure-birth / birth-death tree generated via DendroPy.
  - 'ladder': trunk-like tree with short side branches mimicking seasonal
    influenza A H3N2 HA phylogenies.

Simulates JC69 nucleotide evolution down the true tree using pure NumPy
(no Seq-Gen dependency, iterative preorder traversal so n=4000 ladder trees
never hit Python recursion limits). Scales branch lengths so expected/observed
mean pairwise p-distance lands in ~0.02 to 0.05.

Size safety (Addendum B5): refuses n > --max-taxa (default 2000) unless
--allow-large is passed.
"""

import thread_env  # noqa: F401  # Must precede numpy import (Part 7.1)

import argparse
import json
import os
import random
from typing import Dict, List, Optional, Tuple

import numpy as np

from nj_core import TreeStruct, to_newick
from reconstruction import compute_distance_matrix


BASES = np.array(list("ACGT"))


def generate_yule_tree(n_taxa: int, seed: int) -> TreeStruct:
    """Generates a birth-death/Yule tree with `n_taxa` tips using DendroPy (lazy import)."""
    from dendropy.simulate import treesim

    py_rng = random.Random(seed)
    dp_tree = treesim.birth_death_tree(
        birth_rate=1.0,
        death_rate=0.0,
        num_extant_tips=n_taxa,
        rng=py_rng,
    )
    # Assign deterministic tip names T0000 .. T{n-1}
    leaf_nodes = list(dp_tree.leaf_node_iter())
    internal_nodes = [nd for nd in dp_tree.preorder_node_iter() if not nd.is_leaf()]

    node_to_id: Dict[int, int] = {}
    tip_names: List[str] = []
    for idx, nd in enumerate(leaf_nodes):
        node_to_id[id(nd)] = idx
        tip_names.append(f"T{idx:04d}")

    offset = len(leaf_nodes)
    for idx, nd in enumerate(internal_nodes):
        node_to_id[id(nd)] = offset + idx

    total = offset + len(internal_nodes)
    parent = np.full(total, -1, dtype=np.int32)
    branch_lengths = np.zeros(total, dtype=np.float64)
    children: List[List[int]] = [[] for _ in range(total)]

    for nd in dp_tree.preorder_node_iter():
        u = node_to_id[id(nd)]
        if nd.parent_node is not None:
            parent[u] = node_to_id[id(nd.parent_node)]
            branch_lengths[u] = float(nd.edge_length or 0.0)
        children[u] = [node_to_id[id(ch)] for ch in nd.child_node_iter()]

    root_id = node_to_id[id(dp_tree.seed_node)]
    # Suppress degree-2 root to canonical unrooted trifurcating binary tree if n >= 3
    return _unroot_binary(
        TreeStruct(
            tip_names=tip_names,
            parent=parent,
            children=children,
            branch_lengths=branch_lengths,
            root=root_id,
        )
    )


def generate_ladder_tree(n_taxa: int, seed: int) -> TreeStruct:
    """
    Generates a ladder-like (trunk with short side branches / small side clades)
    tree mimicking seasonal influenza H3N2 HA evolution.
    Iterative construction (no recursion).
    """
    rng = np.random.default_rng(seed)
    tip_names = [f"T{i:04d}" for i in range(n_taxa)]

    if n_taxa < 3:
        raise ValueError("n_taxa must be >= 3.")

    # Build a rooted caterpillar/trunk with occasional small 2-4 tip side clades
    # Total nodes in a rooted binary tree on n tips: 2n - 1 (before unrooting)
    max_nodes = 2 * n_taxa - 1
    parent = np.full(max_nodes, -1, dtype=np.int32)
    bl = np.zeros(max_nodes, dtype=np.float64)
    children: List[List[int]] = [[] for _ in range(max_nodes)]
    next_int = n_taxa

    # Partition tips into small side clades (size 1 to 4) along a trunk
    side_roots: List[int] = []
    idx = 0
    while idx < n_taxa:
        remaining = n_taxa - idx
        clade_sz = min(remaining, int(rng.choice([1, 1, 2, 2, 3, 4])))
        if clade_sz == 1:
            side_roots.append(idx)
        else:
            # Build small balanced-ish subtree on tips [idx .. idx + clade_sz - 1]
            pool = list(range(idx, idx + clade_sz))
            while len(pool) > 1:
                a = pool.pop(0)
                b = pool.pop(0)
                u = next_int
                next_int += 1
                children[u] = [a, b]
                parent[a] = u
                parent[b] = u
                bl[a] = float(rng.exponential(0.35) + 0.05)
                bl[b] = float(rng.exponential(0.35) + 0.05)
                pool.append(u)
            side_roots.append(pool[0])
        idx += clade_sz

    # Stitch side_roots along a sequential trunk
    curr_trunk = side_roots[0]
    for sr in side_roots[1:]:
        u = next_int
        next_int += 1
        children[u] = [curr_trunk, sr]
        parent[curr_trunk] = u
        parent[sr] = u
        # Trunk edge slightly longer than side branch attachment to create clear backbone
        bl[curr_trunk] = float(rng.exponential(0.55) + 0.15)
        bl[sr] = float(rng.exponential(0.35) + 0.05)
        curr_trunk = u

    rooted = TreeStruct(
        tip_names=tip_names,
        parent=parent[:next_int],
        children=children[:next_int],
        branch_lengths=bl[:next_int],
        root=curr_trunk,
    )
    return _unroot_binary(rooted)


def _unroot_binary(tree: TreeStruct) -> TreeStruct:
    """Converts a rooted binary tree (degree-2 root) into a trifurcating unrooted binary tree."""
    if tree.n_tips < 3 or len(tree.children[tree.root]) != 2:
        return tree

    c0, c1 = tree.children[tree.root]
    # Pick whichever child is internal as the new trifurcating root
    if len(tree.children[c0]) > 0:
        new_root, other = c0, c1
    else:
        new_root, other = c1, c0

    comb_len = float(tree.branch_lengths[c0] + tree.branch_lengths[c1])
    old_root = tree.root

    # Build compacted node list excluding old_root
    keep_nodes = [u for u in range(tree.n_nodes) if u != old_root]
    old_to_new = {u: i for i, u in enumerate(keep_nodes)}

    n_new = len(keep_nodes)
    parent = np.full(n_new, -1, dtype=np.int32)
    bl = np.zeros(n_new, dtype=np.float64)
    children: List[List[int]] = [[] for _ in range(n_new)]

    for u in keep_nodes:
        nu = old_to_new[u]
        if u == new_root:
            parent[nu] = -1
            bl[nu] = 0.0
            children[nu] = [old_to_new[ch] for ch in tree.children[u]] + [old_to_new[other]]
        elif u == other:
            parent[nu] = old_to_new[new_root]
            bl[nu] = comb_len
            children[nu] = [old_to_new[ch] for ch in tree.children[u]]
        else:
            parent[nu] = old_to_new[int(tree.parent[u])]
            bl[nu] = float(tree.branch_lengths[u])
            children[nu] = [old_to_new[ch] for ch in tree.children[u]]

    return TreeStruct(
        tip_names=list(tree.tip_names),
        parent=parent,
        children=children,
        branch_lengths=bl,
        root=old_to_new[new_root],
    )


def _mean_pairwise_patristic_distance(tree: TreeStruct, sample_pairs: int = 2000, seed: int = 0) -> float:
    """
    Estimates mean pairwise patristic distance on `tree` in O(N) using exact
    tree-edge contribution counting:
      sum_{i < j} d(i, j) = sum_{edge e} length(e) * size(e) * (N - size(e)).
    Exact in O(N) time with zero sampling error!
    """
    n = tree.n_tips
    if n < 2:
        return 0.0

    # Iterative postorder to count tips under each node
    tip_count = np.zeros(tree.n_nodes, dtype=np.int64)
    order: List[int] = []
    stack = [tree.root]
    while stack:
        u = stack.pop()
        order.append(u)
        for ch in tree.children[u]:
            stack.append(ch)

    for u in reversed(order):
        kids = tree.children[u]
        if not kids:
            tip_count[u] = 1
        else:
            tip_count[u] = sum(tip_count[ch] for ch in kids)

    total_patristic = 0.0
    for u in order:
        if u == tree.root:
            continue
        c = int(tip_count[u])
        total_patristic += float(tree.branch_lengths[u]) * c * (n - c)

    n_pairs = n * (n - 1) / 2.0
    return total_patristic / n_pairs


def scale_tree_to_target_p_distance(
    tree: TreeStruct, target_p: float = 0.035, explicit_scale: Optional[float] = None
) -> Tuple[TreeStruct, float]:
    """
    Scales all branch lengths so the expected mean pairwise p-distance under JC69
    equals `target_p` (default 0.035, centered in [0.02, 0.05]).
    If `explicit_scale` is given, multiplies branch lengths directly by it.
    """
    if explicit_scale is not None:
        scale = float(explicit_scale)
    else:
        target_d = -0.75 * np.log(1.0 - (4.0 / 3.0) * target_p)
        curr_mean_d = _mean_pairwise_patristic_distance(tree)
        scale = (target_d / curr_mean_d) if curr_mean_d > 0 else 1.0

    scaled_bl = tree.branch_lengths * scale
    return (
        TreeStruct(
            tip_names=list(tree.tip_names),
            parent=tree.parent.copy(),
            children=[list(ch) for ch in tree.children],
            branch_lengths=scaled_bl,
            root=tree.root,
        ),
        scale,
    )


def simulate_jc69_sequences(
    tree: TreeStruct, seq_length: int = 1750, seed: int = 42
) -> Dict[str, str]:
    """
    Simulates nucleotide evolution down `tree` under the Jukes-Cantor (JC69)
    model using pure NumPy (iterative preorder traversal, no Seq-Gen).
    """
    rng = np.random.default_rng(seed)
    n_nodes = tree.n_nodes
    node_seqs: Dict[int, np.ndarray] = {}
    node_seqs[tree.root] = rng.integers(0, 4, size=seq_length, dtype=np.uint8)

    stack = [tree.root]
    while stack:
        u = stack.pop()
        parent_seq = node_seqs[u]
        for ch in tree.children[u]:
            t = max(0.0, float(tree.branch_lengths[ch]))
            # Under JC69, P(change to any different base) = 0.75 * (1 - exp(-4t/3))
            p_mut = 0.75 * (1.0 - np.exp(-(4.0 / 3.0) * t))
            child_seq = parent_seq.copy()
            if p_mut > 0.0:
                mutate_mask = rng.random(seq_length) < p_mut
                n_mut = int(np.sum(mutate_mask))
                if n_mut > 0:
                    # Shift by 1, 2, or 3 mod 4 uniformly -> guaranteed different base
                    shifts = rng.integers(1, 4, size=n_mut, dtype=np.uint8)
                    child_seq[mutate_mask] = (child_seq[mutate_mask] + shifts) % 4
            node_seqs[ch] = child_seq
            if tree.children[ch]:
                stack.append(ch)
        # Free internal node sequence once all children are generated
        if tree.children[u]:
            del node_seqs[u]

    sequences: Dict[str, str] = {}
    for tip_idx, name in enumerate(tree.tip_names):
        arr = node_seqs[tip_idx]
        sequences[name] = "".join(BASES[arr].tolist())
    return sequences


def write_fasta(sequences: Dict[str, str], filepath: str) -> None:
    with open(filepath, "w") as f:
        for name, seq in sequences.items():
            f.write(f">{name}\n{seq}\n")


def generate_dataset(
    model: str,
    n_taxa: int,
    seq_length: int,
    seed: int,
    output_dir: str,
    target_p_dist: float = 0.035,
    branch_scale: Optional[float] = None,
) -> Dict[str, object]:
    """Generates one synthetic FASTA alignment + ground-truth Newick tree."""
    os.makedirs(output_dir, exist_ok=True)
    if model == "yule":
        raw_tree = generate_yule_tree(n_taxa=n_taxa, seed=seed)
    elif model == "ladder":
        raw_tree = generate_ladder_tree(n_taxa=n_taxa, seed=seed)
    else:
        raise ValueError(f"Unknown tree model: {model}. Expected 'yule' or 'ladder'.")

    true_tree, applied_scale = scale_tree_to_target_p_distance(
        raw_tree, target_p=target_p_dist, explicit_scale=branch_scale
    )
    sequences = simulate_jc69_sequences(
        true_tree, seq_length=seq_length, seed=seed + 100000
    )

    stem = f"synthetic_{model}_n{n_taxa}_s{seed}"
    fasta_path = os.path.join(output_dir, f"{stem}.fasta")
    tree_path = os.path.join(output_dir, f"{stem}_true.nwk")

    write_fasta(sequences, fasta_path)
    with open(tree_path, "w") as f:
        f.write(to_newick(true_tree) + "\n")

    # Compute observed mean pairwise p-distance (on full matrix if n <= 2000, else sample)
    if n_taxa <= 1000:
        _, p_dm = compute_distance_matrix(sequences, model="p-distance", kernel="matmul")
        iu, ju = np.triu_indices(n_taxa, k=1)
        obs_mean_p = float(np.mean(p_dm[iu, ju]))
    else:
        sample_keys = list(sequences.keys())[:500]
        sample_seqs = {k: sequences[k] for k in sample_keys}
        _, p_dm = compute_distance_matrix(sample_seqs, model="p-distance", kernel="matmul")
        iu, ju = np.triu_indices(len(sample_keys), k=1)
        obs_mean_p = float(np.mean(p_dm[iu, ju]))

    return {
        "name": stem,
        "model": model,
        "n_taxa": n_taxa,
        "seq_length": seq_length,
        "seed": seed,
        "branch_scale": applied_scale,
        "target_p_dist": target_p_dist,
        "observed_mean_p_dist": round(obs_mean_p, 6),
        "fasta_path": fasta_path,
        "true_tree_path": tree_path,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate aligned synthetic phylogenetic datasets with known true trees."
    )
    parser.add_argument(
        "--n-taxa",
        type=int,
        nargs="+",
        default=[500, 1000, 2000],
        help="Taxa counts to generate (e.g., 500 1000 2000 4000).",
    )
    parser.add_argument(
        "--seq-length",
        type=int,
        default=1750,
        help="Aligned nucleotide sequence length L (default: 1750).",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=["yule", "ladder"],
        default=["yule", "ladder"],
        help="Tree models to simulate (default: yule ladder).",
    )
    parser.add_argument(
        "--target-p-dist",
        type=float,
        default=0.035,
        help="Target mean pairwise p-distance in [0.02, 0.05] (default: 0.035).",
    )
    parser.add_argument(
        "--branch-scale",
        type=float,
        default=None,
        help="Optional explicit branch-length scaling factor (overrides --target-p-dist).",
    )
    parser.add_argument(
        "--base-seed",
        type=int,
        default=42,
        help="Deterministic base seed (default: 42).",
    )
    parser.add_argument(
        "--output-dir",
        default="synthetic_data",
        help="Output directory for generated FASTA and Newick files (default: synthetic_data).",
    )
    parser.add_argument(
        "--max-taxa",
        type=int,
        default=2000,
        help="Size safety cap (default: 2000). Pass --allow-large to exceed.",
    )
    parser.add_argument(
        "--allow-large",
        action="store_true",
        help="Override --max-taxa safety guard for large datasets (e.g., n=4000).",
    )

    args = parser.parse_args()

    for n in args.n_taxa:
        if n > args.max_taxa and not args.allow_large:
            raise SystemExit(
                f"ERROR: Requested n_taxa={n} exceeds --max-taxa={args.max_taxa}. "
                f"Pass --allow-large to explicitly allow larger datasets."
            )

    manifest = []
    seed_offset = 0
    for model in args.models:
        for n in args.n_taxa:
            seed = args.base_seed + seed_offset
            seed_offset += 1
            info = generate_dataset(
                model=model,
                n_taxa=n,
                seq_length=args.seq_length,
                seed=seed,
                output_dir=args.output_dir,
                target_p_dist=args.target_p_dist,
                branch_scale=args.branch_scale,
            )
            manifest.append(info)
            print(
                f"[SYNTHETIC] {info['name']} | n={n}, L={args.seq_length} | "
                f"mean_p={info['observed_mean_p_dist']:.4f} | "
                f"fasta={info['fasta_path']} | tree={info['true_tree_path']}"
            )

    manifest_path = os.path.join(args.output_dir, "synthetic_manifest.json")
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"[SAVED] Manifest -> {manifest_path}")


if __name__ == "__main__":
    main()
