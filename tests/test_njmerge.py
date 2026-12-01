"""
Tests for Part 3 (Shared NJ Core) and Part 4 (NJMerge).
"""

import json
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from nj_core import (
    NJ_TIE_REL_TOL,
    TreeStruct,
    _stable_pair_key,
    from_newick,
    neighbor_joining_core,
    to_newick,
)
from njmerge import NJMergeFailure, njmerge, njmerge_with_timings
from tree_methods import build_nj, robinson_foulds

REF_NJMERGE_SCRIPT = Path("/tmp/njmerge_ref/python/njmerge.py")


def _random_tree_and_additive_dm(
    n_taxa: int, seed: int
) -> Tuple[List[str], TreeStruct, np.ndarray]:
    """Builds a random unrooted binary tree with positive edge lengths and its exact additive DM."""
    rng = np.random.default_rng(seed)
    taxa = [f"T{i:03d}" for i in range(n_taxa)]

    adj: Dict[int, Dict[int, float]] = {
        0: {n_taxa: float(rng.uniform(0.02, 0.2))},
        1: {n_taxa: float(rng.uniform(0.02, 0.2))},
        2: {n_taxa: float(rng.uniform(0.02, 0.2))},
        n_taxa: {},
    }
    for leaf in (0, 1, 2):
        adj[n_taxa][leaf] = adj[leaf][n_taxa]
    next_internal = n_taxa + 1

    edges: List[Tuple[int, int]] = [(0, n_taxa), (1, n_taxa), (2, n_taxa)]
    for leaf in range(3, n_taxa):
        e_idx = int(rng.integers(0, len(edges)))
        u, v = edges[e_idx]
        old_len = adj[u].pop(v)
        adj[v].pop(u)
        w = next_internal
        next_internal += 1
        frac = float(rng.uniform(0.2, 0.8))
        l_uw = old_len * frac
        l_vw = old_len * (1.0 - frac)
        l_leaf = float(rng.uniform(0.02, 0.2))
        adj[w] = {u: l_uw, v: l_vw, leaf: l_leaf}
        adj[u][w] = l_uw
        adj[v][w] = l_vw
        adj[leaf] = {w: l_leaf}
        edges[e_idx] = (u, w)
        edges.append((v, w))
        edges.append((leaf, w))

    D = np.zeros((n_taxa, n_taxa), dtype=np.float64)
    for src in range(n_taxa):
        stack = [(src, -1, 0.0)]
        while stack:
            curr, par, dist = stack.pop()
            if curr < n_taxa:
                D[src, curr] = dist
            for nb, w_len in adj[curr].items():
                if nb != par:
                    stack.append((nb, curr, dist + w_len))
    D = 0.5 * (D + D.T)
    np.fill_diagonal(D, 0.0)

    n_total = next_internal
    parent = np.full(n_total, -1, dtype=np.int32)
    bl = np.zeros(n_total, dtype=np.float64)
    children: List[List[int]] = [[] for _ in range(n_total)]
    root = n_taxa
    stack_t = [(root, -1)]
    while stack_t:
        u, p = stack_t.pop()
        for nb, w_len in adj[u].items():
            if nb == p:
                continue
            parent[nb] = u
            bl[nb] = w_len
            children[u].append(nb)
            stack_t.append((nb, u))

    tree = TreeStruct(
        tip_names=taxa,
        parent=parent,
        children=children,
        branch_lengths=bl,
        root=root,
    )
    return taxa, tree, D


def _caterpillar_tree_and_additive_dm(
    n_taxa: int, edge_len: float = 0.05
) -> Tuple[List[str], TreeStruct, np.ndarray]:
    """
    Constructs a caterpillar (pectinate) tree ((((T0,T1),T2),T3),...,T_{n-1})
    with uniform positive branch lengths and its exact additive distance matrix.
    Used for Part 4.1(e) (Molloy & Warnow 2019 caterpillar example).
    """
    taxa = [f"T{i:02d}" for i in range(n_taxa)]
    # Leaves 0..n-1; internal nodes n..2n-3 (root = 2n-3 with trifurcation)
    # Spine: n connects (0, 1); n+1 connects (n, 2); ...; 2n-3 connects (2n-4, n-2, n-1)
    n_total = 2 * n_taxa - 2
    parent = np.full(n_total, -1, dtype=np.int32)
    bl = np.zeros(n_total, dtype=np.float64)
    children: List[List[int]] = [[] for _ in range(n_total)]

    curr = n_taxa
    children[curr] = [0, 1]
    parent[0] = parent[1] = curr
    bl[0] = bl[1] = edge_len
    for leaf in range(2, n_taxa - 2):
        nxt = curr + 1
        children[nxt] = [curr, leaf]
        parent[curr] = parent[leaf] = nxt
        bl[curr] = bl[leaf] = edge_len
        curr = nxt
    root = n_total - 1
    children[root] = [curr, n_taxa - 2, n_taxa - 1]
    parent[curr] = parent[n_taxa - 2] = parent[n_taxa - 1] = root
    bl[curr] = bl[n_taxa - 2] = bl[n_taxa - 1] = edge_len

    tree = TreeStruct(
        tip_names=taxa,
        parent=parent,
        children=children,
        branch_lengths=bl,
        root=root,
    )
    # Compute exact patristic distance matrix
    adj: List[List[Tuple[int, float]]] = [[] for _ in range(n_total)]
    for u in range(n_total):
        for ch in children[u]:
            adj[u].append((ch, float(bl[ch])))
            adj[ch].append((u, float(bl[ch])))
    D = np.zeros((n_taxa, n_taxa), dtype=np.float64)
    for src in range(n_taxa):
        stack = [(src, -1, 0.0)]
        while stack:
            u, p, dist = stack.pop()
            if u < n_taxa:
                D[src, u] = dist
            for nb, w in adj[u]:
                if nb != p:
                    stack.append((nb, u, dist + w))
    D = 0.5 * (D + D.T)
    np.fill_diagonal(D, 0.0)
    return taxa, tree, D


def _slow_reference_nj_no_reorder(taxa: List[str], D: np.ndarray) -> TreeStruct:
    """
    Slow reference Saitou-Nei NJ that NEVER swaps/reorders rows (marks merged
    rows inactive instead of swap-with-last), using the same 1e-12 relative
    tolerance and stable global-ID tie-breaking (Part 3.2c).
    """
    n = len(taxa)
    sorted_ranks = {name: rank for rank, name in enumerate(sorted(taxa))}
    max_nodes = 2 * n - 2
    parent = np.full(max_nodes, -1, dtype=np.int32)
    bl = np.zeros(max_nodes, dtype=np.float64)
    children: List[List[int]] = [[] for _ in range(max_nodes)]

    # Dynamic dict-based active distance table (never reorders existing indices)
    active = list(range(n))
    keys = {i: sorted_ranks[taxa[i]] for i in range(n)}
    dist: Dict[Tuple[int, int], float] = {}
    for i in range(n):
        for j in range(n):
            dist[(i, j)] = 0.0 if i == j else float(D[i, j])

    next_u = n
    while len(active) > 3:
        m = len(active)
        r = {a: sum(dist[(a, b)] for b in active if b != a) for a in active}
        q_vals = []
        q_min = float("inf")
        for idx_a in range(m):
            a = active[idx_a]
            for idx_b in range(idx_a + 1, m):
                b = active[idx_b]
                q = (m - 2) * dist[(a, b)] - r[a] - r[b]
                q_vals.append((q, a, b))
                if q < q_min:
                    q_min = q
        tol = NJ_TIE_REL_TOL * max(1.0, abs(q_min))
        best_pair = min(
            (_stable_pair_key(keys[a], keys[b]), a, b)
            for q, a, b in q_vals
            if q <= q_min + tol
        )
        _, bi, bj = best_pair
        d_ij = dist[(bi, bj)]
        li = 0.5 * d_ij + (r[bi] - r[bj]) / (2.0 * (m - 2))
        lj = d_ij - li

        u = next_u
        next_u += 1
        children[u] = [bi, bj]
        parent[bi] = parent[bj] = u
        bl[bi] = li
        bl[bj] = lj
        keys[u] = min(keys[bi], keys[bj])

        remaining = [x for x in active if x != bi and x != bj]
        dist[(u, u)] = 0.0
        for x in remaining:
            dux = 0.5 * (dist[(bi, x)] + dist[(bj, x)] - d_ij)
            dist[(u, x)] = dist[(x, u)] = dux
        active = remaining + [u]

    n0, n1, n2 = active
    d01, d02, d12 = dist[(n0, n1)], dist[(n0, n2)], dist[(n1, n2)]
    root = next_u
    children[root] = [n0, n1, n2]
    parent[n0] = parent[n1] = parent[n2] = root
    bl[n0] = 0.5 * (d01 + d02 - d12)
    bl[n1] = 0.5 * (d01 + d12 - d02)
    bl[n2] = 0.5 * (d02 + d12 - d01)
    return TreeStruct(
        tip_names=list(taxa),
        parent=parent,
        children=children,
        branch_lengths=bl,
        root=root,
    )


def _restrict_tree(tree: TreeStruct, subset_taxa: List[str]) -> TreeStruct:
    """
    Extracts the exact induced unrooted binary subtree of `tree` on `subset_taxa`
    using pure-Python TreeStruct operations (used for Part 4.1(a) Theorem 3).
    """
    n_total = tree.n_nodes
    adj: List[Dict[int, float]] = [{} for _ in range(n_total)]
    for u in range(n_total):
        for ch in tree.children[u]:
            w = float(tree.branch_lengths[ch])
            adj[u][ch] = w
            adj[ch][u] = w

    keep_set = set(subset_taxa)
    # Iteratively prune leaves not in keep_set and suppress degree-2 internal nodes
    active = set(range(n_total))
    changed = True
    while changed:
        changed = False
        for u in list(active):
            if u not in active:
                continue
            deg = len(adj[u])
            is_orig_leaf = u < tree.n_tips
            if deg == 1 and is_orig_leaf and tree.tip_names[u] not in keep_set:
                nb = next(iter(adj[u]))
                del adj[nb][u]
                adj[u].clear()
                active.remove(u)
                changed = True
            elif deg == 1 and not is_orig_leaf:
                nb = next(iter(adj[u]))
                del adj[nb][u]
                adj[u].clear()
                active.remove(u)
                changed = True
            elif deg == 2:
                nbs = list(adj[u].keys())
                a, b = nbs[0], nbs[1]
                w_sum = adj[u][a] + adj[u][b]
                del adj[a][u]
                del adj[b][u]
                adj[a][b] = w_sum
                adj[b][a] = w_sum
                adj[u].clear()
                active.remove(u)
                changed = True

    # Build TreeStruct from remaining active nodes
    leaves = sorted([u for u in active if u < tree.n_tips], key=lambda u: subset_taxa.index(tree.tip_names[u]))
    internals = [u for u in active if u >= tree.n_tips]
    if len(leaves) == 1:
        return TreeStruct(
            tip_names=[tree.tip_names[leaves[0]]],
            parent=np.array([-1], dtype=np.int32),
            children=[[]],
            branch_lengths=np.array([0.0], dtype=np.float64),
            root=0,
        )
    if len(leaves) == 2:
        d = adj[leaves[0]][leaves[1]]
        return TreeStruct(
            tip_names=[tree.tip_names[leaves[0]], tree.tip_names[leaves[1]]],
            parent=np.array([2, 2, -1], dtype=np.int32),
            children=[[], [], [0, 1]],
            branch_lengths=np.array([0.5 * d, 0.5 * d, 0.0], dtype=np.float64),
            root=2,
        )

    old_to_new: Dict[int, int] = {u: i for i, u in enumerate(leaves)}
    for i, u in enumerate(internals):
        old_to_new[u] = len(leaves) + i
    n_new = len(leaves) + len(internals)
    parent_arr = np.full(n_new, -1, dtype=np.int32)
    bl_arr = np.zeros(n_new, dtype=np.float64)
    children_list: List[List[int]] = [[] for _ in range(n_new)]

    root_old = internals[0]
    stack = [(root_old, -1)]
    while stack:
        u, p = stack.pop()
        nu = old_to_new[u]
        for nb, w in adj[u].items():
            if nb == p:
                continue
            nnb = old_to_new[nb]
            parent_arr[nnb] = nu
            bl_arr[nnb] = w
            children_list[nu].append(nnb)
            stack.append((nb, u))

    return TreeStruct(
        tip_names=[tree.tip_names[u] for u in leaves],
        parent=parent_arr,
        children=children_list,
        branch_lengths=bl_arr,
        root=old_to_new[root_old],
    )


# =====================================================================
# PART 3 TESTS: SHARED NJ CORE
# =====================================================================

def test_nj_core_matches_skbio_nj_on_tie_free_random_matrices():
    """Part 3.2(a): NullHook (unconstrained) NJ equals skbio.nj on tie-free random matrices (isolated subprocess so skbio stays unloaded in test process)."""
    code = """
import numpy as np
from skbio import DistanceMatrix as SkbioDM
from skbio.tree import nj as skbio_nj
from nj_core import neighbor_joining_core, from_newick
from tree_methods import robinson_foulds

for seed in [11, 22, 33]:
    rng = np.random.default_rng(seed)
    n = 40
    taxa = [f"T{i:03d}" for i in range(n)]
    M = rng.uniform(0.05, 0.8, size=(n, n))
    D = 0.5 * (M + M.T)
    np.fill_diagonal(D, 0.0)
    our_tree = neighbor_joining_core(taxa, D, constraints=None)
    sk_tree = from_newick(str(skbio_nj(SkbioDM(D, ids=taxa))))
    raw_rf, norm_rf, dropped = robinson_foulds(our_tree, sk_tree)
    assert dropped == 0 and norm_rf == 0.0, f"seed={seed}: raw_rf={raw_rf}"
print("SKBIO_NJ_MATCH_OK")
"""
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    )
    assert "SKBIO_NJ_MATCH_OK" in proc.stdout


def test_nj_core_identical_rows_deterministic_and_order_independent():
    """
    Part 3.2(b) & 3.3: On a matrix with many identical rows, output is
    deterministic across 5 runs AND independent of input taxon order
    (same topology up to relabelling by taxon ID).
    """
    rng = np.random.default_rng(99)
    n = 36
    taxa = [f"Tax_{i:02d}" for i in range(n)]
    M = rng.uniform(0.02, 0.5, size=(n, n))
    D = 0.5 * (M + M.T)
    np.fill_diagonal(D, 0.0)

    # Create multiple large groups of identical rows (distance 0 within group, identical distances out)
    for grp in ([0, 1, 2, 3, 4], [7, 8, 9, 10], [15, 16, 17], [22, 23, 24, 25]):
        rep = grp[0]
        for idx in grp[1:]:
            D[idx, :] = D[rep, :]
            D[:, idx] = D[:, rep]
        for a in grp:
            for b in grp:
                D[a, b] = 0.0

    # Deterministic across 5 identical runs
    nwks = [to_newick(neighbor_joining_core(taxa, D)) for _ in range(5)]
    assert len(set(nwks)) == 1
    ref_tree = from_newick(nwks[0])

    # Independent of input taxon permutation across 5 random permutations
    for p_seed in range(5):
        perm = np.random.default_rng(500 + p_seed).permutation(n)
        perm_taxa = [taxa[i] for i in perm]
        perm_D = D[np.ix_(perm, perm)]
        perm_tree = neighbor_joining_core(perm_taxa, perm_D)
        raw_rf, norm_rf, dropped = robinson_foulds(ref_tree, perm_tree)
        assert dropped == 0
        assert norm_rf == 0.0, f"Permutation {p_seed} changed topology: raw_rf={raw_rf}"


def test_nj_core_swap_with_last_matches_no_reorder_reference():
    """Part 3.2(c): Swap-with-last storage produces identical results to a slow reference NJ that never reorders rows."""
    for seed in [17, 29]:
        rng = np.random.default_rng(seed)
        n = 30
        taxa = [f"S{i:02d}" for i in range(n)]
        M = rng.uniform(0.01, 0.6, size=(n, n))
        D = 0.5 * (M + M.T)
        np.fill_diagonal(D, 0.0)
        # Include ties to stress tie-breaking equivalence under row swaps
        D[2, :] = D[1, :]; D[:, 2] = D[:, 1]; D[1, 2] = D[2, 1] = 0.0
        D[6, :] = D[5, :]; D[:, 6] = D[:, 5]; D[5, 6] = D[6, 5] = 0.0

        fast_tree = neighbor_joining_core(taxa, D)
        slow_tree = _slow_reference_nj_no_reorder(taxa, D)
        raw_rf, norm_rf, dropped = robinson_foulds(fast_tree, slow_tree)
        assert dropped == 0
        assert norm_rf == 0.0, f"Swap-with-last differed from no-reorder NJ: raw_rf={raw_rf}"


# =====================================================================
# PART 4 TESTS: NJMERGE
# =====================================================================

@pytest.mark.parametrize("n_taxa,k_parts,seed", [(24, 3, 41), (40, 4, 42)])
def test_njmerge_theorem_3_restrictions_of_nj_d(n_taxa: int, k_parts: int, seed: int):
    """Part 4.1(a) Theorem 3: constraint trees = exact restrictions of NJ(D) -> output equals NJ(D)."""
    rng = np.random.default_rng(seed)
    taxa = [f"T{i:03d}" for i in range(n_taxa)]
    # Non-additive noisy matrix
    M = rng.uniform(0.05, 0.6, size=(n_taxa, n_taxa))
    D = 0.5 * (M + M.T)
    np.fill_diagonal(D, 0.0)

    nj_full = build_nj(taxa, D)
    perm = rng.permutation(n_taxa)
    groups = [sorted(perm[i::k_parts].tolist()) for i in range(k_parts)]
    constraint_nwks = [
        to_newick(_restrict_tree(nj_full, [taxa[i] for i in g])) for g in groups
    ]

    merged_nwk, timings = njmerge_with_timings(taxa, D, constraint_nwks)
    merged_tree = from_newick(merged_nwk)
    raw_rf, norm_rf, dropped = robinson_foulds(merged_tree, nj_full)
    assert dropped == 0
    assert norm_rf == 0.0, f"Theorem 3 failed: raw_rf={raw_rf}"
    assert timings["njmerge_proposals_examined"] >= n_taxa - 3


@pytest.mark.parametrize("n_taxa,k_parts,seed", [(20, 3, 11), (40, 4, 22), (60, 5, 33)])
def test_njmerge_additive_non_clade_partition_exact_recovery(
    n_taxa: int, k_parts: int, seed: int
):
    """Part 4.1(b): Additive D from known T, random NON-clade partition -> RF == 0."""
    taxa, true_tree, D = _random_tree_and_additive_dm(n_taxa, seed=seed)
    rng = np.random.default_rng(seed + 1000)
    perm = rng.permutation(n_taxa)
    groups = [sorted(perm[i::k_parts].tolist()) for i in range(k_parts)]

    constraint_nwks = [
        to_newick(build_nj([taxa[i] for i in g], D[np.ix_(g, g)])) for g in groups
    ]
    merged_nwk = njmerge(taxa, D, constraint_nwks)
    merged_tree = from_newick(merged_nwk)

    raw_rf, norm_rf, dropped = robinson_foulds(merged_tree, true_tree)
    assert dropped == 0
    assert norm_rf == 0.0, f"Expected RF=0 on additive D, got raw={raw_rf}, norm={norm_rf}"


@pytest.mark.skipif(
    not REF_NJMERGE_SCRIPT.exists(),
    reason="Reference github.com/ekmolloy/njmerge repo not cloned at /tmp/njmerge_ref",
)
def test_njmerge_randomized_equivalence_vs_reference_r3f():
    """
    R3f (replaces the earlier soft >=8/10 noisy test):
    Compare our NJMerge against github.com/ekmolloy/njmerge on 300 randomized
    small non-clade noisy additive instances (n in 20..40, k in 2..4,
    sd in {0.01, 0.05}, tie-free). Asserts 100% outcome agreement and RF == 0
    whenever both succeed (using a subprocess harness that applies only Py3
    maketrans, external _nj_distances to avoid O(n^2) graph deepcopy, and the
    two verified upstream prototype bug fixes documented in
    reference_equivalence_report.json).
    """
    runner_code = r"""
import contextlib, io, json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import dendropy

sys.path.insert(0, str(Path.cwd()))
from nj_core import from_newick, to_newick
from njmerge import NJMergeFailure, njmerge
from tree_methods import build_nj, robinson_foulds

REF_PATH = Path(sys.argv[1])
N_INST = int(sys.argv[2])

def _build_ref_ns():
    src = REF_PATH.read_text(encoding="utf-8").replace(
        "from string import maketrans", "maketrans = str.maketrans"
    )
    # Avoid copying the O(n^2) node_pool distance graph during deepcopy(node)
    src = (
        src.replace("node_pool = []", "node_pool = []\n    nj_distances = {}\n    nj_xsub = {}")
        .replace("nd._nj_distances = {}", "nj_distances[nd] = {}")
        .replace("nd1._nj_xsub = 0.0", "nj_xsub[nd1] = 0.0")
        .replace("nd1._nj_distances[nd2] = d", "nj_distances[nd1][nd2] = d")
        .replace("nd1._nj_xsub += d", "nj_xsub[nd1] += d")
        .replace("v1 = (n - 2) * nd1._nj_distances[nd2]", "v1 = (n - 2) * nj_distances[nd1][nd2]")
        .replace("qvalue = v1 - nd1._nj_xsub - nd2._nj_xsub", "qvalue = v1 - nj_xsub[nd1] - nj_xsub[nd2]")
        .replace("new_node._nj_distances = {}", "nj_distances[new_node] = {}")
        .replace("new_node._nj_xsub = 0.0", "nj_xsub[new_node] = 0.0")
        .replace("v1 += node._nj_distances[node_to_join]", "v1 += nj_distances[node][node_to_join]")
        .replace("v3 = nodes_to_join[0]._nj_distances[nodes_to_join[1]]", "v3 = nj_distances[nodes_to_join[0]][nodes_to_join[1]]")
        .replace("new_node._nj_distances[node] = dist", "nj_distances[new_node][node] = dist")
        .replace("node._nj_distances[new_node] = dist", "nj_distances[node][new_node] = dist")
        .replace("new_node._nj_xsub += dist", "nj_xsub[new_node] += dist")
        .replace("node._nj_xsub += dist", "nj_xsub[node] += dist")
        .replace("node._nj_xsub -= node_to_join._nj_distances[node]", "nj_xsub[node] -= nj_distances[node_to_join][node]")
        .replace("del node_to_join._nj_distances", "del nj_distances[node_to_join]")
        .replace("del node_to_join._nj_xsub", "del nj_xsub[node_to_join]")
        .replace("del tree.seed_node._nj_distances", "del nj_distances[tree.seed_node]")
        .replace("del tree.seed_node._nj_xsub", "del nj_xsub[tree.seed_node]")
    )
    # Upstream prototype bug 1 (njmerge.py:186-189): complement must be within tree's leaf_bitmask
    old_b1 = '''        bitstring1 = b.split_as_bitstring()
        bitstring2 = bitstring1.translate(maketrans("10", "01"))
        bitmask2 = int(bitstring2, 2)
        split_to_node_map[bitmask2] = node'''
    new_b1 = '''        leaf_bitmask = tns.taxa_bitmask(labels=get_leaf_set(tree))
        bitmask2 = leaf_bitmask ^ bitmask1
        split_to_node_map[bitmask2] = node'''
    src = src.replace(old_b1, new_b1, 1)
    # Upstream prototype bug 2 (njmerge.py:786-811): safe deletion of subsumed trees
    old_b2 = '''        delete = False
        for i, li in enumerate(leaves[:-1]):
            j = i + 1
            for lj in leaves[j:]:
                # print("i=%d j=%d" % (i,j))
                if li == lj:
                    print("Tree %d equals %d" % (i, j))
                    delete = True
                    del trees[j]
                    del maps[j]
                    del leaves[j]
                    break
                elif li.issubset(lj):
                    print("Tree %d contained in %d" % (i, j))
                    delete = True
                    del trees[i]
                    del maps[i]
                    del leaves[i]
                    break
                elif lj.issubset(li):
                    print("Tree %d contained in %d" % (j, i))
                    delete = True
                    del trees[j]
                    del maps[j]
                    del leaves[j]
                    break
                j = j + 1'''
    new_b2 = '''        delete = False
        changed = True
        while changed:
            changed = False
            for i in range(len(leaves) - 1):
                for j in range(i + 1, len(leaves)):
                    if leaves[i] == leaves[j] or leaves[j].issubset(leaves[i]):
                        delete = True
                        del trees[j]; del maps[j]; del leaves[j]
                        changed = True
                        break
                    elif leaves[i].issubset(leaves[j]):
                        delete = True
                        del trees[i]; del maps[i]; del leaves[i]
                        changed = True
                        break
                if changed:
                    break'''
    src = src.replace(old_b2, new_b2, 1)
    ns = {}
    exec(compile(src, str(REF_PATH), "exec"), ns)
    return ns

_REF_NS = None

def _worker_case(idx):
    global _REF_NS
    if _REF_NS is None:
        _REF_NS = _build_ref_ns()
    rng = np.random.default_rng(7000 + idx)
    n = int(rng.integers(20, 41))
    k = int(rng.integers(2, 5))
    sd = 0.01 if (idx % 2 == 0) else 0.05
    taxa = [f"T{i:03d}" for i in range(n)]

    # Random additive tree
    adj = {0: {n: float(rng.uniform(0.03, 0.2))}, 1: {n: float(rng.uniform(0.03, 0.2))}, 2: {n: float(rng.uniform(0.03, 0.2))}, n: {}}
    for lf in (0, 1, 2):
        adj[n][lf] = adj[lf][n]
    nxt = n + 1
    edges = [(0, n), (1, n), (2, n)]
    for lf in range(3, n):
        ei = int(rng.integers(0, len(edges)))
        u, v = edges[ei]
        ol = adj[u].pop(v); adj[v].pop(u)
        w = nxt; nxt += 1
        frac = float(rng.uniform(0.2, 0.8))
        adj[w] = {u: ol * frac, v: ol * (1.0 - frac), lf: float(rng.uniform(0.03, 0.2))}
        adj[u][w] = ol * frac; adj[v][w] = ol * (1.0 - frac); adj[lf] = {w: adj[w][lf]}
        edges[ei] = (u, w); edges.append((v, w)); edges.append((lf, w))
    D = np.zeros((n, n), dtype=np.float64)
    for src in range(n):
        st = [(src, -1, 0.0)]
        while st:
            cu, pa, ds = st.pop()
            if cu < n:
                D[src, cu] = ds
            for nb, wl in adj[cu].items():
                if nb != pa:
                    st.append((nb, cu, ds + wl))
    noise = rng.normal(0.0, sd, size=(n, n))
    D = np.maximum(1e-4, 0.5 * (D + D.T) + 0.5 * (noise + noise.T))
    # Tiny unique jitter to guarantee strictly tie-free pairwise distances
    jitter = rng.uniform(1e-9, 9e-9, size=(n, n))
    D = D + 0.5 * (jitter + jitter.T)
    np.fill_diagonal(D, 0.0)

    perm = rng.permutation(n)
    groups = [sorted(perm[i::k].tolist()) for i in range(k)]
    sub_trees = [build_nj([taxa[i] for i in g], D[np.ix_(g, g)]) for g in groups]
    sub_nwks = [to_newick(st) for st in sub_trees]

    our_ok = True
    our_nwk = None
    try:
        our_nwk = njmerge(taxa, D, sub_nwks)
    except NJMergeFailure:
        our_ok = False

    pdm = dendropy.PhylogeneticDistanceMatrix()
    tns = dendropy.TaxonNamespace(taxa)
    pdm.taxon_namespace = tns
    pdm._mapped_taxa = set(tns)
    tx_list = [tns.get_taxon(s) for s in taxa]
    for i, xi in enumerate(tx_list):
        pdm._taxon_phylogenetic_distances[xi] = {xj: float(D[i, j]) for j, xj in enumerate(tx_list)}
    ref_trees = [
        dendropy.Tree.get(data=nw, schema="newick", taxon_namespace=tns, preserve_underscores=True)
        for nw in sub_nwks
    ]
    ref_ok = True
    ref_nwk = None
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            rt = _REF_NS["merge_trees_via_nj"](pdm, ref_trees)
        ref_nwk = rt.as_string(schema="newick").strip()
    except Exception:
        ref_ok = False

    if our_ok != ref_ok:
        return ("DISAGREE", idx, our_ok, ref_ok, None)
    if our_ok and ref_ok:
        our_t = from_newick(our_nwk)
        ref_t = from_newick(ref_nwk)
        _, nrf, dropped = robinson_foulds(our_t, ref_t)
        if dropped != 0 or nrf != 0.0:
            return ("RF_DIFF", idx, our_ok, ref_ok, float(nrf))
        # Also verify every constraint tree is satisfied
        for st in sub_trees:
            _, srf, _ = robinson_foulds(our_t, st)
            if srf != 0.0:
                return ("CONSTRAINT_VIOL", idx, our_ok, ref_ok, float(srf))
        return ("BOTH_OK", idx, True, True, 0.0)
    return ("BOTH_FAIL", idx, False, False, None)

if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=4) as ex:
        res = list(ex.map(_worker_case, range(N_INST)))
    counts = {}
    bad = []
    for r in res:
        counts[r[0]] = counts.get(r[0], 0) + 1
        if r[0] not in ("BOTH_OK", "BOTH_FAIL"):
            bad.append(r)
    print(json.dumps({"counts": counts, "bad": bad}))
"""
    proc = subprocess.run(
        [sys.executable, "-c", runner_code, str(REF_NJMERGE_SCRIPT), "300"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
        timeout=300,
    )
    summary = json.loads(proc.stdout.strip().splitlines()[-1])
    assert summary["bad"] == [], f"Reference equivalence mismatches: {summary}"
    assert summary["counts"].get("BOTH_OK", 0) + summary["counts"].get("BOTH_FAIL", 0) == 300


def test_njmerge_r3e_real_431_h3n2_regression_suite():
    """
    R3e permanent regression suite on the 9 dumped real 431-taxon H3N2 QC smoke
    instances under tests/data/ (6 MERGE_FAILED + 3 SUCCESS).
    """
    summary_path = REPO_ROOT / "tests" / "data" / "r3e_our_summary.json"
    if not summary_path.exists():
        pytest.skip("tests/data/r3e_our_summary.json not present")
    entries = json.loads(summary_path.read_text(encoding="utf-8"))
    assert len(entries) == 9

    for entry in entries:
        inst_dir = REPO_ROOT / "tests" / "data" / entry["name"]
        dm = np.load(inst_dir / "dm.npy")
        taxa = json.loads((inst_dir / "taxa.json").read_text(encoding="utf-8"))
        sub_nwks = [
            ln.strip()
            for ln in (inst_dir / "constraints.nwk").read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        if entry["our_outcome"] == "MERGE_FAILED":
            with pytest.raises(NJMergeFailure) as exc_info:
                njmerge(taxa, dm, sub_nwks)
            assert f"with {entry['our_active_at_fail']} active nodes remaining" in str(exc_info.value)
            assert exc_info.value.diagnostics["njmerge_proposals_examined"] == entry["our_diag"]["njmerge_proposals_examined"]
        else:
            out_nwk, diag = njmerge_with_timings(taxa, dm, sub_nwks)
            expected_nwk = (inst_dir / "our_output.nwk").read_text(encoding="utf-8").strip()
            assert out_nwk == expected_nwk
            merged_tree = from_newick(out_nwk)
            assert set(merged_tree.tip_names) == set(taxa)
            for snw in sub_nwks:
                _, srf, _ = robinson_foulds(merged_tree, from_newick(snw))
                assert srf == 0.0, f"{entry['name']} violated a constraint tree!"
            assert diag["njmerge_proposals_examined"] == entry["our_diag"]["njmerge_proposals_examined"]


def test_njmerge_deterministic_with_ties():
    """Part 4.1(d): Deterministic across runs even with exact distance ties."""
    taxa, _t, D = _random_tree_and_additive_dm(30, seed=77)
    D[1, :] = D[0, :]; D[:, 1] = D[:, 0]; D[0, 1] = D[1, 0] = 0.0
    D[5, :] = D[4, :]; D[:, 5] = D[:, 4]; D[4, 5] = D[5, 4] = 0.0

    groups = [list(range(0, 10)), list(range(10, 20)), list(range(20, 30))]
    sub_nwks = [to_newick(build_nj([taxa[i] for i in g], D[np.ix_(g, g)])) for g in groups]

    out1 = njmerge(taxa, D, sub_nwks)
    out2 = njmerge(taxa, D, sub_nwks)
    out3 = njmerge(taxa, D, sub_nwks)
    assert out1 == out2 == out3


def test_njmerge_caterpillar_interleaved_paper_example():
    """
    Part 4.1(e): Caterpillar example from Molloy & Warnow (2019).
    Interleaving even and odd leaves along a 16-taxon caterpillar creates two
    non-clade subsets whose exact restrictions are both caterpillars; NJMerge
    recovers the exact 16-taxon caterpillar with RF = 0.
    """
    taxa, true_cat, D = _caterpillar_tree_and_additive_dm(16, edge_len=0.05)
    even_idx = [i for i in range(16) if i % 2 == 0]
    odd_idx = [i for i in range(16) if i % 2 == 1]

    sub_even = build_nj([taxa[i] for i in even_idx], D[np.ix_(even_idx, even_idx)])
    sub_odd = build_nj([taxa[i] for i in odd_idx], D[np.ix_(odd_idx, odd_idx)])
    merged_nwk, timings = njmerge_with_timings(
        taxa, D, [to_newick(sub_even), to_newick(sub_odd)]
    )
    merged_tree = from_newick(merged_nwk)

    raw_rf, norm_rf, dropped = robinson_foulds(merged_tree, true_cat)
    assert dropped == 0
    assert norm_rf == 0.0, f"Caterpillar interleaved recovery failed: raw_rf={raw_rf}"
    assert timings["njmerge_proposals_examined"] > 0


def test_njmerge_raises_dedicated_failure_exception_regression():
    """Part 4.1(f): Regression test raising NJMergeFailure (with diagnostics populated)."""
    rng = np.random.default_rng(100)
    n = int(rng.integers(14, 28))
    k = int(rng.integers(2, 5))
    taxa = [f"T{i}" for i in range(n)]
    M = rng.uniform(0.05, 0.5, size=(n, n))
    D = 0.5 * (M + M.T)
    np.fill_diagonal(D, 0.0)
    perm = rng.permutation(n)
    groups = [sorted(perm[i::k].tolist()) for i in range(k)]
    sub_nwks = [to_newick(build_nj([taxa[i] for i in g], D[np.ix_(g, g)])) for g in groups]

    with pytest.raises(NJMergeFailure) as exc_info:
        njmerge(taxa, D, sub_nwks)

    diag = exc_info.value.diagnostics
    assert diag.get("njmerge_proposals_examined", 0) > 0
    assert (
        diag.get("njmerge_rule1_rejections", 0) + diag.get("njmerge_rule2_rejections", 0)
    ) > 0


def test_njmerge_handles_size_1_and_2_subsets_and_single_subset_b2():
    """Handles size-1 and size-2 subsets cleanly, plus B2 single-subset NJ identity."""
    taxa, true_tree, D = _random_tree_and_additive_dm(20, seed=55)

    groups = [[0], [1, 2], list(range(3, 12)), list(range(12, 20))]
    sub_nwks = [to_newick(build_nj([taxa[i] for i in g], D[np.ix_(g, g)])) for g in groups]
    merged_nwk = njmerge(taxa, D, sub_nwks)
    merged_tree = from_newick(merged_nwk)
    assert set(merged_tree.tip_names) == set(taxa)
    assert robinson_foulds(merged_tree, true_tree)[1] == 0.0

    # Single subset equal to all taxa with constraint tree = NJ tree
    nj_tree = build_nj(taxa, D)
    single_merged_nwk = njmerge(taxa, D, [to_newick(nj_tree)])
    assert robinson_foulds(from_newick(single_merged_nwk), nj_tree)[1] == 0.0


def test_njmerge_invalid_constraints_raise_value_error():
    taxa, _t, D = _random_tree_and_additive_dm(10, seed=19)
    sub1 = to_newick(build_nj(taxa[:5], D[:5, :5]))
    with pytest.raises(ValueError):
        njmerge(taxa, D, [sub1])
    sub2 = to_newick(build_nj(taxa[4:], D[4:, 4:]))
    with pytest.raises(ValueError):
        njmerge(taxa, D, [sub1, sub2])


@pytest.mark.skipif(
    not REF_NJMERGE_SCRIPT.exists(),
    reason="Reference github.com/ekmolloy/njmerge repo not cloned at /tmp/njmerge_ref",
)
def test_njmerge_matches_reference_repo_via_subprocess():
    """Part 4.1(g): Compare outputs against github.com/ekmolloy/njmerge on 5 small cases."""
    cases = []
    for seed in [201, 202, 203, 204, 205]:
        taxa, true_tree, D_add = _random_tree_and_additive_dm(16, seed=seed)
        rng = np.random.default_rng(seed + 500)
        noise = rng.normal(0.0, 0.005, size=(16, 16))
        D = np.maximum(0.001, D_add + 0.5 * (noise + noise.T))
        np.fill_diagonal(D, 0.0)
        perm = rng.permutation(16)
        groups = [sorted(perm[i::2].tolist()) for i in range(2)]
        sub_nwks = [to_newick(build_nj([taxa[i] for i in g], D[np.ix_(g, g)])) for g in groups]
        our_nwk = njmerge(taxa, D, sub_nwks)
        cases.append({
            "taxa": taxa,
            "D": D.tolist(),
            "sub_nwks": sub_nwks,
            "our_nwk": our_nwk,
        })

    runner_code = r"""
import contextlib, io, json, sys
import numpy as np
import dendropy

src = open(sys.argv[1]).read().replace("from string import maketrans", "maketrans = str.maketrans")
ns = {}
exec(compile(src, sys.argv[1], "exec"), ns)

cases = json.loads(sys.stdin.read())
out = []
for c in cases:
    D = np.array(c["D"], dtype=np.float64)
    pdm = ns["matrix_to_dendropy_pdm"](D, c["taxa"])
    tns = pdm.taxon_namespace
    trees = [
        dendropy.Tree.get(data=nw, schema="newick", taxon_namespace=tns, preserve_underscores=True)
        for nw in c["sub_nwks"]
    ]
    with contextlib.redirect_stdout(io.StringIO()):
        res_t = ns["merge_trees_via_nj"](pdm, trees)
    out.append(res_t.as_string(schema="newick").strip())
print(json.dumps(out))
"""
    proc = subprocess.run(
        [sys.executable, "-c", runner_code, str(REF_NJMERGE_SCRIPT)],
        input=json.dumps(cases),
        text=True,
        capture_output=True,
        check=True,
        timeout=60,
    )
    ref_nwks = json.loads(proc.stdout)
    assert len(ref_nwks) == 5

    for idx, (case, ref_nwk) in enumerate(zip(cases, ref_nwks)):
        our_tree = from_newick(case["our_nwk"])
        ref_tree = from_newick(ref_nwk)
        raw_rf, norm_rf, dropped = robinson_foulds(our_tree, ref_tree)
        assert dropped == 0
        assert norm_rf == 0.0, f"Case {idx} differed from reference: raw_rf={raw_rf}"
