"""
Validation tests for Part 5 (BME formulas, by-definition equivalence, additive
recovery, taxon insertion order, branch lengths, and oracle comparison).

Saves the structured oracle/validation report to `validation_report.json` at
the repo root. All `skbio` imports are strictly lazy (inside test functions).
"""

import json
import shutil
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pytest
from Bio import SeqIO

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from coordinator import partition_and_slice
from nj_core import TreeStruct, from_newick, get_nontrivial_canonical_splits
from reconstruction import compute_distance_matrix
from tree_methods import (
    bme_tree_length,
    build_bme,
    build_nj,
    robinson_foulds,
)

H3N2_QC_FASTA = REPO_ROOT / "h3n2_qc_aligned.fasta"
VALIDATION_REPORT_PATH = REPO_ROOT / "validation_report.json"


def _random_tree_and_additive_dm(
    n_taxa: int, seed: int
) -> Tuple[List[str], TreeStruct, np.ndarray]:
    rng = np.random.default_rng(seed)
    taxa = [f"T{i:04d}" for i in range(n_taxa)]

    adj: Dict[int, Dict[int, float]] = {
        0: {n_taxa: float(rng.uniform(0.02, 0.2))},
        1: {n_taxa: float(rng.uniform(0.02, 0.2))},
        2: {n_taxa: float(rng.uniform(0.02, 0.2))},
        n_taxa: {},
    }
    for leaf in (0, 1, 2):
        adj[n_taxa][leaf] = adj[leaf][n_taxa]
    next_internal = n_taxa + 1
    edges = [(0, n_taxa), (1, n_taxa), (2, n_taxa)]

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


def _split_branch_length_map(tree: TreeStruct, taxon_to_bit: Dict[str, int]) -> Dict[int, float]:
    """Maps every canonical split bitmask (trivial & non-trivial) of an unrooted binary tree to its branch length."""
    full_mask = (1 << len(taxon_to_bit)) - 1
    sub_mask: Dict[int, int] = {}
    stack = [(tree.root, False)]
    while stack:
        u, visited = stack.pop()
        kids = tree.children[u]
        if not kids:
            sub_mask[u] = taxon_to_bit[tree.tip_names[u]]
        elif not visited:
            stack.append((u, True))
            for ch in kids:
                stack.append((ch, False))
        else:
            m = 0
            for ch in kids:
                m |= sub_mask[ch]
            sub_mask[u] = m

    out: Dict[int, float] = {}
    for u, m in sub_mask.items():
        if u == tree.root:
            continue
        comp = full_mask ^ m
        canon = m if m < comp else comp
        out[canon] = out.get(canon, 0.0) + float(tree.branch_lengths[u])
    return out


# =====================================================================
# PART 5.1: BRUTE-FORCE INSERTION COST & NNI FORMULA VERIFICATION (n <= 9)
# =====================================================================

def _subtree_leaf_weights(adj: List[List[int]], start: int, blocked: int, n_tips: int) -> np.ndarray:
    """Computes Pauplin's balanced weights w[i] = 2^{-depth(i)} for leaves reachable from `start` without crossing `blocked`."""
    w = np.zeros(n_tips, dtype=np.float64)
    stack = [(start, blocked, 0)]
    while stack:
        u, p, depth = stack.pop()
        if u < n_tips:
            w[u] = 2.0 ** (-depth)
        else:
            for nb in adj[u]:
                if nb != p:
                    stack.append((nb, u, depth + 1))
    return w


def _tree_from_adj(adj: List[List[int]], taxa: List[str]) -> TreeStruct:
    n_tips = len(taxa)
    n_total = len(adj)
    root = n_tips  # first internal node
    parent = np.full(n_total, -1, dtype=np.int32)
    children: List[List[int]] = [[] for _ in range(n_total)]
    stack = [(root, -1)]
    while stack:
        u, p = stack.pop()
        for nb in adj[u]:
            if nb != p:
                parent[nb] = u
                children[u].append(nb)
                stack.append((nb, u))
    return TreeStruct(
        tip_names=list(taxa),
        parent=parent,
        children=children,
        branch_lengths=np.zeros(n_total, dtype=np.float64),
        root=root,
    )


@pytest.mark.parametrize("n_taxa,seed", [(5, 1), (6, 2), (7, 3), (8, 4), (9, 5)])
def test_bme_bruteforce_insertion_and_nni_formulas(n_taxa: int, seed: int):
    """
    Part 5.1 (n <= 9):
      1. Insertion cost: cost(e) = Dbar(k, X) + Dbar(k, Y) - Dbar(X, Y)
         satisfies L(T_ins) - L(T) == cost(e) / 2 on EVERY edge e (tol 1e-9).
      2. NNI formula: L(T1) - L(T2) == (S(T1) - S(T2)) / 4 on EVERY internal edge
         for both NNI swaps (tol 1e-9).
    """
    rng = np.random.default_rng(seed + 900)
    # Build a random distance matrix on n_taxa + 1 taxa (n_taxa in tree, 1 extra for insertion)
    m_all = n_taxa + 1
    taxa_all = [f"T{i:04d}" for i in range(m_all)]
    M = rng.uniform(0.05, 1.0, size=(m_all, m_all))
    D_all = 0.5 * (M + M.T)
    np.fill_diagonal(D_all, 0.0)

    taxa = taxa_all[:n_taxa]
    D = D_all[:n_taxa, :n_taxa]

    # Build a random unrooted binary tree on n_taxa leaves
    _, rand_tree, _ = _random_tree_and_additive_dm(n_taxa, seed=seed + 50)
    n_nodes = rand_tree.n_nodes
    adj: List[List[int]] = [[] for _ in range(n_nodes)]
    edges: List[Tuple[int, int]] = []
    for u in range(n_nodes):
        for ch in rand_tree.children[u]:
            adj[u].append(ch)
            adj[ch].append(u)
            edges.append((u, ch))

    L_base = bme_tree_length(rand_tree, taxa, D)

    # 1. Check insertion cost formula on EVERY edge e = (x, y)
    k_idx = n_taxa  # new taxon to insert
    for x, y in edges:
        wx = _subtree_leaf_weights(adj, x, y, n_taxa)
        wy = _subtree_leaf_weights(adj, y, x, n_taxa)
        dbar_kx = float(wx @ D_all[:n_taxa, k_idx])
        dbar_ky = float(wy @ D_all[:n_taxa, k_idx])
        dbar_xy = float(wx @ D @ wy)
        cost_e = dbar_kx + dbar_ky - dbar_xy

        # Construct T_ins by subdividing edge (x, y) with new internal node w and attaching leaf k_idx
        # Remap IDs: leaves 0..n_taxa (k_idx = n_taxa), old internals shifted by +1, new internal at end
        new_n_nodes = n_nodes + 2
        def _shift(u_id: int) -> int:
            return u_id if u_id < n_taxa else u_id + 1

        ins_adj: List[List[int]] = [[] for _ in range(new_n_nodes)]
        for a, b in edges:
            if (a, b) == (x, y):
                continue
            sa, sb = _shift(a), _shift(b)
            ins_adj[sa].append(sb)
            ins_adj[sb].append(sa)
        w_new = new_n_nodes - 1
        sx, sy = _shift(x), _shift(y)
        for nb in (sx, sy, k_idx):
            ins_adj[w_new].append(nb)
            ins_adj[nb].append(w_new)

        t_ins = _tree_from_adj(ins_adj, taxa_all)
        L_ins = bme_tree_length(t_ins, taxa_all, D_all)
        actual_delta = L_ins - L_base
        formula_delta = 0.5 * cost_e
        assert abs(actual_delta - formula_delta) < 1e-9, (
            f"n={n_taxa} edge ({x},{y}): actual={actual_delta} vs cost/2={formula_delta}"
        )

    # 2. Check NNI formula L(T1) - L(T2) = (S(T1) - S(T2)) / 4 on EVERY internal edge (u, v)
    internal_edges = [(u, v) for (u, v) in edges if u >= n_taxa and v >= n_taxa]
    assert len(internal_edges) == n_taxa - 3
    for u, v in internal_edges:
        a, b = [nb for nb in adj[u] if nb != v]
        c, d = [nb for nb in adj[v] if nb != u]
        wa = _subtree_leaf_weights(adj, a, u, n_taxa)
        wb = _subtree_leaf_weights(adj, b, u, n_taxa)
        wc = _subtree_leaf_weights(adj, c, v, n_taxa)
        wd = _subtree_leaf_weights(adj, d, v, n_taxa)

        dab = float(wa @ D @ wb)
        dcd = float(wc @ D @ wd)
        dac = float(wa @ D @ wc)
        dbd = float(wb @ D @ wd)
        dad = float(wa @ D @ wd)
        dbc = float(wb @ D @ wc)

        # In Pauplin's formula around internal edge (u,v) separating (A,B)|(C,D):
        # S(T) = (D_AB + D_CD) + 0.5*(D_AC + D_BD + D_AD + D_BC) -> wait:
        # L(T_AC|BD) - L(T_AB|CD) = 0.25 * ((D_AC + D_BD) - (D_AB + D_CD))?
        # Let's check exact Desper & Gascuel (2002) Eq. 11:
        #   L((A,B)|(C,D)) - L((A,C)|(B,D)) = 0.25 * ( (D_AD + D_BC) - (D_AB + D_CD) )?
        # Wait: swap B and C gives (A,C)|(B,D):
        #   delta = L(T_old) - L(T_new) = 0.25 * ((D_AD + D_BC) - (D_AC + D_BD))?
        # Let's verify using S(T) = D_AC + D_BD + D_AD + D_BC (or S = 2*(D_AB+D_CD) + ...):
        # Specifically:
        #   In T1 = (A,B)|(C,D): p_AB=2 (w=1/2), p_CD=2 (w=1/2), p_AC=p_AD=p_BC=p_BD=3 (w=1/4)
        #     => contribution = 0.5*(D_AB + D_CD) + 0.25*(D_AC + D_AD + D_BC + D_BD)
        #     => 4*L_local(T1) = 2*(D_AB + D_CD) + (D_AC + D_AD + D_BC + D_BD) = S(T1)
        #   In T2 = (A,C)|(B,D): p_AC=2, p_BD=2, others=3
        #     => 4*L_local(T2) = 2*(D_AC + D_BD) + (D_AB + D_AD + D_BC + D_CD) = S(T2)
        #   => L(T1) - L(T2) = (S(T1) - S(T2)) / 4 = 0.25 * ((D_AB + D_CD) - (D_AC + D_BD))!
        S_T1 = 2.0 * (dab + dcd) + (dac + dad + dbc + dbd)

        for swap_idx, (pair1, pair2, S_T2) in enumerate(
            [
                # Swap B and C -> (A, C) | (B, D)
                ((a, c), (b, d), 2.0 * (dac + dbd) + (dab + dad + dbc + dcd)),
                # Swap B and D -> (A, D) | (C, B)
                ((a, d), (c, b), 2.0 * (dad + dbc) + (dab + dac + dbd + dcd)),
            ]
        ):
            nni_adj = [list(nbs) for nbs in adj]
            p1a, p1b = pair1
            p2a, p2b = pair2
            # Rewire u to (v, p1a, p1b) and v to (u, p2a, p2b)
            nni_adj[u] = [v, p1a, p1b]
            nni_adj[v] = [u, p2a, p2b]
            for ch in (p1a, p1b):
                nni_adj[ch] = [u if x in (u, v) else x for x in nni_adj[ch]]
            for ch in (p2a, p2b):
                nni_adj[ch] = [v if x in (u, v) else x for x in nni_adj[ch]]

            t_nni = _tree_from_adj(nni_adj, taxa)
            L_nni = bme_tree_length(t_nni, taxa, D)
            actual_diff = L_base - L_nni
            formula_diff = 0.25 * (S_T1 - S_T2)
            assert abs(actual_diff - formula_diff) < 1e-9, (
                f"n={n_taxa} edge ({u},{v}) swap {swap_idx}: actual={actual_diff} vs (S1-S2)/4={formula_diff}"
            )


# =====================================================================
# PART 5.2: INCREMENTAL PRODUCTION BME vs BY-DEFINITION REFERENCE BME
# =====================================================================

def _by_definition_bme_reference(taxa: List[str], dm: np.ndarray) -> TreeStruct:
    """
    Completely non-incremental, by-definition BME (TaxAdd_BalME + BNNI).
    At every insertion step and every NNI pass, recomputes Pauplin leaf-weight
    matrices W_down and W_up from scratch from the topology and evaluates
    Dbar = W @ D @ W.T directly by definition (no incremental A_down/A_up updates).
    """
    n = len(taxa)
    total_nodes = 2 * n - 2
    parent = np.full(total_nodes, -1, dtype=np.int32)
    left = np.full(total_nodes, -1, dtype=np.int32)
    right = np.full(total_nodes, -1, dtype=np.int32)
    slot_to_taxon = np.full(total_nodes, -1, dtype=np.int32)

    # Initial 3-taxon tree: leaf 0 -> root_child (slot 3) -> leaves (1, 2)
    slot_to_taxon[0] = 0
    slot_to_taxon[1] = 1
    slot_to_taxon[2] = 2
    root_child = 3
    parent[root_child] = 0
    left[root_child] = 1
    right[root_child] = 2
    parent[1] = root_child
    parent[2] = root_child
    m = 4

    def get_preorder(rc: int) -> List[int]:
        out: List[int] = []
        st = [rc]
        while st:
            u = st.pop()
            out.append(u)
            lu = int(left[u])
            if lu >= 0:
                st.append(int(right[u]))
                st.append(lu)
        return out

    def compute_weights_from_scratch(rc: int, cur_m: int, cur_k: int) -> Tuple[np.ndarray, np.ndarray]:
        """Builds W_down (cur_m, cur_k) and W_up (cur_m, cur_k) strictly from Pauplin definitions."""
        pre = get_preorder(rc)
        W_down = np.zeros((cur_m, cur_k), dtype=np.float64)
        W_down[0, 0] = 1.0
        for u in reversed(pre):
            lu = int(left[u])
            if lu < 0:
                W_down[u, int(slot_to_taxon[u])] = 1.0
            else:
                W_down[u] = 0.5 * (W_down[lu] + W_down[int(right[u])])
        W_up = np.zeros((cur_m, cur_k), dtype=np.float64)
        W_up[rc] = W_down[0]
        for u in pre:
            lu = int(left[u])
            if lu >= 0:
                ru = int(right[u])
                W_up[lu] = 0.5 * (W_up[u] + W_down[ru])
                W_up[ru] = 0.5 * (W_up[u] + W_down[lu])
        return W_down, W_up

    # Phase 1: TaxAdd_BalME by definition
    for k in range(3, n):
        pre = get_preorder(root_child)
        W_down, W_up = compute_weights_from_scratch(root_child, m, k)
        Dk = dm[:k, :k]
        dk_vec = dm[:k, k]
        # Exact by-definition average distances from W_down / W_up
        d_k_down = W_down @ dk_vec
        d_k_up = W_up @ dk_vec
        d_up_down = np.sum((W_up @ Dk) * W_down, axis=1)

        best_u = root_child
        best_cost = float("inf")
        for u in pre:
            cost = float(d_k_down[u] + d_k_up[u] - d_up_down[u])
            if cost < best_cost - 1e-12:
                best_cost = cost
                best_u = u

        new_leaf = m
        new_int = m + 1
        m += 2
        slot_to_taxon[new_leaf] = k
        old_p = int(parent[best_u])
        parent[new_int] = old_p
        left[new_int] = best_u
        right[new_int] = new_leaf
        parent[best_u] = new_int
        parent[new_leaf] = new_int
        if old_p == 0:
            root_child = new_int
        elif left[old_p] == best_u:
            left[old_p] = new_int
        else:
            right[old_p] = new_int

    # Phase 2: BNNI by definition
    while True:
        swapped = False
        pre = get_preorder(root_child)
        for u in pre:
            if u == root_child or left[u] < 0:
                continue
            v = int(parent[u])
            a = int(left[u])
            b = int(right[u])
            u_is_left = left[v] == u
            c = int(right[v]) if u_is_left else int(left[v])

            W_down, W_up = compute_weights_from_scratch(root_child, m, n)
            wa, wb, wc, wd = W_down[a], W_down[b], W_down[c], W_up[v]
            # Exact Desper & Gascuel NNI deltas
            dab = float(wa @ dm @ wb)
            dcd = float(wc @ dm @ wd)
            dac = float(wa @ dm @ wc)
            dbd = float(wb @ dm @ wd)
            dad = float(wa @ dm @ wd)
            dbc = float(wb @ dm @ wc)

            # Swap 1: swap a and c -> (c, b) | (a, d) => improvement = (dac + dbd) - (dab + dcd)?
            # Swap a & c turns (a,b)|(c,d) into (c,b)|(a,d): new pairs are (c,b) and (a,d)
            imp1 = 0.25 * ((dab + dcd) - (dbc + dad))
            # Swap 2: swap b and c -> (a, c) | (b, d): new pairs are (a,c) and (b,d)
            imp2 = 0.25 * ((dab + dcd) - (dac + dbd))

            if imp1 > 1e-12 and imp1 >= imp2:
                left[u] = c
                parent[c] = u
                if u_is_left:
                    right[v] = a
                else:
                    left[v] = a
                parent[a] = v
                swapped = True
            elif imp2 > 1e-12:
                right[u] = c
                parent[c] = u
                if u_is_left:
                    right[v] = b
                else:
                    left[v] = b
                parent[b] = v
                swapped = True
        if not swapped:
            break

    # Convert to canonical TreeStruct
    slot_to_out = np.full(m, -1, dtype=np.int32)
    nxt_i = n
    for s in range(m):
        tx = int(slot_to_taxon[s])
        if tx >= 0:
            slot_to_out[s] = tx
        else:
            slot_to_out[s] = nxt_i
            nxt_i += 1
    out_root = int(slot_to_out[root_child])
    out_parent = np.full(total_nodes, -1, dtype=np.int32)
    out_children: List[List[int]] = [[] for _ in range(total_nodes)]
    ol0, or0 = int(slot_to_out[int(left[root_child])]), int(slot_to_out[int(right[root_child])])
    out_children[out_root] = [0, ol0, or0]
    out_parent[0] = out_parent[ol0] = out_parent[or0] = out_root
    for s in get_preorder(root_child):
        if s == root_child or left[s] < 0:
            continue
        ou = int(slot_to_out[s])
        ol, or_ = int(slot_to_out[int(left[s])]), int(slot_to_out[int(right[s])])
        out_children[ou] = [ol, or_]
        out_parent[ol] = out_parent[or_] = ou
    return TreeStruct(
        tip_names=list(taxa),
        parent=out_parent,
        children=out_children,
        branch_lengths=np.zeros(total_nodes, dtype=np.float64),
        root=out_root,
    )


def test_bme_incremental_matches_by_definition_on_20_random_matrices():
    """Part 5.2: Incremental production build_bme equals by-definition reference BME on 20 random matrices (n in 20..100)."""
    sizes = [20, 24, 28, 32, 36, 40, 44, 48, 52, 56, 60, 64, 68, 72, 76, 80, 84, 88, 94, 100]
    assert len(sizes) == 20
    for idx, n in enumerate(sizes):
        rng = np.random.default_rng(1200 + idx)
        taxa = [f"T{i:03d}" for i in range(n)]
        M = rng.uniform(0.05, 0.9, size=(n, n))
        D = 0.5 * (M + M.T)
        np.fill_diagonal(D, 0.0)

        prod_tree = build_bme(taxa, D, nni=True)
        ref_tree = _by_definition_bme_reference(taxa, D)
        raw_rf, norm_rf, dropped = robinson_foulds(prod_tree, ref_tree)
        assert dropped == 0
        assert norm_rf == 0.0, f"Case {idx} (n={n}): incremental BME differed from by-definition reference (raw_rf={raw_rf})"


# =====================================================================
# PART 5.4: WORKER LOCAL TAXON ORDER EQUALS GLOBAL ORDER RESTRICTED TO SUBSET
# =====================================================================

@pytest.mark.parametrize("strategy", ["random", "agglomerative"])
@pytest.mark.parametrize("merge", ["njmerge", "graft"])
def test_bme_worker_taxon_order_matches_global_order(strategy: str, merge: str):
    """Part 5.4: Every worker's local taxon order equals the global taxon order restricted to its subset."""
    taxa, _t, dm = _random_tree_and_additive_dm(40, seed=54)
    seqs = {t: "ACGT" * 20 for t in taxa}
    global_pos = {t: idx for idx, t in enumerate(taxa)}

    _, part_taxa_lists, _, _, _, _, _ = partition_and_slice(
        sequences=seqs,
        global_taxa=taxa,
        global_dm=dm,
        k_partitions=4,
        strategy=strategy,
        seed=42,
        merge=merge,
        min_cluster_size=3,
    )
    for part_taxa in part_taxa_lists:
        positions = [global_pos[t] for t in part_taxa]
        assert positions == sorted(positions), (
            f"Worker taxon order violated global order for strategy={strategy}, merge={merge}"
        )


# =====================================================================
# PART 5.5: ADDITIVE BRANCH LENGTH RECOVERY (TOLERANCE 1e-9)
# =====================================================================

@pytest.mark.parametrize("n_taxa,seed", [(10, 551), (30, 552), (50, 553)])
def test_bme_additive_branch_lengths_match_true_lengths(n_taxa: int, seed: int):
    """Part 5.5: On additive matrices, BME estimated branch lengths equal true branch lengths (tol 1e-9)."""
    taxa, true_tree, D = _random_tree_and_additive_dm(n_taxa, seed=seed)
    bme_tree = build_bme(taxa, D, nni=True)

    assert robinson_foulds(bme_tree, true_tree)[1] == 0.0

    taxon_to_bit = {t: (1 << i) for i, t in enumerate(taxa)}
    true_bl = _split_branch_length_map(true_tree, taxon_to_bit)
    est_bl = _split_branch_length_map(bme_tree, taxon_to_bit)

    assert set(true_bl.keys()) == set(est_bl.keys())
    max_err = max(abs(true_bl[s] - est_bl[s]) for s in true_bl)
    assert max_err < 1e-9, f"n={n_taxa}: max branch length error={max_err}"


# =====================================================================
# PART 5.3 & 5.6: ADDITIVE RECOVERY & ORACLE REPORT (validation_report.json)
# =====================================================================

def test_tree_methods_validation_and_write_report():
    """Part 5.3, 5.6 & Addendum A5: additive recovery + lazy skbio oracle comparison -> validation_report.json."""
    from skbio import DistanceMatrix as SkbioDM
    from skbio.tree import bme as skbio_bme
    from skbio.tree import nj as skbio_nj
    from skbio.tree import nni as skbio_nni

    report: Dict[str, object] = {
        "fastme_binary_available": shutil.which("fastme") is not None,
        "additive_exact_recovery": [],
        "nj_vs_skbio_nj": [],
        "bme_vs_skbio_bme_nni": [],
    }

    # 1. Additive distance matrices (n in {10, 50, 200}): RF == 0 and branch lengths exact
    for idx, n_taxa in enumerate([10, 50, 200]):
        taxa, true_tree, D = _random_tree_and_additive_dm(n_taxa, seed=300 + idx)

        t0 = time.perf_counter()
        nj_tree = build_nj(taxa, D)
        nj_sec = time.perf_counter() - t0
        nj_raw_rf, nj_norm_rf, _ = robinson_foulds(nj_tree, true_tree)

        t0 = time.perf_counter()
        bme_tree, bme_stats = build_bme(taxa, D, nni=True, return_stats=True)
        bme_sec = time.perf_counter() - t0
        bme_raw_rf, bme_norm_rf, _ = robinson_foulds(bme_tree, true_tree)

        pauplin_len = bme_tree_length(bme_tree, taxa, D)
        sum_bl = float(np.sum(bme_tree.branch_lengths))
        pauplin_diff = abs(pauplin_len - sum_bl)

        taxon_to_bit = {t: (1 << i) for i, t in enumerate(taxa)}
        true_bl = _split_branch_length_map(true_tree, taxon_to_bit)
        est_bl = _split_branch_length_map(bme_tree, taxon_to_bit)
        max_bl_err = max(abs(true_bl[s] - est_bl[s]) for s in true_bl)

        report["additive_exact_recovery"].append(
            {
                "n_taxa": n_taxa,
                "nj_norm_rf": float(nj_norm_rf),
                "nj_sec": round(nj_sec, 6),
                "bme_norm_rf": float(bme_norm_rf),
                "bme_sec": round(bme_sec, 6),
                "bme_nni_passes": int(bme_stats["nni_passes"]),
                "bme_nni_swaps": int(bme_stats["nni_swaps"]),
                "bme_max_branch_len_err": float(max_bl_err),
                "pauplin_vs_branch_sum_abs_diff": float(pauplin_diff),
            }
        )

        assert nj_norm_rf == 0.0, f"NJ failed additive recovery at n={n_taxa}: raw_rf={nj_raw_rf}"
        assert bme_norm_rf == 0.0, f"BME failed additive recovery at n={n_taxa}: raw_rf={bme_raw_rf}"
        assert max_bl_err < 1e-9, f"BME branch length error at n={n_taxa}: {max_bl_err}"
        assert pauplin_diff < 1e-10, f"Pauplin identity mismatch at n={n_taxa}: diff={pauplin_diff}"

    # 2. build_nj vs skbio.tree.nj on noisy tie-free matrices -> RF == 0
    for trial, noise_sd in enumerate([0.005, 0.02, 0.05]):
        n_taxa = 50
        taxa, _true, D_add = _random_tree_and_additive_dm(n_taxa, seed=400 + trial)
        rng = np.random.default_rng(500 + trial)
        noise = rng.normal(0.0, noise_sd, size=(n_taxa, n_taxa))
        D = np.maximum(1e-4, D_add + 0.5 * (noise + noise.T))
        np.fill_diagonal(D, 0.0)

        our_nj = build_nj(taxa, D)
        sk_dm = SkbioDM(D, ids=taxa)
        sk_nj = from_newick(str(skbio_nj(sk_dm)))

        raw_rf, norm_rf, _ = robinson_foulds(our_nj, sk_nj)
        report["nj_vs_skbio_nj"].append(
            {
                "case": f"noisy_tie_free_sd_{noise_sd}",
                "n_taxa": n_taxa,
                "raw_rf": float(raw_rf),
                "norm_rf": float(norm_rf),
            }
        )
        assert norm_rf == 0.0, f"build_nj differed from skbio.nj: raw_rf={raw_rf}"

    # Noisy matrix with exact ties (report only)
    taxa_t, _true_t, D_t = _random_tree_and_additive_dm(40, seed=450)
    D_t[1, :] = D_t[0, :]; D_t[:, 1] = D_t[:, 0]; D_t[0, 1] = D_t[1, 0] = 0.0
    D_t[2, :] = D_t[0, :]; D_t[:, 2] = D_t[:, 0]; D_t[0, 2] = D_t[2, 0] = D_t[1, 2] = D_t[2, 1] = 0.0
    our_nj_t = build_nj(taxa_t, D_t)
    sk_nj_t = from_newick(str(skbio_nj(SkbioDM(D_t, ids=taxa_t))))
    raw_rf_t, norm_rf_t, _ = robinson_foulds(our_nj_t, sk_nj_t)
    report["nj_vs_skbio_nj"].append(
        {
            "case": "noisy_with_exact_ties",
            "n_taxa": 40,
            "raw_rf": float(raw_rf_t),
            "norm_rf": float(norm_rf_t),
            "note": "Tie-breaking order may differ from skbio; deterministic within build_nj.",
        }
    )

    # 3. Part 5.6: build_bme vs skbio bme + nni(balanced=True) (report RF and shared bme_tree_length)
    bme_cases: List[Tuple[str, List[str], np.ndarray]] = []
    for trial, (n_taxa, noise_sd) in enumerate([(50, 0.02), (100, 0.03)]):
        taxa_b, _true_b, D_add = _random_tree_and_additive_dm(n_taxa, seed=600 + trial)
        rng = np.random.default_rng(700 + trial)
        noise = rng.normal(0.0, noise_sd, size=(n_taxa, n_taxa))
        D_b = np.maximum(1e-4, D_add + 0.5 * (noise + noise.T))
        np.fill_diagonal(D_b, 0.0)
        bme_cases.append((f"synthetic_noisy_n{n_taxa}_sd{noise_sd}", taxa_b, D_b))

    if H3N2_QC_FASTA.exists():
        recs = list(SeqIO.parse(str(H3N2_QC_FASTA), "fasta"))[:120]
        seq_dict = {r.id: str(r.seq) for r in recs}
        h_taxa, h_dm = compute_distance_matrix(seq_dict, model="jc69", kernel="matmul")
        bme_cases.append(("h3n2_qc_first_120", h_taxa, h_dm))

    for case_name, c_taxa, c_dm in bme_cases:
        t0 = time.perf_counter()
        our_bme, bme_stats = build_bme(c_taxa, c_dm, nni=True, return_stats=True)
        our_sec = time.perf_counter() - t0
        our_len = bme_tree_length(our_bme, c_taxa, c_dm)

        t0 = time.perf_counter()
        sk_dm = SkbioDM(c_dm, ids=c_taxa)
        sk_init = skbio_bme(sk_dm)
        sk_opt = skbio_nni(sk_init, sk_dm, balanced=True)
        sk_sec = time.perf_counter() - t0
        sk_tree = from_newick(str(sk_opt))
        sk_len = bme_tree_length(sk_tree, c_taxa, c_dm)

        raw_rf, norm_rf, dropped = robinson_foulds(our_bme, sk_tree)
        assert dropped == 0
        assert np.isfinite(our_len) and np.isfinite(sk_len)

        report["bme_vs_skbio_bme_nni"].append(
            {
                "case": case_name,
                "n_taxa": len(c_taxa),
                "our_bme_length": float(our_len),
                "skbio_bme_nni_length": float(sk_len),
                "length_diff_our_minus_skbio": float(our_len - sk_len),
                "raw_rf_vs_skbio": float(raw_rf),
                "norm_rf_vs_skbio": float(norm_rf),
                "our_bme_nni_passes": int(bme_stats["nni_passes"]),
                "our_bme_nni_swaps": int(bme_stats["nni_swaps"]),
                "our_sec": round(our_sec, 6),
                "skbio_sec": round(sk_sec, 6),
            }
        )

    VALIDATION_REPORT_PATH.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    assert VALIDATION_REPORT_PATH.exists()
