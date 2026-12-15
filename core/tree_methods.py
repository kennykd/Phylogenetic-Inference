"""
Pure Python + NumPy phylogenetic tree reconstruction methods.

Public API (Addendum A1 / B2):
  - TreeStruct (re-exported from nj_core)
  - build_nj(taxa, dm) -> TreeStruct
  - build_bme(taxa, dm, nni=True, max_nni_passes=None) -> TreeStruct
  - to_newick(tree) -> str
  - from_newick(newick) -> TreeStruct
  - bme_tree_length(tree, taxa, dm) -> float
  - robinson_foulds(tree1, tree2) -> Tuple[float, float, int]

Design notes:
  - All benchmarked tree construction runs in-process in Python + NumPy only
    (no subprocesses, no temp files, no compiled/third-party tree builders).
  - build_nj is a thin wrapper around nj_core.neighbor_joining_core.
  - build_bme implements Desper & Gascuel (2002) TaxAdd_BalME + Balanced NNI
    (BNNI), WITHOUT SPR moves (deliberate limitation versus FastME).
"""

from typing import Dict, List, Optional, Tuple

import numpy as np

from core.nj_core import (
    InvalidOutputError,
    NJMergeFailure,
    TreeStruct,
    from_newick,
    get_nontrivial_canonical_splits,
    neighbor_joining_core,
    to_newick,
)


def build_nj(taxa: List[str], dm: np.ndarray) -> TreeStruct:
    """
    Reconstructs an unrooted phylogenetic tree using vectorized Saitou-Nei (1987)
    Neighbor-Joining via the shared nj_core engine.
    """
    return neighbor_joining_core(taxa=taxa, D=dm, constraints=None)


# =====================================================================
# BALANCED MINIMUM EVOLUTION (DESPER & GASCUEL 2002: TaxAdd_BalME + BNNI)
# =====================================================================

def _recompute_balanced_matrices(
    root_child: int,
    left: np.ndarray,
    right: np.ndarray,
    n_active_nodes: int,
    dm: np.ndarray,
    n_leaves_added: int,
    A_down: np.ndarray,
    A_up: np.ndarray,
) -> Tuple[List[int], List[int]]:
    """
    Computes exact balanced average distances between all down-subtrees (A_down)
    and between every edge's up-subtree and all down-subtrees (A_up) in O(k^2)
    vectorized NumPy operations.

    Tree is temporarily rooted at leaf 0, whose sole child is `root_child`.
    Returns (preorder_nodes, postorder_nodes) excluding leaf 0.
    """
    # Iterative preorder & postorder traversal starting from root_child
    preorder: List[int] = []
    stack = [root_child]
    while stack:
        u = stack.pop()
        preorder.append(u)
        lu = int(left[u])
        if lu >= 0:
            ru = int(right[u])
            stack.append(ru)
            stack.append(lu)
    postorder = preorder[::-1]

    # Reset leaf-to-leaf block
    A_down[:n_leaves_added, :n_leaves_added] = dm[:n_leaves_added, :n_leaves_added]

    # Bottom-up: A_down[u, :m] = 0.5 * (A_down[left[u], :m] + A_down[right[u], :m])
    # First compute internal rows against leaves, then against internal nodes
    for u in postorder:
        lu = int(left[u])
        if lu >= 0:
            ru = int(right[u])
            row = 0.5 * (A_down[lu, :n_active_nodes] + A_down[ru, :n_active_nodes])
            A_down[u, :n_active_nodes] = row
            A_down[:n_active_nodes, u] = row
            A_down[u, u] = 0.0

    # Top-down: A_up[u, v] = D(T_up(u), T_down(v))
    # At root_child, T_up(root_child) = {0}
    A_up[root_child, :n_active_nodes] = A_down[0, :n_active_nodes]
    for p in preorder:
        lp = int(left[p])
        if lp >= 0:
            rp = int(right[p])
            A_up[lp, :n_active_nodes] = 0.5 * (
                A_up[p, :n_active_nodes] + A_down[rp, :n_active_nodes]
            )
            A_up[rp, :n_active_nodes] = 0.5 * (
                A_up[p, :n_active_nodes] + A_down[lp, :n_active_nodes]
            )

    return preorder, postorder


DEFAULT_BME_MAX_NNI_PASSES = 300


def build_bme(
    taxa: List[str],
    dm: np.ndarray,
    nni: bool = True,
    max_nni_passes: Optional[int] = None,
    return_stats: bool = False,
):
    """
    Balanced Minimum Evolution (Desper & Gascuel, 2002):
      1. TaxAdd_BalME: stepwise taxon insertion in input order onto the edge
         that minimizes Pauplin's balanced minimum evolution tree length.
      2. Balanced NNI (BNNI): iterative nearest-neighbor interchange passes
         until a full pass makes zero improving swaps (or `max_nni_passes` reached).
      3. Balanced ME branch length assignment (Desper & Gascuel 2002, Eq. 8).

    Deliberate limitation vs. FastME: does NOT perform SPR topological moves.

    Tie-breaking rule (deterministic):
      - During TaxAdd_BalME, ties in edge insertion delta are broken by first
        edge encountered in deterministic preorder traversal (left child before
        right child).
      - During BNNI, ties in swap improvement are broken by first internal edge
        in preorder traversal, preferring Swap 1 (left-sibling swap) over Swap 2.

    Parameters
    ----------
    taxa : List[str]
        Ordered taxon IDs.
    dm : np.ndarray
        (N, N) symmetric float64 dissimilarity matrix.
    nni : bool
        If True (default), perform Balanced NNI refinement after TaxAdd_BalME.
    max_nni_passes : Optional[int]
        Maximum number of BNNI passes (None defaults to DEFAULT_BME_MAX_NNI_PASSES=300).
    return_stats : bool
        If True, returns (TreeStruct, {"nni_passes": int, "nni_swaps": int,
        "nni_converged": bool, "nni_pass_cap": int}).
    """
    n = len(taxa)
    if n == 0:
        raise ValueError("Cannot reconstruct tree from 0 taxa.")
    if dm.shape != (n, n):
        raise ValueError(f"Distance matrix shape {dm.shape} does not match {n} taxa.")

    pass_cap = DEFAULT_BME_MAX_NNI_PASSES if max_nni_passes is None else int(max_nni_passes)
    stats = {
        "nni_passes": 0,
        "nni_swaps": 0,
        "nni_converged": True,
        "nni_pass_cap": pass_cap,
    }

    if n <= 3:
        tree = neighbor_joining_core(taxa=taxa, D=dm, constraints=None)
        return (tree, stats) if return_stats else tree

    # Tree rooted temporarily at leaf 0.
    # Node indices:
    #   Leaves:   0 .. n - 1
    #   Internal: n .. 2*n - 3   (total n - 2 internal nodes)
    # To keep active nodes contiguous during TaxAdd_BalME, we allocate all
    # 2n - 2 slots up front and maintain the active node indices cleanly.
    total_nodes = 2 * n - 2
    parent = np.full(total_nodes, -1, dtype=np.int32)
    left = np.full(total_nodes, -1, dtype=np.int32)
    right = np.full(total_nodes, -1, dtype=np.int32)

    # Initial 3-taxon tree: leaf 0 -> internal node n -> leaves (1, 2)
    v0 = n
    parent[v0] = 0
    left[0] = v0
    left[v0] = 1
    right[v0] = 2
    parent[1] = v0
    parent[2] = v0
    root_child = v0
    next_internal = n + 1

    # Average distance matrices indexed by node ID in [0, total_nodes)
    # Using active dense index packing isn't needed if we index leaves 0..k-1
    # and internals n..next_internal-1; to keep slice ops contiguous, we store
    # active nodes in order: leaves 0..n-1, internals n..2n-3.
    # Even better: pack internal node IDs starting at n so we only slice
    # active_idx = [0..k-1] U [n..next_internal-1], OR re-index leaves & internals
    # sequentially as they are added:
    #   slot 0 -> leaf 0, slot 1 -> leaf 1, slot 2 -> leaf 2, slot 3 -> internal_0,
    #   slot 4 -> leaf 3, slot 5 -> internal_1, ...
    # That keeps ALL active nodes in a SINGLE contiguous prefix [0 : m]!
    # Let's use contiguous slot indexing for maximum NumPy speed!

    # Re-initialize with contiguous slot indexing:
    # node_is_leaf / slot_to_taxon:
    slot_to_taxon = np.full(total_nodes, -1, dtype=np.int32)
    slot_to_taxon[0] = 0
    slot_to_taxon[1] = 1
    slot_to_taxon[2] = 2
    # Slot 3 is the first internal node
    parent.fill(-1)
    left.fill(-1)
    right.fill(-1)
    parent[3] = 0
    left[0] = 3
    left[3] = 1
    right[3] = 2
    parent[1] = 3
    parent[2] = 3
    root_child = 3
    m = 4  # number of active nodes in slots 0..m-1

    D = np.array(dm, dtype=np.float64, copy=True)
    np.fill_diagonal(D, 0.0)

    A_down = np.zeros((total_nodes, total_nodes), dtype=np.float64)
    A_up = np.zeros((total_nodes, total_nodes), dtype=np.float64)

    # Initialize A_down and A_up for the 3-taxon tree (slots 0, 1, 2, 3)
    A_down[0, 1] = A_down[1, 0] = D[0, 1]
    A_down[0, 2] = A_down[2, 0] = D[0, 2]
    A_down[1, 2] = A_down[2, 1] = D[1, 2]
    A_down[3, 0] = A_down[0, 3] = 0.5 * (D[0, 1] + D[0, 2])
    A_down[3, 1] = A_down[1, 3] = 0.5 * D[1, 2]
    A_down[3, 2] = A_down[2, 3] = 0.5 * D[1, 2]
    A_up[3, :4] = A_down[0, :4]
    A_up[1, :4] = 0.5 * (A_up[3, :4] + A_down[2, :4])
    A_up[2, :4] = 0.5 * (A_up[3, :4] + A_down[1, :4])

    # Pre-allocate scratch arrays
    d_k_down = np.zeros(total_nodes, dtype=np.float64)
    d_k_up = np.zeros(total_nodes, dtype=np.float64)
    edge_delta = np.zeros(total_nodes, dtype=np.float64)

    # Track preorder iteratively
    def get_preorder(rc: int) -> List[int]:
        order: List[int] = []
        stk = [rc]
        while stk:
            u = stk.pop()
            order.append(u)
            lu = int(left[u])
            if lu >= 0:
                stk.append(int(right[u]))
                stk.append(lu)
        return order

    # -----------------------------------------------------------------
    # PHASE 1: TaxAdd_BalME (Stepwise addition of taxa k = 3 .. n - 1)
    # -----------------------------------------------------------------
    leaf_slots = [0, 1, 2]
    for k in range(3, n):
        preorder = get_preorder(root_child)
        postorder = preorder[::-1]

        # 1. Compute balanced average distance from new taxon k to every down-subtree
        d_k_down[0] = D[k, 0]
        for u in postorder:
            lu = int(left[u])
            if lu < 0:
                d_k_down[u] = D[k, int(slot_to_taxon[u])]
            else:
                d_k_down[u] = 0.5 * (d_k_down[lu] + d_k_down[int(right[u])])

        # 2. Compute balanced average distance from k to every up-subtree & score edges
        d_k_up[root_child] = D[k, 0]
        edge_delta[root_child] = 0.0
        best_edge = root_child
        best_val = 0.0

        for p in preorder:
            lp = int(left[p])
            if lp >= 0:
                rp = int(right[p])
                dk_up_p = d_k_up[p]
                d_lr = A_down[lp, rp]
                base = edge_delta[p] - 0.25 * (dk_up_p + d_lr)

                # Left edge (p, lp): sibling is rp
                d_k_up[lp] = 0.5 * (dk_up_p + d_k_down[rp])
                val_l = base + 0.25 * (d_k_down[lp] + A_up[p, rp])
                edge_delta[lp] = val_l
                if val_l < best_val - 1e-15:
                    best_val = val_l
                    best_edge = lp

                # Right edge (p, rp): sibling is lp
                d_k_up[rp] = 0.5 * (dk_up_p + d_k_down[lp])
                val_r = base + 0.25 * (d_k_down[rp] + A_up[p, lp])
                edge_delta[rp] = val_r
                if val_r < best_val - 1e-15:
                    best_val = val_r
                    best_edge = rp

        # 3. Insert new leaf slot `lk` and new internal slot `w` on edge (p_star, best_edge)
        lk = m
        w = m + 1
        m += 2
        slot_to_taxon[lk] = k
        leaf_slots.append(lk)

        p_star = int(parent[best_edge])
        parent[w] = p_star
        if p_star == 0:
            left[0] = w
            root_child = w
        elif left[p_star] == best_edge:
            left[p_star] = w
        else:
            right[p_star] = w

        left[w] = best_edge
        right[w] = lk
        parent[best_edge] = w
        parent[lk] = w

        # 4. Update A_down (O(k * depth) vectorized along ancestor path) and A_up
        # Set row/col for new leaf lk
        A_down[lk, :lk] = d_k_down[:lk]
        A_down[:lk, lk] = d_k_down[:lk]
        A_down[lk, lk] = 0.0

        # Walk ancestors from w up to root_child, updating A_down rows/cols
        curr = w
        while curr != 0:
            lc = int(left[curr])
            rc = int(right[curr])
            row = 0.5 * (A_down[lc, :m] + A_down[rc, :m])
            A_down[curr, :m] = row
            A_down[:m, curr] = row
            A_down[curr, curr] = 0.0
            curr = int(parent[curr])

        # Recompute A_up in one contiguous top-down vectorized pass
        # (only for internal nodes' children pairs via preorder)
        new_pre = get_preorder(root_child)
        A_up[root_child, :m] = A_down[0, :m]
        for p in new_pre:
            lp = int(left[p])
            if lp >= 0:
                rp = int(right[p])
                A_up[lp, :m] = 0.5 * (A_up[p, :m] + A_down[rp, :m])
                A_up[rp, :m] = 0.5 * (A_up[p, :m] + A_down[lp, :m])

    # -----------------------------------------------------------------
    # PHASE 2: Balanced NNI (BNNI) — No SPR moves (per A3 / B6)
    # -----------------------------------------------------------------
    if nni:
        nni_eps = 1e-12
        stats["nni_converged"] = False
        pass_num = 0
        while pass_num < pass_cap:
            pass_num += 1
            preorder = get_preorder(root_child)
            swapped_in_pass = False

            for u in preorder:
                # Consider internal edges (v, u) where u is internal and v = parent[u] != 0
                lu = int(left[u])
                if lu < 0:
                    continue
                v = int(parent[u])
                if v == 0:
                    continue

                ru = int(right[u])
                c = int(right[v]) if left[v] == u else int(left[v])

                # 4 subtrees around edge (u, v): (A=lu, B=ru) | (C=c, D=T_up(v))
                d_AB = A_down[lu, ru]
                d_CD = A_up[v, c]
                d_AC = A_down[lu, c]
                d_BC = A_down[ru, c]
                d_AD = A_up[v, lu]
                d_BD = A_up[v, ru]

                # Swap 1: (A, C) | (B, D)  -> swap B=ru with C=c
                delta1 = 0.25 * (d_AC + d_BD - d_AB - d_CD)
                # Swap 2: (A, D) | (B, C)  -> swap A=lu with C=c
                delta2 = 0.25 * (d_AD + d_BC - d_AB - d_CD)

                # Deterministic tie-breaking: prefer Swap 1 if delta1 <= delta2
                if delta1 < -nni_eps and delta1 <= delta2:
                    # Swap ru and c
                    right[u] = c
                    parent[c] = u
                    if left[v] == c:
                        left[v] = ru
                    else:
                        right[v] = ru
                    parent[ru] = v
                    do_update = True
                elif delta2 < -nni_eps:
                    # Swap lu and c
                    left[u] = c
                    parent[c] = u
                    if left[v] == c:
                        left[v] = lu
                    else:
                        right[v] = lu
                    parent[lu] = v
                    do_update = True
                else:
                    do_update = False

                if do_update:
                    swapped_in_pass = True
                    stats["nni_swaps"] += 1
                    # Update A_down along ancestor path from u up to root_child
                    curr = u
                    while curr != 0:
                        lc = int(left[curr])
                        rc = int(right[curr])
                        row = 0.5 * (A_down[lc, :m] + A_down[rc, :m])
                        A_down[curr, :m] = row
                        A_down[:m, curr] = row
                        A_down[curr, curr] = 0.0
                        curr = int(parent[curr])

                    # Refresh A_up top-down so subsequent edges in this pass see exact distances
                    cur_pre = get_preorder(root_child)
                    A_up[root_child, :m] = A_down[0, :m]
                    for p in cur_pre:
                        lp = int(left[p])
                        if lp >= 0:
                            rp = int(right[p])
                            A_up[lp, :m] = 0.5 * (A_up[p, :m] + A_down[rp, :m])
                            A_up[rp, :m] = 0.5 * (A_up[p, :m] + A_down[lp, :m])

            stats["nni_passes"] = pass_num
            if not swapped_in_pass:
                stats["nni_converged"] = True
                break

    # -----------------------------------------------------------------
    # PHASE 3: Balanced ME Branch Lengths (Desper & Gascuel 2002, Eq. 8)
    # -----------------------------------------------------------------
    # Ensure exact A_down and A_up before branch length computation
    preorder = get_preorder(root_child)
    slot_bl = np.zeros(m, dtype=np.float64)

    # Edge (0, root_child): pendant edge of leaf 0 with siblings left[root_child], right[root_child]
    l0_ch = int(left[root_child])
    r0_ch = int(right[root_child])
    len_leaf0 = 0.5 * (A_down[0, l0_ch] + A_down[0, r0_ch] - A_down[l0_ch, r0_ch])

    for u in preorder:
        if u == root_child:
            continue
        v = int(parent[u])
        c = int(right[v]) if left[v] == u else int(left[v])
        lu = int(left[u])
        if lu < 0:
            # Pendant edge (v, u): u is a leaf, siblings are c and T_up(v)
            slot_bl[u] = 0.5 * (A_down[u, c] + A_up[v, u] - A_up[v, c])
        else:
            # Internal edge (v, u): (A=lu, B=ru) | (C=c, D=T_up(v))
            ru = int(right[u])
            slot_bl[u] = (
                0.25 * (A_down[lu, c] + A_up[v, lu] + A_down[ru, c] + A_up[v, ru])
                - 0.5 * (A_down[lu, ru] + A_up[v, c])
            )

    # -----------------------------------------------------------------
    # Convert to canonical TreeStruct (leaves 0..n-1, internals n..2n-3,
    # unrooted trifurcating root at root_child with children [leaf 0, l0_ch, r0_ch])
    # -----------------------------------------------------------------
    slot_to_out = np.full(m, -1, dtype=np.int32)
    next_int_out = n
    for s in range(m):
        tax = int(slot_to_taxon[s])
        if tax >= 0:
            slot_to_out[s] = tax
        else:
            slot_to_out[s] = next_int_out
            next_int_out += 1

    out_root = int(slot_to_out[root_child])
    out_parent = np.full(total_nodes, -1, dtype=np.int32)
    out_bl = np.zeros(total_nodes, dtype=np.float64)
    out_children: List[List[int]] = [[] for _ in range(total_nodes)]

    # Attach leaf 0, l0_ch, r0_ch as trifurcation at out_root
    out_l0 = int(slot_to_out[l0_ch])
    out_r0 = int(slot_to_out[r0_ch])
    out_children[out_root] = [0, out_l0, out_r0]
    out_parent[0] = out_root
    out_bl[0] = len_leaf0
    out_parent[out_l0] = out_root
    out_bl[out_l0] = slot_bl[l0_ch]
    out_parent[out_r0] = out_root
    out_bl[out_r0] = slot_bl[r0_ch]

    for s in preorder:
        if s == root_child:
            continue
        ls = int(left[s])
        if ls >= 0:
            rs = int(right[s])
            ou = int(slot_to_out[s])
            ol = int(slot_to_out[ls])
            or_ = int(slot_to_out[rs])
            out_children[ou] = [ol, or_]
            out_parent[ol] = ou
            out_parent[or_] = ou
            out_bl[ol] = slot_bl[ls]
            out_bl[or_] = slot_bl[rs]

    tree = TreeStruct(
        tip_names=list(taxa),
        parent=out_parent,
        children=out_children,
        branch_lengths=out_bl,
        root=out_root,
    )
    return (tree, stats) if return_stats else tree


# =====================================================================
# SHARED BALANCED-ME TREE LENGTH & ROBINSON-FOULDS UTILITIES
# =====================================================================

def bme_tree_length(tree: TreeStruct, taxa: List[str], dm: np.ndarray) -> float:
    """
    Computes Pauplin's (2000) Balanced Minimum Evolution tree length:
        L(T, D) = sum_{i < j} 2^{1 - p_{ij}(T)} * D[i, j]
    where p_{ij}(T) is the number of edges on the path between tips i and j
    in the unrooted binary tree T.
    """
    n = tree.n_tips
    if n <= 1:
        return 0.0
    if n == 2:
        tmap = {name: i for i, name in enumerate(taxa)}
        return float(dm[tmap[tree.tip_names[0]], tmap[tree.tip_names[1]]])

    # Build undirected adjacency list (suppressing any degree-2 root)
    adj: List[List[int]] = [[] for _ in range(tree.n_nodes)]
    for u in range(tree.n_nodes):
        for ch in tree.children[u]:
            adj[u].append(ch)
            adj[ch].append(u)

    # Suppress degree-2 root if present (convert rooted binary to unrooted)
    if len(adj[tree.root]) == 2:
        a, b = adj[tree.root]
        adj[a] = [x for x in adj[a] if x != tree.root] + [b]
        adj[b] = [x for x in adj[b] if x != tree.root] + [a]
        adj[tree.root] = []

    tmap = {name: i for i, name in enumerate(taxa)}
    tip_dm_idx = np.array([tmap[name] for name in tree.tip_names], dtype=np.int32)
    dm_reordered = dm[np.ix_(tip_dm_idx, tip_dm_idx)]

    total_len = 0.0
    # BFS from each tip i to compute edge counts p_{ij} to all j > i
    for i in range(n - 1):
        dist_edges = np.full(tree.n_nodes, -1, dtype=np.int32)
        dist_edges[i] = 0
        queue = [i]
        head = 0
        while head < len(queue):
            u = queue[head]
            head += 1
            du = dist_edges[u] + 1
            for nb in adj[u]:
                if dist_edges[nb] < 0:
                    dist_edges[nb] = du
                    queue.append(nb)
        p_ij = dist_edges[i + 1 : n].astype(np.float64)
        weights = np.exp2(1.0 - p_ij)
        total_len += float(np.dot(weights, dm_reordered[i, i + 1 : n]))

    return total_len


def robinson_foulds(
    tree1: TreeStruct, tree2: TreeStruct
) -> Tuple[float, float, int]:
    """
    Computes unrooted Robinson-Foulds distance between two TreeStructs,
    automatically restricting both trees to their shared tip set.

    Returns
    -------
    (raw_rf, normalized_rf, n_dropped_tips)
      - raw_rf: symmetric difference size |S1 Delta S2|
      - normalized_rf: raw_rf / (2 * (|shared| - 3)) in [0, 1] (0.0 if |shared| < 4)
      - n_dropped_tips: total tips not shared across the two trees
    """
    set1 = set(tree1.tip_names)
    set2 = set(tree2.tip_names)
    shared = sorted(set1 & set2)
    if not shared:
        raise ValueError("Trees have no shared tips; cannot compute Robinson-Foulds distance.")
    n_dropped = len(set1 - set2) + len(set2 - set1)

    n_shared = len(shared)
    if n_shared < 4:
        return 0.0, 0.0, n_dropped

    # Build bitmask maps over the union, then project splits onto shared_mask
    all_taxa = sorted(set1 | set2)
    taxon_to_bit = {name: (1 << i) for i, name in enumerate(all_taxa)}
    shared_mask = 0
    for name in shared:
        shared_mask |= taxon_to_bit[name]

    def _restricted_splits(tr: TreeStruct) -> set:
        _, nt = get_nontrivial_canonical_splits(tr, taxon_to_bit)
        out = set()
        for s in nt:
            proj = s & shared_mask
            c = proj.bit_count()
            if 2 <= c <= n_shared - 2:
                comp = shared_mask ^ proj
                out.add(proj if proj < comp else comp)
        return out

    s1 = _restricted_splits(tree1)
    s2 = _restricted_splits(tree2)
    raw_rf = float(len(s1 ^ s2))
    max_rf = float(2 * (n_shared - 3))
    norm_rf = raw_rf / max_rf if max_rf > 0 else 0.0
    return raw_rf, norm_rf, n_dropped


def validate_tree_tips(tree: TreeStruct, expected_taxa: List[str]) -> None:
    """
    Validates that `tree.tip_names` matches `expected_taxa` exactly (no missing,
    extra, or duplicate tips). Raises InvalidOutputError on mismatch.
    """
    expected_set = set(expected_taxa)
    actual_list = tree.tip_names
    actual_set = set(actual_list)
    if len(actual_list) != len(actual_set):
        raise InvalidOutputError(
            f"Tree contains duplicate tips ({len(actual_list)} total, {len(actual_set)} unique)."
        )
    if actual_set != expected_set:
        missing = len(expected_set - actual_set)
        extra = len(actual_set - expected_set)
        raise InvalidOutputError(
            f"Tree tip set mismatch: expected {len(expected_set)} tips, got {len(actual_set)} "
            f"(missing={missing}, extra={extra})."
        )
