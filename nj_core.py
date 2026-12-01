"""
Shared pure Python + NumPy Neighbor-Joining and NJMerge core.

Implements:
  - TreeStruct: lightweight in-memory tree representation with iterative
    Newick serialization/parsing (no recursion limit issues on deep/ladder trees).
  - neighbor_joining_core(taxa, D, constraints=None) -> TreeStruct:
      * Unconstrained (constraints=None): vectorized Saitou-Nei (1987) NJ with
        contiguous row-swap shrinking and deterministic lowest-index tie-breaking.
      * Constrained (constraints=[TreeStruct, ...]): NJMerge algorithm from
        Molloy & Warnow (2019), "Statistically consistent divide-and-conquer
        pipelines for phylogeny estimation using NJMerge", Algorithms for
        Molecular Biology 14:14, following the reference implementation at
        github.com/ekmolloy/njmerge (BSD 3-Clause License; re-implemented in
        pure Python + NumPy with bitmask bipartition compatibility checks).
"""

from dataclasses import dataclass
from typing import Dict, FrozenSet, List, Optional, Set, Tuple

import numpy as np


class NJMergeFailure(Exception):
    """Raised when NJMerge cannot find a valid siblinghood compatible with constraints."""

    def __init__(self, message: str, diagnostics: Optional[Dict[str, int]] = None):
        super().__init__(message)
        self.diagnostics: Dict[str, int] = dict(diagnostics or {})


class InvalidOutputError(Exception):
    """Raised when a reconstructed or merged tree fails structural/tip-set validation."""


@dataclass
class TreeStruct:
    """
    Lightweight in-memory representation of a phylogenetic tree.

    Nodes are indexed 0 .. num_nodes - 1:
      - 0 .. len(tip_names) - 1 are leaves matching `tip_names`.
      - len(tip_names) .. num_nodes - 1 are internal nodes.
      - `root` is the index of the root node (trifurcating for unrooted binary trees with n >= 3).
    """

    tip_names: List[str]
    parent: np.ndarray          # int32 (num_nodes,), -1 for root
    children: List[List[int]]   # child node indices for each node
    branch_lengths: np.ndarray  # float64 (num_nodes,), edge length to parent
    root: int

    @property
    def n_tips(self) -> int:
        return len(self.tip_names)

    @property
    def n_nodes(self) -> int:
        return len(self.children)


# =====================================================================
# ITERATIVE NEWICK SERIALIZATION & PARSING (NO RECURSION LIMITS)
# =====================================================================

def _format_length(val: float) -> str:
    if val == 0.0:
        return "0.0"
    return f"{val:.12g}"


def to_newick(tree: TreeStruct) -> str:
    """
    Serializes a TreeStruct to a standard Newick string using an explicit stack
    so deeply nested ladder trees (e.g., 4000+ taxa) never hit Python's
    recursion limit.
    """
    n_tips = tree.n_tips
    if n_tips == 0:
        raise ValueError("Cannot serialize an empty tree.")
    if n_tips == 1 and len(tree.children[tree.root]) == 0:
        return f"({tree.tip_names[0]}:0.0);"

    # Post-order iterative traversal
    parts: Dict[int, str] = {}
    stack: List[Tuple[int, bool]] = [(tree.root, False)]

    while stack:
        node, visited = stack.pop()
        kids = tree.children[node]
        if not kids:
            # Leaf node
            name = tree.tip_names[node] if node < n_tips else ""
            if node == tree.root:
                parts[node] = name
            else:
                parts[node] = f"{name}:{_format_length(float(tree.branch_lengths[node]))}"
        elif not visited:
            stack.append((node, True))
            for ch in reversed(kids):
                stack.append((ch, False))
        else:
            inner = "(" + ",".join(parts[ch] for ch in kids) + ")"
            if node == tree.root:
                parts[node] = inner
            else:
                parts[node] = f"{inner}:{_format_length(float(tree.branch_lengths[node]))}"

    return parts[tree.root] + ";"


def _tokenize_newick(newick: str) -> List[str]:
    """Tokenizes a Newick string into structural symbols and labels."""
    s = newick.strip()
    if s.endswith(";"):
        s = s[:-1]
    tokens: List[str] = []
    i = 0
    n = len(s)
    while i < n:
        ch = s[i]
        if ch in " \t\r\n":
            i += 1
            continue
        if ch in "(),:":
            tokens.append(ch)
            i += 1
        elif ch in ("'", '"'):
            quote = ch
            i += 1
            start = i
            while i < n and s[i] != quote:
                i += 1
            tokens.append(s[start:i])
            if i < n:
                i += 1
        else:
            start = i
            while i < n and s[i] not in "(),: \t\r\n;":
                i += 1
            tokens.append(s[start:i])
    return tokens


def from_newick(newick: str) -> TreeStruct:
    """
    Parses a Newick string into a TreeStruct using an iterative parser.
    Suppresses a unary root (e.g., `(A:0.0);`) or preserves standard binary/
    trifurcating roots cleanly.
    """
    tokens = _tokenize_newick(newick)
    if not tokens:
        raise ValueError("Empty Newick string.")

    # Temporary node storage before re-indexing leaves to 0..n_tips-1
    tmp_parent: List[int] = [-1]
    tmp_children: List[List[int]] = [[]]
    tmp_label: List[str] = [""]
    tmp_length: List[float] = [0.0]

    def new_node(parent_idx: int) -> int:
        idx = len(tmp_parent)
        tmp_parent.append(parent_idx)
        tmp_children.append([])
        tmp_label.append("")
        tmp_length.append(0.0)
        if parent_idx >= 0:
            tmp_children[parent_idx].append(idx)
        return idx

    curr = 0
    i = 0
    n_tok = len(tokens)
    while i < n_tok:
        tok = tokens[i]
        if tok == "(":
            curr = new_node(curr)
            i += 1
        elif tok == ",":
            parent_idx = tmp_parent[curr]
            if parent_idx < 0:
                raise ValueError(f"Malformed Newick: unexpected ',' at token {i}")
            curr = new_node(parent_idx)
            i += 1
        elif tok == ")":
            curr = tmp_parent[curr]
            if curr < 0:
                raise ValueError(f"Malformed Newick: unmatched ')' at token {i}")
            i += 1
        elif tok == ":":
            i += 1
            if i >= n_tok:
                raise ValueError("Malformed Newick: trailing ':' without branch length.")
            tmp_length[curr] = float(tokens[i])
            i += 1
        else:
            tmp_label[curr] = tok
            i += 1

    # Collapse a single-child root if present (e.g. "(A:0.0);" -> leaf A or rooted wrapper)
    root_tmp = 0
    while len(tmp_children[root_tmp]) == 1:
        only_child = tmp_children[root_tmp][0]
        tmp_parent[only_child] = -1
        tmp_length[only_child] = 0.0
        root_tmp = only_child

    # Collect reachable nodes and assign leaves 0..n_tips-1, internals n_tips..
    reachable: List[int] = []
    stack = [root_tmp]
    while stack:
        u = stack.pop()
        reachable.append(u)
        for ch in tmp_children[u]:
            stack.append(ch)

    leaves_tmp = [u for u in reachable if len(tmp_children[u]) == 0]
    internals_tmp = [u for u in reachable if len(tmp_children[u]) > 0]

    # Preserve left-to-right Newick leaf order
    leaf_order: List[int] = []
    stack = [root_tmp]
    while stack:
        u = stack.pop()
        kids = tmp_children[u]
        if not kids:
            leaf_order.append(u)
        else:
            for ch in reversed(kids):
                stack.append(ch)

    old_to_new: Dict[int, int] = {}
    tip_names: List[str] = []
    for new_i, old_u in enumerate(leaf_order):
        old_to_new[old_u] = new_i
        tip_names.append(tmp_label[old_u])

    offset = len(leaf_order)
    for idx_i, old_u in enumerate(internals_tmp):
        old_to_new[old_u] = offset + idx_i

    total = offset + len(internals_tmp)
    parent_arr = np.full(total, -1, dtype=np.int32)
    bl_arr = np.zeros(total, dtype=np.float64)
    children_list: List[List[int]] = [[] for _ in range(total)]

    for old_u, new_u in old_to_new.items():
        if old_u != root_tmp:
            parent_arr[new_u] = old_to_new[tmp_parent[old_u]]
            bl_arr[new_u] = tmp_length[old_u]
        children_list[new_u] = [old_to_new[ch] for ch in tmp_children[old_u]]

    new_root = old_to_new[root_tmp]
    return TreeStruct(
        tip_names=tip_names,
        parent=parent_arr,
        children=children_list,
        branch_lengths=bl_arr,
        root=new_root,
    )


def extract_unrooted_splits(
    tree: TreeStruct, taxon_to_bit: Dict[str, int]
) -> Tuple[int, Set[int]]:
    """
    Extracts the leaf-set bitmask and ALL oriented bipartition bitmasks
    (both sides S and L ^ S for every edge, plus L itself) of an unrooted tree.

    Any rooted binary tree (degree-2 root) has its two root-incident edges
    representing the exact same unrooted split, so taking the set of all edge
    bitmasks automatically canonicalizes rooted and unrooted binary trees.
    """
    n_tips = tree.n_tips
    # Post-order iterative computation of leaf bitmask under each node
    sub_mask: Dict[int, int] = {}
    stack: List[Tuple[int, bool]] = [(tree.root , False)]
    while stack:
        u, visited = stack.pop()
        kids = tree.children[u]
        if not kids:
            name = tree.tip_names[u]
            if name not in taxon_to_bit:
                raise ValueError(f"Constraint tree contains unknown taxon: '{name}'")
            sub_mask[u] = taxon_to_bit[name]
        elif not visited:
            stack.append((u, True))
            for ch in kids:
                stack.append((ch, False))
        else:
            m = 0
            for ch in kids:
                m |= sub_mask[ch]
            sub_mask[u] = m

    full_mask = sub_mask[tree.root]
    clades: Set[int] = {full_mask}
    for u, m in sub_mask.items():
        if u == tree.root:
            continue
        if m != 0 and m != full_mask:
            clades.add(m)
            clades.add(full_mask ^ m)
    return full_mask, clades


def get_nontrivial_canonical_splits(
    tree: TreeStruct, taxon_to_bit: Dict[str, int]
) -> Tuple[int, Set[int]]:
    """
    Returns (full_leaf_mask, set_of_canonical_nontrivial_splits) for an unrooted tree.
    A split S is non-trivial if 2 <= popcount(S) <= popcount(full_mask) - 2,
    and canonicalized as min(S, full_mask ^ S).
    """
    full_mask, all_clades = extract_unrooted_splits(tree, taxon_to_bit)
    n = full_mask.bit_count()
    nontrivial: Set[int] = set()
    if n >= 4:
        for m in all_clades:
            c = m.bit_count()
            if 2 <= c <= n - 2:
                comp = full_mask ^ m
                nontrivial.add(m if m < comp else comp)
    return full_mask, nontrivial


# =====================================================================
# NJMERGE CONSTRAINT TRACKER (MOLLOY & WARNOW 2019)
# =====================================================================

_EMPTY_FROZENSET: FrozenSet[int] = frozenset()
_NEXT_TREE_STATE_ID = 0


class _ConstraintTreeState:
    """
    Bitmask representation of one working constraint tree in NJMerge.

    Stores:
      - `tid`: unique monotonic identifier for immutable cache keying.
      - `leaf_mask`: bitmask of all taxa currently in this constraint tree.
      - `nontrivial`: set of canonical non-trivial bipartitions (min(S, L^S),
        2 <= |S| <= |L|-2).
      - `clades`: set of all valid monophyletic splits (both orientations of
        every trivial & non-trivial split, plus `leaf_mask`).
    """

    __slots__ = ("tid", "leaf_mask", "nontrivial", "clades")

    def __init__(self, leaf_mask: int, nontrivial: Set[int]):
        global _NEXT_TREE_STATE_ID
        _NEXT_TREE_STATE_ID += 1
        self.tid = _NEXT_TREE_STATE_ID
        self.leaf_mask = leaf_mask
        self.nontrivial = nontrivial
        self.clades = self._build_clades(leaf_mask, nontrivial)

    @staticmethod
    def _build_clades(leaf_mask: int, nontrivial: Set[int]) -> Set[int]:
        clades: Set[int] = {leaf_mask}
        # Trivial leaf splits (singletons and their complements)
        rem = leaf_mask
        while rem:
            lsb = rem & -rem
            clades.add(lsb)
            comp = leaf_mask ^ lsb
            if comp:
                clades.add(comp)
            rem ^= lsb
        # Non-trivial splits (both orientations)
        for s in nontrivial:
            clades.add(s)
            clades.add(leaf_mask ^ s)
        return clades

    def contains_clade(self, mask: int) -> bool:
        return mask in self.clades

    def attach_clade(
        self,
        anchor_mask: int,
        attached_mask: int,
        anchor_internal_splits: Set[int],
        attached_internal_splits: Set[int],
    ) -> "_ConstraintTreeState":
        """
        Attaches disjoint subtree `attached_mask` (with its proper internal
        clade splits `attached_internal_splits`) as sibling to `anchor_mask`
        in this tree, returning the updated _ConstraintTreeState.

        Follows join_nodes / join_nodes_in_both_trees from Molloy & Warnow (2019):
        - If anchor_mask == leaf_mask: builds the unrooted tree (nodeA, nodeB)
          from the rooted internal clades of both active nodes.
        - Otherwise (X = leaf_mask ^ anchor_mask != 0): re-roots at the edge
          separating anchor_mask from X and attaches attached_mask at that edge,
          producing unrooted tree (anchor_mask, attached_mask, X).
        """
        old_L = self.leaf_mask
        new_L = old_L | attached_mask
        new_n = new_L.bit_count()
        new_nt: Set[int] = set()

        def _add_split(p: int) -> None:
            c = p.bit_count()
            if 2 <= c <= new_n - 2:
                comp = new_L ^ p
                new_nt.add(p if p < comp else comp)

        if anchor_mask == old_L:
            # Join entire tree (rooted as nodeA) with nodeB: ((nodeA), (nodeB))
            for sub_s in anchor_internal_splits:
                _add_split(sub_s)
            for sub_s in attached_internal_splits:
                _add_split(sub_s)
            _add_split(anchor_mask)
        else:
            rest_X = old_L ^ anchor_mask
            # 1. Existing non-trivial splits strictly inside anchor_mask or strictly inside rest_X
            for s in self.nontrivial:
                if s == anchor_mask or s == rest_X:
                    continue
                if (s & anchor_mask) == s or (s & rest_X) == s:
                    _add_split(s)
                else:
                    # Compatible with A|X and not contained in A or X => old_L ^ s is contained in A or X
                    _add_split(old_L ^ s)

            # 2. The three hub splits incident to (anchor_mask, attached_mask, rest_X)
            _add_split(anchor_mask)
            _add_split(rest_X)
            _add_split(attached_mask)

            # 3. All proper internal clades already formed inside attached_mask
            for sub_s in attached_internal_splits:
                _add_split(sub_s)

        return _ConstraintTreeState(new_L, new_nt)

    def attachment_signature(
        self, anchor_mask: int, shared_mask: int
    ) -> FrozenSet[int]:
        """
        Computes the unique attachment signature of proper clade `anchor_mask`
        relative to `shared_mask` (subset of `leaf_mask` disjoint from
        `anchor_mask`, with |shared_mask| >= 3).

        Mathematical equivalence to Molloy & Warnow (2019) Cases 6 & 8:
        Given compatible trees Ti and Tj sharing S = L_i & L_j with |S| >= 3,
        attaching B next to A in Ti and A next to B in Tj yields compatible
        restrictions on S U A U B if and only if A in Ti|_{S U A} and B in
        Tj|_{S U B} attach to the exact same edge of the shared tree Ti|_S = Tj|_S,
        which holds iff `Ti.attachment_signature(A, S) == Tj.attachment_signature(B, S)`.
        Because this depends only on (Ti, A, S) and not on B, it is cached across
        all O(m^2) candidate pairs in an iteration (reducing O(m^2 * N) to O(m * N)).
        """
        k_s = shared_mask.bit_count()
        if k_s < 3:
            return _EMPTY_FROZENSET
        out: List[int] = []
        for s in self.nontrivial:
            sa = s & anchor_mask
            if sa == 0:
                p = s & shared_mask
            elif sa == anchor_mask:
                p = shared_mask ^ (s & shared_mask)
            else:
                continue
            c = p.bit_count()
            if 2 <= c <= k_s - 1:
                out.append(p)
        return frozenset(out)


class _NJMergeConstraints:
    """
    Maintains active constraint trees and per-active-node internal clade splits
    during neighbor_joining_core, implementing the exact compatibility test and
    tree updates of Molloy & Warnow (2019).
    """

    def __init__(
        self,
        n_tips: int,
        taxon_to_bit: Dict[str, int],
        constraint_trees: List[TreeStruct],
    ):
        self.full_mask = (1 << n_tips) - 1
        self.trees: List[_ConstraintTreeState] = []
        seen_leaves = 0

        for idx, ct in enumerate(constraint_trees):
            l_mask, nt = get_nontrivial_canonical_splits(ct, taxon_to_bit)
            if l_mask == 0:
                raise ValueError(f"Constraint tree {idx} has no leaves.")
            if (seen_leaves & l_mask) != 0:
                raise ValueError("Constraint trees must be on pairwise disjoint leaf sets.")
            seen_leaves |= l_mask
            self.trees.append(_ConstraintTreeState(l_mask, nt))

        if seen_leaves != self.full_mask:
            missing = (self.full_mask ^ seen_leaves).bit_count()
            raise ValueError(
                f"Constraint trees do not cover the exact taxon set (missing {missing} taxa)."
            )

        # For each active node (keyed by its clade bitmask), store the set of
        # proper internal clade bitmasks (2 <= |S| < |clade|) built so far
        self.node_internal_splits: Dict[int, Set[int]] = {
            (1 << i): set() for i in range(n_tips)
        }
        # Cache of (tree.tid, other_tree.tid, anchor_mask) -> attachment_signature
        self._sig_cache: Dict[Tuple[int, int, int], FrozenSet[int]] = {}

        # Diagnostic counters (Part 4.3 / 9.1)
        self.proposals_examined: int = 0
        self.rule1_rejections: int = 0
        self.rule2_rejections: int = 0
        self.compat_checks: int = 0

    def get_diagnostics(self) -> Dict[str, int]:
        return {
            "njmerge_proposals_examined": self.proposals_examined,
            "njmerge_rule1_rejections": self.rule1_rejections,
            "njmerge_rule2_rejections": self.rule2_rejections,
            "njmerge_compat_checks": self.compat_checks,
        }

    def _get_sig(
        self,
        tree: _ConstraintTreeState,
        other_tid: int,
        anchor_mask: int,
        shared_mask: int,
    ) -> FrozenSet[int]:
        key = (tree.tid, other_tid, anchor_mask)
        sig = self._sig_cache.get(key)
        if sig is None:
            sig = tree.attachment_signature(anchor_mask, shared_mask)
            self._sig_cache[key] = sig
        return sig

    def is_valid_join(self, mask_a: int, mask_b: int) -> bool:
        """
        Tests whether joining active clades `mask_a` and `mask_b` violates any
        constraint tree or pairwise compatibility between constraint trees
        (Cases 1-9 of Molloy & Warnow 2019, Algorithm 1 / test_join).
        """
        self.proposals_examined += 1
        mask_ab = mask_a | mask_b
        trees = self.trees
        m_trees = len(trees)

        # Fast path for single full constraint tree (e.g. k=1 or all subsets merged)
        if m_trees == 1:
            if mask_ab in trees[0].clades:
                return True
            self.rule1_rejections += 1
            return False

        in_a = [mask_a in t.clades for t in trees]
        in_b = [mask_b in t.clades for t in trees]

        # Rule 1: check every single constraint tree that contains BOTH A and B:
        # A and B must be siblings in that tree (Cases 1, 2, 3, 4, 5, 7, 9).
        for i in range(m_trees):
            if in_a[i] and in_b[i]:
                if mask_ab not in trees[i].clades:
                    self.rule1_rejections += 1
                    return False

        # Rule 2: check pairwise compatibility for Cases 6 & 8:
        # Tree i contains A only (not B), Tree j contains B only (not A)
        for i in range(m_trees):
            ai, bi = in_a[i], in_b[i]
            if not (ai ^ bi):
                continue
            ti = trees[i]
            li = ti.leaf_mask
            for j in range(i + 1, m_trees):
                aj, bj = in_a[j], in_b[j]
                if not (aj ^ bj):
                    continue
                tj = trees[j]
                lj = tj.leaf_mask
                if ai and bj:
                    # Case 6: A in Ti only, B in Tj only
                    if mask_a == li or mask_b == lj:
                        continue
                    shared = li & lj
                    if shared.bit_count() < 3:
                        continue
                    self.compat_checks += 1
                    sig_i = self._get_sig(ti, tj.tid, mask_a, shared)
                    sig_j = self._get_sig(tj, ti.tid, mask_b, shared)
                    if sig_i != sig_j:
                        self.rule2_rejections += 1
                        return False
                elif bi and aj:
                    # Case 8: B in Ti only, A in Tj only
                    if mask_b == li or mask_a == lj:
                        continue
                    shared = li & lj
                    if shared.bit_count() < 3:
                        continue
                    self.compat_checks += 1
                    sig_i = self._get_sig(ti, tj.tid, mask_b, shared)
                    sig_j = self._get_sig(tj, ti.tid, mask_a, shared)
                    if sig_i != sig_j:
                        self.rule2_rejections += 1
                        return False

        return True

    def commit_join(self, mask_a: int, mask_b: int) -> None:
        """
        Updates working constraint trees after accepting sibling pair (mask_a, mask_b),
        and removes any duplicate or subsumed constraint trees.
        """
        if len(self.trees) == 1 and self.trees[0].leaf_mask == self.full_mask:
            # Single complete constraint tree never needs further edits
            return

        mask_ab = mask_a | mask_b
        splits_a = self.node_internal_splits[mask_a]
        splits_b = self.node_internal_splits[mask_b]

        # Record proper internal splits for the newly formed clade A U B
        new_internal = set(splits_a) | set(splits_b)
        if mask_a.bit_count() >= 2:
            new_internal.add(mask_a)
        if mask_b.bit_count() >= 2:
            new_internal.add(mask_b)
        self.node_internal_splits[mask_ab] = new_internal

        edited = False
        stale_tids: Set[int] = set()
        for idx, t in enumerate(self.trees):
            has_a = mask_a in t.clades
            has_b = mask_b in t.clades
            if has_a and not has_b:
                stale_tids.add(t.tid)
                self.trees[idx] = t.attach_clade(mask_a, mask_b, splits_a, splits_b)
                edited = True
            elif has_b and not has_a:
                stale_tids.add(t.tid)
                self.trees[idx] = t.attach_clade(mask_b, mask_a, splits_b, splits_a)
                edited = True

        if edited and self._sig_cache:
            # Drop cache entries referencing replaced tree states to bound memory
            self._sig_cache = {
                k: v
                for k, v in self._sig_cache.items()
                if k[0] not in stale_tids and k[1] not in stale_tids
            }

        # Prune duplicate or subsumed constraint trees (lines 785-811 of njmerge.py)
        if edited and len(self.trees) > 1:
            keep: List[_ConstraintTreeState] = []
            for i, ti in enumerate(self.trees):
                li = ti.leaf_mask
                subsumed = False
                for j, tj in enumerate(self.trees):
                    if i == j:
                        continue
                    lj = tj.leaf_mask
                    if li == lj:
                        if j < i:
                            subsumed = True
                            break
                    elif (li & lj) == li:
                        # li is a strict subset of lj
                        subsumed = True
                        break
                if not subsumed:
                    keep.append(ti)
            self.trees = keep


# =====================================================================
# SHARED VECTORIZED NEIGHBOR-JOINING CORE (UNCONSTRAINED NJ & NJMERGE)
# =====================================================================

NJ_TIE_REL_TOL = 1e-12


def _stable_pair_key(ka: int, kb: int) -> Tuple[int, int]:
    return (ka, kb) if ka < kb else (kb, ka)


def neighbor_joining_core(
    taxa: List[str],
    D: np.ndarray,
    constraints: Optional[List[TreeStruct]] = None,
    diagnostics: Optional[Dict[str, int]] = None,
) -> TreeStruct:
    """
    Shared vectorized Saitou-Nei (1987) Neighbor-Joining and NJMerge engine.

    Parameters
    ----------
    taxa : List[str]
        Ordered list of taxon names matching rows/columns of D.
    D : np.ndarray
        (N, N) symmetric float64 dissimilarity matrix.
    constraints : Optional[List[TreeStruct]]
        If None, performs plain unconstrained Saitou-Nei Neighbor-Joining.
        If provided, performs NJMerge (Molloy & Warnow, 2019) constrained to
        return an unrooted binary tree whose restriction to each disjoint subset
        matches its constraint tree. Raises NJMergeFailure if no valid sibling
        pair exists at any step.
    diagnostics : Optional[Dict[str, int]]
        Optional output dict populated with NJMerge diagnostic counts
        (proposals_examined, rule1_rejections, rule2_rejections, compat_checks).

    Tie-breaking rule (Parts 3.2 & 3.3: deterministic, order-invariant)
    -------------------------------------------------------------------
    Each leaf is assigned its stable global rank in `sorted(taxa)` (`0..n-1`),
    and each merged internal clade inherits `min(key_a, key_b)` — the minimum
    global taxon rank in its clade. Pairs with Q-value within relative tolerance
    `NJ_TIE_REL_TOL * max(1.0, abs(q_min))` (`1e-12`) are considered tied and
    broken by the smallest canonical pair `(min(key_i, key_j), max(key_i, key_j))`.
    Because keys depend only on taxon IDs and never on slot index or input row
    order, outputs are deterministic and invariant to both swap-with-last
    storage and input taxon permutations.

    Negative branch lengths are NOT clamped inside this builder (per A2).
    """
    n = len(taxa)
    if n == 0:
        raise ValueError("Cannot reconstruct tree from 0 taxa.")
    if D.shape != (n, n):
        raise ValueError(f"Distance matrix shape {D.shape} does not match {n} taxa.")

    # Explicit handling for n = 1, 2, 3
    if n == 1:
        if constraints is not None:
            tr = _NJMergeConstraints(1, {taxa[0]: 1}, constraints)
            if diagnostics is not None:
                diagnostics.update(tr.get_diagnostics())
        return TreeStruct(
            tip_names=list(taxa),
            parent=np.array([-1], dtype=np.int32),
            children=[[]],
            branch_lengths=np.array([0.0], dtype=np.float64),
            root=0,
        )

    if n == 2:
        if constraints is not None:
            tr = _NJMergeConstraints(2, {taxa[0]: 1, taxa[1]: 2}, constraints)
            if diagnostics is not None:
                diagnostics.update(tr.get_diagnostics())
        half_d = 0.5 * float(D[0, 1])
        return TreeStruct(
            tip_names=list(taxa),
            parent=np.array([2, 2, -1], dtype=np.int32),
            children=[[], [], [0, 1]],
            branch_lengths=np.array([half_d, half_d, 0.0], dtype=np.float64),
            root=2,
        )

    if n == 3:
        if constraints is not None:
            tr = _NJMergeConstraints(
                3, {taxa[0]: 1, taxa[1]: 2, taxa[2]: 4}, constraints
            )
            if diagnostics is not None:
                diagnostics.update(tr.get_diagnostics())
        d01 = float(D[0, 1])
        d02 = float(D[0, 2])
        d12 = float(D[1, 2])
        l0 = 0.5 * (d01 + d02 - d12)
        l1 = 0.5 * (d01 + d12 - d02)
        l2 = 0.5 * (d02 + d12 - d01)
        return TreeStruct(
            tip_names=list(taxa),
            parent=np.array([3, 3, 3, -1], dtype=np.int32),
            children=[[], [], [], [0, 1, 2]],
            branch_lengths=np.array([l0, l1, l2, 0.0], dtype=np.float64),
            root=3,
        )

    # Stable global ID rank per taxon (invariant to input taxon ordering & swap-with-last)
    sorted_ranks = {name: rank for rank, name in enumerate(sorted(taxa))}
    active_keys: List[int] = [sorted_ranks[name] for name in taxa]

    # Set up constraint tracker if NJMerge mode
    tracker: Optional[_NJMergeConstraints] = None
    active_masks: Optional[List[int]] = None
    if constraints is not None:
        taxon_to_bit = {name: (1 << idx) for idx, name in enumerate(taxa)}
        tracker = _NJMergeConstraints(n, taxon_to_bit, constraints)
        active_masks = [1 << idx for idx in range(n)]

    # Working contiguous distance matrix, row sums, and reusable contiguous Q buffer
    work_D = np.array(D, dtype=np.float64, copy=True)
    np.fill_diagonal(work_D, 0.0)
    row_sums = np.sum(work_D, axis=1)
    Q_flat = np.empty(n * n, dtype=np.float64)

    # Total nodes in an unrooted binary tree with trifurcating root: 2n - 2
    # Leaves: 0..n-1; internal joins: n..2n-4; final trifurcation root: 2n-3
    max_nodes = 2 * n - 2
    parent = np.full(max_nodes, -1, dtype=np.int32)
    branch_lengths = np.zeros(max_nodes, dtype=np.float64)
    children: List[List[int]] = [[] for _ in range(max_nodes)]

    # active_nodes[s] holds the TreeStruct node ID currently at contiguous slot s
    active_nodes = list(range(n))
    next_internal = n
    m = n

    while m > 3:
        Dm = work_D[:m, :m]
        rm = row_sums[:m]

        # Contiguous zero-allocation Q-matrix: Q[i, j] = (m - 2)*D[i, j] - r[i] - r[j]
        Q = Q_flat[: m * m].reshape(m, m)
        np.multiply(Dm, float(m - 2), out=Q)
        Q -= rm[:, None]
        Q -= rm[None, :]
        Q.flat[:: m + 1] = np.inf
        row_mins = Q.min(axis=1)

        if tracker is None:
            # Fast unconstrained path with 1e-12 relative tolerance & stable global-ID tie-breaking
            q_min = float(row_mins.min())
            tol = NJ_TIE_REL_TOL * max(1.0, abs(q_min))
            thr = q_min + tol
            cand_rows = np.nonzero(row_mins <= thr)[0]
            ri, cj_arr = np.nonzero(Q[cand_rows] <= thr)
            cand_i = cand_rows[ri]
            cand_j = cj_arr
            if cand_i.size == 2:
                # Unique off-diagonal minimum: symmetric (i, j) and (j, i); first has i < j
                best_i = int(cand_i[0])
                best_j = int(cand_j[0])
            else:
                best_i = -1
                best_j = -1
                best_pair_key = (n, n)
                for idx_c in range(cand_i.size):
                    ci = int(cand_i[idx_c])
                    cj = int(cand_j[idx_c])
                    if ci >= cj:
                        continue
                    pk = _stable_pair_key(active_keys[ci], active_keys[cj])
                    if pk < best_pair_key:
                        best_pair_key = pk
                        best_i, best_j = ci, cj
        else:
            # Constrained NJMerge path with same 1e-12 relative tolerance & stable global-ID tie-breaking
            assert active_masks is not None
            best_i = -1
            best_j = -1
            rejects = 0

            # Fast optimistic loop: inspect Q-minimum tie groups (up to 16 rejections),
            # updating only the 2 modified rows of row_mins in O(m) per rejection.
            while rejects < 16 and best_i < 0:
                q_min = float(row_mins.min())
                if not np.isfinite(q_min):
                    break
                tol = NJ_TIE_REL_TOL * max(1.0, abs(q_min))
                thr = q_min + tol
                cand_rows = np.nonzero(row_mins <= thr)[0]
                ri, cj_arr = np.nonzero(Q[cand_rows] <= thr)
                cand_i = cand_rows[ri]
                cand_j = cj_arr
                if cand_i.size == 2:
                    ci = int(cand_i[0])
                    cj = int(cand_j[0])
                    if tracker.is_valid_join(active_masks[ci], active_masks[cj]):
                        best_i, best_j = ci, cj
                        break
                    Q[ci, cj] = np.inf
                    Q[cj, ci] = np.inf
                    row_mins[ci] = float(Q[ci].min())
                    row_mins[cj] = float(Q[cj].min())
                    rejects += 1
                else:
                    tie_pairs = []
                    for idx_c in range(cand_i.size):
                        ci = int(cand_i[idx_c])
                        cj = int(cand_j[idx_c])
                        if ci < cj:
                            tie_pairs.append(
                                (_stable_pair_key(active_keys[ci], active_keys[cj]), ci, cj)
                            )
                    tie_pairs.sort()
                    dirty_rows = set()
                    for _, ci, cj in tie_pairs:
                        if tracker.is_valid_join(active_masks[ci], active_masks[cj]):
                            best_i, best_j = ci, cj
                            break
                        Q[ci, cj] = np.inf
                        Q[cj, ci] = np.inf
                        dirty_rows.add(ci)
                        dirty_rows.add(cj)
                        rejects += 1
                        if rejects >= 16:
                            break
                    if best_i < 0:
                        for dr in dirty_rows:
                            row_mins[dr] = float(Q[dr].min())

            if best_i < 0:
                # Deterministic sort over all remaining finite upper-triangle pairs,
                # resolving ties within 1e-12 relative tolerance by stable global-ID pair key
                iu, ju = np.triu_indices(m, k=1)
                q_vals = Q[iu, ju]
                finite_mask = np.isfinite(q_vals)
                if np.any(finite_mask):
                    iu_f = iu[finite_mask]
                    ju_f = ju[finite_mask]
                    qf = q_vals[finite_mask]
                    order = np.argsort(qf, kind="mergesort")
                    n_ord = order.size
                    pos = 0
                    while pos < n_ord and best_i < 0:
                        q0 = float(qf[order[pos]])
                        tol0 = NJ_TIE_REL_TOL * max(1.0, abs(q0))
                        end = pos + 1
                        while end < n_ord and float(qf[order[end]]) <= q0 + tol0:
                            end += 1
                        if end - pos == 1:
                            p_idx = int(order[pos])
                            ci, cj = int(iu_f[p_idx]), int(ju_f[p_idx])
                            if tracker.is_valid_join(active_masks[ci], active_masks[cj]):
                                best_i, best_j = ci, cj
                                break
                        else:
                            grp = []
                            for k_pos in range(pos, end):
                                p_idx = int(order[k_pos])
                                ci, cj = int(iu_f[p_idx]), int(ju_f[p_idx])
                                grp.append(
                                    (_stable_pair_key(active_keys[ci], active_keys[cj]), ci, cj)
                                )
                            grp.sort()
                            for _, ci, cj in grp:
                                if tracker.is_valid_join(active_masks[ci], active_masks[cj]):
                                    best_i, best_j = ci, cj
                                    break
                        pos = end

            if best_i < 0:
                diag_out = tracker.get_diagnostics()
                if diagnostics is not None:
                    diagnostics.update(diag_out)
                raise NJMergeFailure(
                    f"NJMerge failed with {m} active nodes remaining: "
                    f"no siblinghood proposal is compatible with the {len(tracker.trees)} "
                    f"remaining constraint tree(s).",
                    diagnostics=diag_out,
                )

            tracker.commit_join(active_masks[best_i], active_masks[best_j])

        # Compute Saitou-Nei branch lengths (no clamping per A2)
        d_ij = float(Dm[best_i, best_j])
        limb_i = 0.5 * d_ij + (float(rm[best_i]) - float(rm[best_j])) / (2.0 * (m - 2))
        limb_j = d_ij - limb_i

        # Record new internal node in TreeStruct
        u = next_internal
        next_internal += 1
        node_i = active_nodes[best_i]
        node_j = active_nodes[best_j]
        children[u] = [node_i, node_j]
        parent[node_i] = u
        parent[node_j] = u
        branch_lengths[node_i] = limb_i
        branch_lengths[node_j] = limb_j

        # Vectorized distance update for new node u against all slots 0..m-1
        d_new = 0.5 * (Dm[best_i, :] + Dm[best_j, :] - d_ij)
        d_new[best_i] = 0.0
        d_new[best_j] = 0.0

        # Update row sums incrementally in O(m)
        rm += d_new - Dm[:, best_i] - Dm[:, best_j]
        rm[best_i] = float(np.sum(d_new))

        # Write new node distances into slot best_i
        Dm[best_i, :] = d_new
        Dm[:, best_i] = d_new
        active_nodes[best_i] = u
        active_keys[best_i] = (
            active_keys[best_i]
            if active_keys[best_i] < active_keys[best_j]
            else active_keys[best_j]
        )
        if active_masks is not None:
            active_masks[best_i] = active_masks[best_i] | active_masks[best_j]

        # Swap slot best_j with last active slot (m - 1) to keep memory contiguous
        last = m - 1
        if best_j != last:
            Dm[best_j, :] = Dm[last, :]
            Dm[:, best_j] = Dm[:, last]
            Dm[best_j, best_j] = 0.0
            rm[best_j] = rm[last]
            active_nodes[best_j] = active_nodes[last]
            active_keys[best_j] = active_keys[last]
            if active_masks is not None:
                active_masks[best_j] = active_masks[last]

        m -= 1

    if tracker is not None and diagnostics is not None:
        diagnostics.update(tracker.get_diagnostics())

    # Join final 3 active nodes as an unrooted trifurcation at root
    d01 = float(work_D[0, 1])
    d02 = float(work_D[0, 2])
    d12 = float(work_D[1, 2])
    l0 = 0.5 * (d01 + d02 - d12)
    l1 = 0.5 * (d01 + d12 - d02)
    l2 = 0.5 * (d02 + d12 - d01)

    root_id = next_internal
    n0, n1, n2 = active_nodes[0], active_nodes[1], active_nodes[2]
    children[root_id] = [n0, n1, n2]
    parent[n0] = root_id
    parent[n1] = root_id
    parent[n2] = root_id
    branch_lengths[n0] = l0
    branch_lengths[n1] = l1
    branch_lengths[n2] = l2

    return TreeStruct(
        tip_names=list(taxa),
        parent=parent,
        children=children,
        branch_lengths=branch_lengths,
        root=root_id,
    )
