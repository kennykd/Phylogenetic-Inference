"""
General pure-Python unrooted phylogenetic tree representation and Newick parser
for Phase 4 evaluation (supports arbitrary polytomies, quoted labels, internal
node labels, missing or scientific-notation branch lengths, pruning, short
internal branch collapsing, binary topology checks, and Colless shape index).

Zero dependency on skbio or dendropy.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple

from core.nj_core import TreeStruct


@dataclass
class UnrootedTree:
    """
    General unrooted tree stored as a symmetric adjacency dict.
      - `adj[u][v]` is the edge length (`float` or `None` if omitted in Newick).
      - `leaf_labels` maps leaf node ID -> taxon string label.
      - `has_branch_lengths` is True iff at least one numeric branch length was present.
    """

    adj: Dict[int, Dict[int, Optional[float]]]
    leaf_labels: Dict[int, str]
    has_branch_lengths: bool

    @property
    def tip_names(self) -> Set[str]:
        return set(self.leaf_labels.values())

    @property
    def n_tips(self) -> int:
        return len(self.leaf_labels)


def _tokenize_general_newick(s: str) -> List[Tuple[str, str]]:
    """
    Tokenizes a Newick string supporting:
      - structural tokens: '(', ')', ',', ':', ';'
      - single-quoted labels (with '' escaped quotes)
      - NHX/Newick bracket comments [...] (skipped)
      - unquoted labels / numbers
    """
    tokens: List[Tuple[str, str]] = []
    i = 0
    n = len(s)
    while i < n:
        ch = s[i]
        if ch.isspace():
            i += 1
            continue
        if ch == "[":
            # Skip bracketed comment [...]
            depth = 1
            i += 1
            while i < n and depth > 0:
                if s[i] == "[":
                    depth += 1
                elif s[i] == "]":
                    depth -= 1
                i += 1
            continue
        if ch in "(),:;":
            tokens.append(("SYM", ch))
            i += 1
            continue
        if ch == "'":
            i += 1
            buf: List[str] = []
            while i < n:
                if s[i] == "'":
                    if i + 1 < n and s[i + 1] == "'":
                        buf.append("'")
                        i += 2
                    else:
                        i += 1
                        break
                else:
                    buf.append(s[i])
                    i += 1
            tokens.append(("LABEL", "".join(buf)))
            continue
        start = i
        while i < n and not s[i].isspace() and s[i] not in "(),:;[]":
            i += 1
        tokens.append(("TEXT", s[start:i]))
    return tokens


def _combine_lengths(a: Optional[float], b: Optional[float]) -> Optional[float]:
    if a is None or b is None:
        return None
    return float(a) + float(b)


def parse_newick_unrooted(newick_str: str) -> UnrootedTree:
    """
    Parses any valid Newick string (binary or polytomous, rooted or unrooted)
    into an `UnrootedTree` (suppressing degree-2 root/unary nodes while summing
    incident branch lengths).
    """
    tokens = _tokenize_general_newick(newick_str.strip())
    if not tokens:
        raise ValueError("Empty Newick string.")

    adj: Dict[int, Dict[int, Optional[float]]] = {}
    leaf_labels: Dict[int, str] = {}
    has_bl = False
    next_id = 0

    def _new_node() -> int:
        nonlocal next_id
        nid = next_id
        next_id += 1
        adj[nid] = {}
        return nid

    # Iterative stack-based parser to avoid recursion limits on deep ladder trees
    pos = 0
    n_tok = len(tokens)

    def _parse_optional_label_and_length(
        node_id: int, is_leaf: bool
    ) -> Optional[float]:
        nonlocal pos, has_bl
        # Optional label
        if pos < n_tok and tokens[pos][0] in ("LABEL", "TEXT"):
            lbl = tokens[pos][1]
            pos += 1
            if is_leaf:
                leaf_labels[node_id] = lbl
        # Optional :branch_length
        bl: Optional[float] = None
        if pos < n_tok and tokens[pos] == ("SYM", ":"):
            pos += 1
            if pos < n_tok and tokens[pos][0] in ("TEXT", "LABEL"):
                try:
                    bl = float(tokens[pos][1])
                    has_bl = True
                except ValueError:
                    bl = None
                pos += 1
        return bl

    # Stack holds frames: (parent_internal_node_id, children_list)
    root_id: Optional[int] = None
    if tokens[pos] == ("SYM", "("):
        root_id = _new_node()
        pos += 1
        stack: List[int] = [root_id]
        expect_child = True
        while stack:
            curr_parent = stack[-1]
            if expect_child:
                if pos < n_tok and tokens[pos] == ("SYM", "("):
                    child = _new_node()
                    pos += 1
                    stack.append(child)
                    expect_child = True
                else:
                    leaf = _new_node()
                    bl = _parse_optional_label_and_length(leaf, is_leaf=True)
                    if leaf not in leaf_labels:
                        raise ValueError(f"Unnamed leaf encountered near token {pos}.")
                    adj[curr_parent][leaf] = bl
                    adj[leaf][curr_parent] = bl
                    expect_child = False
            else:
                if pos < n_tok and tokens[pos] == ("SYM", ","):
                    pos += 1
                    expect_child = True
                elif pos < n_tok and tokens[pos] == ("SYM", ")"):
                    pos += 1
                    finished = stack.pop()
                    bl = _parse_optional_label_and_length(finished, is_leaf=False)
                    if stack:
                        par = stack[-1]
                        adj[par][finished] = bl
                        adj[finished][par] = bl
                    expect_child = False
                else:
                    raise ValueError(
                        f"Malformed Newick near token index {pos}: {tokens[pos] if pos < n_tok else 'EOF'}"
                    )
    else:
        # Single-leaf tree
        root_id = _new_node()
        _parse_optional_label_and_length(root_id, is_leaf=True)
        if root_id not in leaf_labels:
            raise ValueError("Invalid single-node Newick string.")

    # Suppress any degree-2 internal nodes (e.g. rooted bifurcation root or unary wrapper)
    _suppress_degree_2_and_prune_empty(adj, leaf_labels)
    return UnrootedTree(adj=adj, leaf_labels=leaf_labels, has_branch_lengths=has_bl)


def _suppress_degree_2_and_prune_empty(
    adj: Dict[int, Dict[int, Optional[float]]],
    leaf_labels: Dict[int, str],
) -> None:
    """In-place removes degree-1 non-leaf nodes and suppresses degree-2 non-leaf nodes."""
    changed = True
    while changed:
        changed = False
        for u in list(adj.keys()):
            if u not in adj or u in leaf_labels:
                continue
            deg = len(adj[u])
            if deg == 0:
                del adj[u]
                changed = True
            elif deg == 1:
                nb = next(iter(adj[u]))
                del adj[nb][u]
                del adj[u]
                changed = True
            elif deg == 2:
                nbs = list(adj[u].keys())
                a, b = nbs[0], nbs[1]
                # If only 2 nodes remain total (a and b are both leaves), keep edge directly between a and b
                w = _combine_lengths(adj[u][a], adj[u][b])
                del adj[a][u]
                del adj[b][u]
                del adj[u]
                adj[a][b] = w
                adj[b][a] = w
                changed = True


def prune_unrooted_tree(
    tree: UnrootedTree,
    keep_taxa: Set[str],
    tip_map: Optional[Dict[str, str]] = None,
) -> UnrootedTree:
    """
    Returns a pruned copy of `tree` restricted to `keep_taxa` (after optional
    `tip_map` renaming), suppressing degree-2 internal nodes while preserving
    summed edge lengths.
    """
    adj: Dict[int, Dict[int, Optional[float]]] = {
        u: dict(nbs) for u, nbs in tree.adj.items()
    }
    leaf_labels: Dict[int, str] = {}
    for u, lbl in tree.leaf_labels.items():
        mapped = tip_map.get(lbl, lbl) if tip_map is not None else lbl
        if mapped in keep_taxa:
            leaf_labels[u] = mapped
        else:
            # Remove unshared leaf immediately
            for nb in list(adj[u].keys()):
                del adj[nb][u]
            del adj[u]

    _suppress_degree_2_and_prune_empty(adj, leaf_labels)
    return UnrootedTree(
        adj=adj,
        leaf_labels=leaf_labels,
        has_branch_lengths=tree.has_branch_lengths,
    )


def collapse_short_internal_branches(
    tree: UnrootedTree,
    threshold: float = 1e-8,
) -> Tuple[UnrootedTree, int]:
    """
    Collapses all internal edges (both endpoints non-leaf) with numeric length
    <= `threshold` into polytomies. Only collapses edges with explicit numeric
    lengths (`length is not None`). Returns (new_tree, n_collapsed).
    """
    adj: Dict[int, Dict[int, Optional[float]]] = {
        u: dict(nbs) for u, nbs in tree.adj.items()
    }
    leaf_labels = dict(tree.leaf_labels)
    n_collapsed = 0

    if not tree.has_branch_lengths:
        return UnrootedTree(adj=adj, leaf_labels=leaf_labels, has_branch_lengths=False), 0

    changed = True
    while changed:
        changed = False
        # Deterministic scan order
        for u in sorted(adj.keys()):
            if u not in adj or u in leaf_labels:
                continue
            for v in sorted(adj[u].keys()):
                if v in leaf_labels or v <= u:
                    continue
                length = adj[u][v]
                if length is not None and length <= threshold:
                    # Contract edge (u, v): merge v into u
                    del adj[u][v]
                    del adj[v][u]
                    for w, w_len in list(adj[v].items()):
                        del adj[w][v]
                        adj[u][w] = w_len
                        adj[w][u] = w_len
                    del adj[v]
                    n_collapsed += 1
                    changed = True
                    break
            if changed:
                break

    return (
        UnrootedTree(
            adj=adj,
            leaf_labels=leaf_labels,
            has_branch_lengths=tree.has_branch_lengths,
        ),
        n_collapsed,
    )


def is_unrooted_binary(tree: TreeStruct) -> bool:
    """
    Checks whether a `TreeStruct` is a valid unrooted binary tree:
      - For n >= 3: every leaf has degree 1, every internal node has degree 3
        (after suppressing a degree-2 root if present).
      - Connected and acyclic (|E| == |V| - 1).
    """
    n_tips = tree.n_tips
    if n_tips <= 2:
        return True

    adj: Dict[int, Set[int]] = {u: set() for u in range(tree.n_nodes)}
    for u in range(tree.n_nodes):
        for ch in tree.children[u]:
            adj[u].add(ch)
            adj[ch].add(u)

    # Suppress degree-2 root if present
    if len(adj[tree.root]) == 2 and tree.root >= n_tips:
        a, b = list(adj[tree.root])
        adj[a].discard(tree.root)
        adj[b].discard(tree.root)
        adj[a].add(b)
        adj[b].add(a)
        del adj[tree.root]

    # Connectivity check
    start = 0
    visited: Set[int] = set()
    stack = [start]
    while stack:
        u = stack.pop()
        if u in visited:
            continue
        visited.add(u)
        for nb in adj[u]:
            if nb not in visited:
                stack.append(nb)
    if len(visited) != len(adj):
        return False

    edge_count = sum(len(nbs) for nbs in adj.values()) // 2
    if edge_count != len(adj) - 1:
        return False

    for u, nbs in adj.items():
        if u < n_tips:
            if len(nbs) != 1:
                return False
        else:
            if len(nbs) != 3:
                return False
    return True


def colless_index_from_newick(newick_str: str) -> Tuple[float, float]:
    """
    Computes the rooted Colless imbalance index (raw and normalized by
    (n-1)(n-2)/2 for binary trees; for polytomous nodes, sums pairwise
    |L_i - L_j| averaged over pairs or max-min — specifically for binary nodes
    |L_left - L_right|, and for multifurcating nodes uses standard binary
    resolution-free sum of |L_i - mean|; primarily defined for binary rooted
    trees, and normalized to [0, 1] where 1.0 = full caterpillar/ladder).

    Returns (raw_colless, normalized_colless).
    """
    tokens = _tokenize_general_newick(newick_str.strip())
    if not tokens or tokens[0] != ("SYM", "("):
        return 0.0, 0.0

    children: Dict[int, List[int]] = {}
    is_leaf: Dict[int, bool] = {}
    nid = 0

    def _mk(leaf: bool) -> int:
        nonlocal nid
        u = nid
        nid += 1
        children[u] = []
        is_leaf[u] = leaf
        return u

    root = _mk(False)
    pos = 1
    n_tok = len(tokens)
    stack = [root]
    expect_child = True

    def _skip_label_and_bl() -> None:
        nonlocal pos
        if pos < n_tok and tokens[pos][0] in ("LABEL", "TEXT"):
            pos += 1
        if pos < n_tok and tokens[pos] == ("SYM", ":"):
            pos += 1
            if pos < n_tok and tokens[pos][0] in ("TEXT", "LABEL"):
                pos += 1

    while stack:
        if expect_child:
            if pos < n_tok and tokens[pos] == ("SYM", "("):
                ch = _mk(False)
                children[stack[-1]].append(ch)
                pos += 1
                stack.append(ch)
                expect_child = True
            else:
                lf = _mk(True)
                children[stack[-1]].append(lf)
                _skip_label_and_bl()
                expect_child = False
        else:
            if pos < n_tok and tokens[pos] == ("SYM", ","):
                pos += 1
                expect_child = True
            elif pos < n_tok and tokens[pos] == ("SYM", ")"):
                pos += 1
                stack.pop()
                _skip_label_and_bl()
                expect_child = False
            else:
                break

    # Iterative postorder leaf counts
    order: List[int] = []
    st = [root]
    while st:
        u = st.pop()
        order.append(u)
        for ch in children[u]:
            st.append(ch)

    leaf_cnt: Dict[int, int] = {}
    raw_c = 0.0
    for u in reversed(order):
        if is_leaf[u]:
            leaf_cnt[u] = 1
        else:
            kids = children[u]
            sizes = [leaf_cnt[ch] for ch in kids]
            leaf_cnt[u] = sum(sizes)
            if len(sizes) == 2:
                raw_c += abs(sizes[0] - sizes[1])
            elif len(sizes) > 2:
                # Generalized Colless for multifurcating nodes: max(sizes) - min(sizes)
                raw_c += max(sizes) - min(sizes)

    n = leaf_cnt.get(root, 0)
    if n < 3:
        return 0.0, 0.0
    max_colless = 0.5 * (n - 1) * (n - 2)
    return float(raw_c), float(raw_c / max_colless)
