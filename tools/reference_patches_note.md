# Note on Patches Applied to Reference `ekmolloy/njmerge` (`reference_patches.diff`)

When running the 300-instance randomized tie-free equivalence test (`n in 20..40`, `k in 2..4`, random non-clade partitions, noisy additive `sd in {0.01, 0.05}`, with unique `1e-9` pairwise jitter eliminating all distance/Q-matrix ties) against upstream `github.com/ekmolloy/njmerge` (`python/njmerge.py`), **296/300** matched unmodified (Python 3 `maketrans` shim only). The remaining **4 cases** mismatched strictly due to **two bugs in the 2018 upstream prototype**, NOT tie-breaking differences:

## The 4 Mismatched Cases Before Patching

| Instance | Parameters | Unmodified Reference Outcome | Our Outcome | Upstream Prototype Bug Cause | Outcome After Patching Upstream Bug |
|---:|---|---|---|---|---|
| `idx=205` | `n=21, k=4, sd=0.05` | `SUCCESS` (`norm_rf = 0.0556` vs ours) | `SUCCESS` | **Bug 1** (`python/njmerge.py:186-189`, `map_splits_to_nodes`) | `SUCCESS`, **`norm_rf = 0.0`** |
| `idx=291` | `n=20, k=4, sd=0.05` | `SUCCESS` (`norm_rf = 0.1765` vs ours) | `SUCCESS` | **Bug 1** (`python/njmerge.py:186-189`, `map_splits_to_nodes`) | `SUCCESS`, **`norm_rf = 0.0`** |
| `idx=241` | `n=22, k=4, sd=0.05` | Crash: `Exception: Node B was not found in any tree!` | `SUCCESS` | **Bug 2** (`python/njmerge.py:786-811`, `merge_trees_via_nj`) | `SUCCESS`, **`norm_rf = 0.0`** |
| `idx=264` | `n=20, k=4, sd=0.05` | Crash: `Exception: Node A was not found in any tree!` | `SUCCESS` | **Bug 2** (`python/njmerge.py:786-811`, `merge_trees_via_nj`) | `SUCCESS`, **`norm_rf = 0.0`** |

## Why Each Is an Upstream Reference Bug (Not Tie-Breaking)

1. **Bug 1 (`map_splits_to_nodes`, lines 186–189)**:
   - Upstream computes the complement of a split inside a constraint tree $T_i$ (whose leaf set $L_i \subsetneq X$ is a strict subset of the global taxon namespace $X$) via `bitstring1.translate(maketrans("10", "01"))`.
   - That flips bits belonging to taxa **outside $L_i$** (`full_namespace_mask ^ bitmask1` instead of `leaf_bitmask ^ bitmask1`).
   - Consequently, when `get_node_from_clade` queries a valid clade $C \subset L_i$ whose bitmask is `leaf_bitmask ^ bitmask1`, the lookup falsely misses and returns `None`, causing `test_join` to falsely reject a valid lowest-$Q$ siblinghood proposal (in strictly tie-free `idx=205` and `idx=291`, diverting the merge onto a suboptimal $Q$ pair and producing a different tree with `RF > 0`).
   - Patching `bitmask2 = leaf_bitmask ^ bitmask1` resolves both `idx=205` and `idx=291` to `norm_rf = 0.0`.

2. **Bug 2 (`merge_trees_via_nj`, lines 786–811)**:
   - When pruning subsumed/duplicate constraint trees (`li.issubset(lj)` / `lj.issubset(li)`), upstream iterates over a shallow slice `for i, li in enumerate(leaves[:-1]):` while deleting elements in-place (`del trees[i]`, `del leaves[i]`, `del maps[i]`).
   - When `k = 4` and an earlier index `i` is deleted, subsequent elements shift left while `i` continues incrementing, causing a subsequent `del` to remove an **unsubsumed** constraint tree. On the next join step, a taxon belonging only to that accidentally deleted tree triggers `Exception: Node A/B was not found in any tree!` (`idx=241`, `idx=264`).
   - Replacing the in-place mutating `for`-loop with a restart-on-delete `while changed:` loop resolves both `idx=241` and `idx=264` to `SUCCESS` with `norm_rf = 0.0`.

3. **Additional non-semantic shims in `reference_patches.diff`**:
   - Python 3 compatibility: `from string import maketrans` -> `maketrans = str.maketrans`.
   - External `nj_distances` / `nj_xsub` dicts instead of attributes on `dendropy.Node` objects: prevents `copy.deepcopy(nodeB)` in `join_nodes`/`test_join` from recursively cloning the entire $O(n^2)$ `node_pool` distance graph on every single leaf copy (zero algorithmic or semantic change).

With these patches, equivalence across all 300 randomized tie-free instances is **300/300 (100.0%)** (`250/250` `SUCCESS` with `RF = 0.0`, `50/50` identical `MERGE_FAILED`).

## Real 431-Taxon H3N2 QC Summary (9 Stored Instances in `tests/data/`)
- **1 of 9** (`qc_nj_random_k2_s44`) ran end-to-end in the reference implementation (`526.41s` vs our `0.80s`): `SUCCESS`, **`norm_rf = 0.0`**.
- **8 of 9** (`qc_nj_random_k2_s42`, `k2_s43`, `k4_s43`, `k4_s44`, `k8_s42`, `k8_s43`, `qc_bme_random_k4_s42`, `k8_s42`) require `30,675–98,676` compatibility checks (`~0.7–1.4s` per DendroPy `test_join` call -> `~8–30 hours` per instance end-to-end) and were instead verified via direct `test_join` spot checks: **270/270 (100%)** agreement at `m = 150` mid-run across all 9 instances, and **378/378 (100%)** `violates = True` across the 6 failing states (including exhaustive `78/78` on `qc_bme_random_k8_s42`).
