"""
Measured Root-Cause Analysis of Random vs. Agglomerative Partition Behavior (Round 2 R3a-d).

Runs three controlled experiments on real alignments (qc, raw, trimal) for both NJ and BME:
  (a) END-TO-END CONTROL: random partitions (k=2,4,8; 10 seeds), constraint trees =
      exact restriction of the BASELINE tree to each subset. For NJ, NJMerge MUST
      recover the exact baseline tree (normalized RF = 0, 0 failures — Theorem 3).
      For BME, reports normalized RF and failure rate.
  (b) SUBSET CONSISTENCY: for random subsets (sizes ~n/2, ~n/4, ~n/8; 10 seeds each)
      and for agglomerative clusters (k=2,4,8), computes normalized RF between the
      subset tree built from the sub-matrix and the baseline tree restricted to that
      subset. Reports mean, median, and fraction of subsets with RF = 0.
  (c) NOISE FLOOR: 20 column-bootstrap replicates of each alignment, building NJ and
      BME trees for each replicate; reports pairwise normalized RF distribution and
      RF of each replicate against the baseline.
  (d) Outputs `subset_consistency.csv` and a structured text summary.
"""

import thread_env  # noqa: F401  # Must precede numpy import

import argparse
import csv
import json
import os
import time
from typing import Any, Dict, List, Tuple

import numpy as np

from coordinator import partition_and_slice
from nj_core import TreeStruct, from_newick, to_newick
from njmerge import NJMergeFailure, njmerge_with_timings
from reconstruction import (
    align_fasta_with_mafft,
    compute_distance_matrix,
    compute_distance_rows,
    configure_blas_threads,
    encode_sequences,
)
from tree_methods import build_bme, build_nj, robinson_foulds


def restrict_tree_to_subset(tree: TreeStruct, subset_taxa: List[str]) -> TreeStruct:
    """
    Pure-Python exact induced unrooted binary subtree of `tree` on `subset_taxa`.
    Prunes leaves outside `subset_taxa` and suppresses degree-2 internal nodes.
    """
    n_total = tree.n_nodes
    adj: List[Dict[int, float]] = [{} for _ in range(n_total)]
    for u in range(n_total):
        for ch in tree.children[u]:
            w = float(tree.branch_lengths[ch])
            adj[u][ch] = w
            adj[ch][u] = w

    keep_set = set(subset_taxa)
    active = set(range(n_total))
    changed = True
    while changed:
        changed = False
        for u in list(active):
            if u not in active:
                continue
            deg = len(adj[u])
            is_orig_leaf = u < tree.n_tips
            if deg == 1 and ((is_orig_leaf and tree.tip_names[u] not in keep_set) or not is_orig_leaf):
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

    order_map = {t: i for i, t in enumerate(subset_taxa)}
    leaves = sorted([u for u in active if u < tree.n_tips], key=lambda u: order_map[tree.tip_names[u]])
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


def _summarize_rfs(vals: List[float]) -> Dict[str, Any]:
    if not vals:
        return {
            "n_items": 0,
            "rf_mean": None,
            "rf_median": None,
            "rf_q25": None,
            "rf_q75": None,
            "rf_min": None,
            "rf_max": None,
            "frac_rf_zero": None,
        }
    arr = np.asarray(vals, dtype=np.float64)
    q25, med, q75 = np.percentile(arr, [25, 50, 75])
    return {
        "n_items": int(arr.size),
        "rf_mean": round(float(np.mean(arr)), 6),
        "rf_median": round(float(med), 6),
        "rf_q25": round(float(q25), 6),
        "rf_q75": round(float(q75), 6),
        "rf_min": round(float(np.min(arr)), 6),
        "rf_max": round(float(np.max(arr)), 6),
        "frac_rf_zero": round(float(np.mean(arr == 0.0)), 6),
    }


def _build_tree(algo: str, taxa: List[str], dm: np.ndarray) -> TreeStruct:
    if algo == "NJ":
        return build_nj(taxa, dm)
    return build_bme(taxa, dm, nni=True)


def run_subset_consistency(
    datasets: List[Tuple[str, str]],
    algorithms: List[str] = ("NJ", "BME"),
    k_values: List[int] = (2, 4, 8),
    n_seeds: int = 10,
    n_bootstrap: int = 20,
    base_seed: int = 42,
    min_cluster_size: int = 3,
    blas_threads: int = 1,
    output_csv: str = "subset_consistency.csv",
) -> List[Dict[str, Any]]:
    configure_blas_threads(blas_threads)
    rows: List[Dict[str, Any]] = []

    for ds_name, fasta_path in datasets:
        if not os.path.exists(fasta_path):
            print(f"[SKIP] Missing dataset: {fasta_path}")
            continue
        seqs = align_fasta_with_mafft(fasta_path, f"{ds_name}_aligned.fasta")
        taxa, codes = encode_sequences(seqs)
        n_taxa, seq_len = codes.shape
        _, dm = compute_distance_matrix(seqs, model="jc69", kernel="matmul")

        print(f"\n{'=' * 78}")
        print(f"[R3 SUBSET CONSISTENCY] dataset={ds_name} ({n_taxa} taxa x {seq_len} bp)")
        print(f"{'=' * 78}", flush=True)

        baselines: Dict[str, TreeStruct] = {}
        for algo in algorithms:
            t0 = time.perf_counter()
            baselines[algo] = _build_tree(algo, taxa, dm)
            print(f"  Built baseline {algo} in {time.perf_counter() - t0:.2f}s", flush=True)

        # -------------------------------------------------------------
        # (a) END-TO-END CONTROL: random partitions, constraint trees =
        #     exact restriction of BASELINE tree to each subset
        # -------------------------------------------------------------
        for algo in algorithms:
            base_tree = baselines[algo]
            for k in k_values:
                rfs: List[float] = []
                n_fail = 0
                for s_idx in range(n_seeds):
                    seed = base_seed + s_idx
                    _, p_taxa, _, _, _, _, _ = partition_and_slice(
                        seqs, taxa, dm, k, strategy="random", seed=seed,
                        merge="njmerge", min_cluster_size=min_cluster_size,
                    )
                    res_nwks = [
                        to_newick(restrict_tree_to_subset(base_tree, pt))
                        for pt in p_taxa
                    ]
                    try:
                        m_nwk, _ = njmerge_with_timings(taxa, dm, res_nwks)
                        _, norm_rf, dropped = robinson_foulds(from_newick(m_nwk), base_tree)
                        assert dropped == 0
                        rfs.append(float(norm_rf))
                    except NJMergeFailure:
                        n_fail += 1

                stats = _summarize_rfs(rfs)
                row = {
                    "dataset": ds_name,
                    "n_taxa": n_taxa,
                    "experiment": "R3a_end_to_end_control",
                    "algorithm": algo,
                    "partition_strategy": "random_oracle_restriction",
                    "k": k,
                    "n_seeds_or_reps": n_seeds,
                    "n_failures": n_fail,
                    **stats,
                }
                rows.append(row)
                print(
                    f"  [R3a Control] {ds_name:6s} {algo:3s} k={k}: "
                    f"ok={len(rfs)}/{n_seeds} fail={n_fail} | "
                    f"RF mean={stats['rf_mean']} med={stats['rf_median']} frac0={stats['frac_rf_zero']}",
                    flush=True,
                )
                if algo == "NJ":
                    assert n_fail == 0 and stats["rf_max"] == 0.0, (
                        f"BUG IN NJMERGE THEOREM 3 CONTROL: {ds_name} NJ k={k} fail={n_fail}, max_rf={stats['rf_max']}"
                    )

        # -------------------------------------------------------------
        # (b) SUBSET CONSISTENCY: subset tree built from sub-matrix vs
        #     baseline tree restricted to that subset (random vs AHC)
        # -------------------------------------------------------------
        for algo in algorithms:
            base_tree = baselines[algo]
            for k in k_values:
                # Random subsets (10 seeds)
                rand_rfs: List[float] = []
                for s_idx in range(n_seeds):
                    seed = base_seed + s_idx
                    _, p_taxa, p_dms, _, _, _, _ = partition_and_slice(
                        seqs, taxa, dm, k, strategy="random", seed=seed,
                        merge="njmerge", min_cluster_size=min_cluster_size,
                    )
                    for pt, pd in zip(p_taxa, p_dms):
                        if len(pt) < 4:
                            continue
                        sub_tree = _build_tree(algo, pt, pd)
                        base_res = restrict_tree_to_subset(base_tree, pt)
                        _, norm_rf, _ = robinson_foulds(sub_tree, base_res)
                        rand_rfs.append(float(norm_rf))
                r_stats = _summarize_rfs(rand_rfs)
                rows.append({
                    "dataset": ds_name,
                    "n_taxa": n_taxa,
                    "experiment": "R3b_subset_consistency",
                    "algorithm": algo,
                    "partition_strategy": "random",
                    "k": k,
                    "n_seeds_or_reps": n_seeds,
                    "n_failures": 0,
                    **r_stats,
                })

                # Agglomerative clusters (deterministic)
                _, ahc_taxa, ahc_dms, _, _, _, _ = partition_and_slice(
                    seqs, taxa, dm, k, strategy="agglomerative", seed=base_seed,
                    merge="njmerge", min_cluster_size=min_cluster_size,
                )
                ahc_rfs: List[float] = []
                for pt, pd in zip(ahc_taxa, ahc_dms):
                    if len(pt) < 4:
                        continue
                    sub_tree = _build_tree(algo, pt, pd)
                    base_res = restrict_tree_to_subset(base_tree, pt)
                    _, norm_rf, _ = robinson_foulds(sub_tree, base_res)
                    ahc_rfs.append(float(norm_rf))
                a_stats = _summarize_rfs(ahc_rfs)
                rows.append({
                    "dataset": ds_name,
                    "n_taxa": n_taxa,
                    "experiment": "R3b_subset_consistency",
                    "algorithm": algo,
                    "partition_strategy": "agglomerative",
                    "k": k,
                    "n_seeds_or_reps": 1,
                    "n_failures": 0,
                    **a_stats,
                })
                print(
                    f"  [R3b SubCons] {ds_name:6s} {algo:3s} k={k}: "
                    f"random med={r_stats['rf_median']} (mean={r_stats['rf_mean']}, frac0={r_stats['frac_rf_zero']}) | "
                    f"AHC med={a_stats['rf_median']} (mean={a_stats['rf_mean']}, frac0={a_stats['frac_rf_zero']})",
                    flush=True,
                )

        # -------------------------------------------------------------
        # (c) NOISE FLOOR: B=20 column-bootstrap replicates (NJ & BME)
        # -------------------------------------------------------------
        rng = np.random.default_rng(base_seed)
        boot_dms: List[np.ndarray] = []
        for _ in range(n_bootstrap):
            col_idx = rng.integers(0, seq_len, size=seq_len)
            boot_codes = np.ascontiguousarray(codes[:, col_idx], dtype=np.uint8)
            bdm = compute_distance_rows(boot_codes, 0, n_taxa, model="jc69", kernel="matmul")
            bdm = 0.5 * (bdm + bdm.T)
            np.fill_diagonal(bdm, 0.0)
            boot_dms.append(bdm)

        for algo in algorithms:
            base_tree = baselines[algo]
            boot_trees = [_build_tree(algo, taxa, bdm) for bdm in boot_dms]
            pair_rfs: List[float] = []
            vs_base_rfs: List[float] = []
            for i in range(n_bootstrap):
                _, rf_b, _ = robinson_foulds(boot_trees[i], base_tree)
                vs_base_rfs.append(float(rf_b))
                for j in range(i + 1, n_bootstrap):
                    _, rf_p, _ = robinson_foulds(boot_trees[i], boot_trees[j])
                    pair_rfs.append(float(rf_p))
            p_stats = _summarize_rfs(pair_rfs)
            b_stats = _summarize_rfs(vs_base_rfs)
            rows.append({
                "dataset": ds_name,
                "n_taxa": n_taxa,
                "experiment": "R3c_bootstrap_pairwise",
                "algorithm": algo,
                "partition_strategy": "bootstrap",
                "k": 1,
                "n_seeds_or_reps": n_bootstrap,
                "n_failures": 0,
                **p_stats,
            })
            rows.append({
                "dataset": ds_name,
                "n_taxa": n_taxa,
                "experiment": "R3c_bootstrap_vs_baseline",
                "algorithm": algo,
                "partition_strategy": "bootstrap",
                "k": 1,
                "n_seeds_or_reps": n_bootstrap,
                "n_failures": 0,
                **b_stats,
            })
            print(
                f"  [R3c Boot(B={n_bootstrap})] {ds_name:6s} {algo:3s}: "
                f"pairwise med={p_stats['rf_median']} (mean={p_stats['rf_mean']}) | "
                f"vs_base med={b_stats['rf_median']} (mean={b_stats['rf_mean']})",
                flush=True,
            )

    fieldnames = [
        "dataset", "n_taxa", "experiment", "algorithm", "partition_strategy", "k",
        "n_seeds_or_reps", "n_failures", "n_items", "rf_mean", "rf_median",
        "rf_q25", "rf_q75", "rf_min", "rf_max", "frac_rf_zero",
    ]
    with open(output_csv, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)
    print(f"\n[SAVED] {output_csv} ({len(rows)} rows)")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Round 2 R3: Subset consistency & noise-floor diagnostics")
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--bootstrap", type=int, default=20)
    parser.add_argument("--base-seed", type=int, default=42)
    parser.add_argument("--blas-threads", type=int, default=1)
    parser.add_argument("--output-csv", default="subset_consistency.csv")
    args = parser.parse_args()

    default_datasets = [
        ("qc", "h3n2_qc_aligned.fasta"),
        ("raw", "h3n2_raw_aligned.fasta"),
        ("trimal", "trimal_cleaned_output.fasta"),
    ]
    run_subset_consistency(
        datasets=default_datasets,
        n_seeds=args.seeds,
        n_bootstrap=args.bootstrap,
        base_seed=args.base_seed,
        blas_threads=args.blas_threads,
        output_csv=args.output_csv,
    )
