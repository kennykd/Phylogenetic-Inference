# Phylogenetic-Inference

Distributed divide-and-conquer phylogenetic inference over ZeroMQ (`ROUTER`/`DEALER` + binary `MsgPack`).

All reconstruction and merge algorithms are Python + NumPy, in-process, with no compiled tree libraries. SciPy is used for clustering. Worker processes are launched with subprocess; no subprocess is used in any reconstruction or merge path. NumPy matrix products use compiled BLAS.

## Architecture & Core Modules

- **`nj_core.py`**: Shared vectorized Saitou-Nei (1987) Neighbor-Joining and NJMerge (Molloy & Warnow, 2019) engine (`neighbor_joining_core`), plus iterative `TreeStruct` Newick serialization/parsing.
- **`tree_methods.py`**: Pure Python + NumPy `build_nj`, `build_bme`, `to_newick`, `from_newick`, Pauplin's `bme_tree_length`, and `robinson_foulds`.
- **`njmerge.py`**: Thin wrapper around `nj_core.neighbor_joining_core` implementing NJMerge (`njmerge(taxa, D, constraint_newicks)`), raising `NJMergeFailure` without silent fallback when compatibility fails.
- **`reconstruction.py`**: Fast block-matrix (`matmul`) and reference (`naive`) pairwise-deletion distance matrix kernels (`compute_distance_rows`), MAFFT alignment wrapper, and single-machine `NJ`/`BME` baselines.
- **`coordinator.py` & `worker.py`**: ZeroMQ `ROUTER`/`DEALER` + `MsgPack` pipeline supporting parallel DM row blocks (`DM_TASK`/`DM_RESULT`) reused with tree building (`TASK`/`RESULT`), disjoint NJMerge or anchor-grafting (`--merge`), partitioning diagnostics, and BLAS thread pinning (`--blas-threads 1`).
- **`reference_baselines.py`**: In-process `scikit-bio` NJ and BME+NNI reference baselines (`mode="reference_baseline"`), excluded from speedup calculations and used solely for `time_vs_reference_ratio`.
- **`generate_synthetic.py`**: Generates aligned Yule (DendroPy) and ladder-like (influenza-HA mimic) synthetic datasets with JC69 evolution in NumPy and known true Newick trees.
- **`diagnostics.py`**: Alignment bootstrap noise floor (`B=20`), baseline NJ vs. BME RF distance, and duplicate sequence diagnostics.
- **`run_experiments.py` & `run_real_world_experiments.py`**: Trial repeat protocol runner (warm-up, deterministic seeded trials, CSV+JSONL logging, Mean/Std & Median/IQR summaries, stability flags, `--calibrate`, and `run_metadata.json`).

## Methodological & Reporting Notes

1. **BME Implementation Scope (No SPR)**: `BME` is a FastME-style Balanced Minimum Evolution implementation (`TaxAdd_BalME` + Balanced NNI, Desper & Gascuel 2002) **without SPR topological moves**. This is a deliberate limitation relative to full FastME 2.0, with optional iteration cap `--bme-max-nni-passes`.
2. **NJ vs. BME Timing Comparability**: Speedup is always computed against the **same algorithm's own baseline** (`mode="baseline"`). Absolute wall-clock time comparisons between `NJ` and `BME` are implementation-dependent and must **not** be presented as intrinsic algorithm cost.
3. **BME Merge Engine Caveat**: Because the `njmerge` merge stage always runs the NJ-style constrained joining core (`nj_core.neighbor_joining_core`), BME end-to-end speedups are not directly comparable across the merge engine; summaries include per-stage medians (`dm_median_sec`, `partition_median_sec`, `worker_build_median_sec`, `merge_core_median_sec`, `serialize_median_sec`) alongside total wall-clock time.
4. **Oversubscription Warning**: Running with `k` greater than the number of usable CPU cores (reported via `os.sched_getaffinity` / `os.cpu_count`) measures OS scheduling contention rather than parallel scaling; such runs emit a warning and set `oversubscribed=True` in the trial CSV and summary.

## Quick Commands

```bash
# Run pytest verification suite (also writes validation_report.json)
.venv/bin/pytest -v

# Calibrate expected runtime for the full grid
.venv/bin/python run_experiments.py --datasets h3n2_qc.fasta --calibrate

# Dry-run & mock verification
.venv/bin/python run_experiments.py --dry-run
.venv/bin/python run_experiments.py --mock --output-csv /tmp/mock.csv --output-jsonl /tmp/mock.jsonl --summary-csv /tmp/mock_sum.csv --summary-json /tmp/mock_sum.json --allow-overwrite

# Generate synthetic ground-truth datasets (default max-taxa=2000; pass --allow-large for 4000)
.venv/bin/python generate_synthetic.py --n-taxa 500 1000 --models yule ladder

# Compute alignment diagnostics (bootstrap noise floor + duplicates)
.venv/bin/python diagnostics.py h3n2_qc_aligned.fasta --dataset-name h3n2_qc
```
