# Phylogenetic-Inference

Distributed divide-and-conquer phylogenetic inference over ZeroMQ (`ROUTER`/`DEALER` + binary `MsgPack`) using NJMerge.

All reconstruction and merge algorithms are Python + NumPy, in-process, with no compiled tree libraries. SciPy is used for clustering. Worker processes are launched with `subprocess`; no subprocess is used in any reconstruction or merge path. NumPy matrix products use compiled BLAS.

## Architecture & Modules

### Kept Reconstruction Core
- **`nj_core.py`**: Shared vectorized Saitou-Nei (1987) Neighbor-Joining and NJMerge (Molloy & Warnow, 2019) engine (`neighbor_joining_core`), using positional taxon IDs (`0..n-1`) for label-independent deterministic tie-breaking, plus iterative `TreeStruct` Newick serialization/parsing.
- **`tree_methods.py`**: Pure Python + NumPy `build_nj`, `build_bme` (`TaxAdd_BalME` + Balanced NNI, default pass cap 300), and Pauplin's `bme_tree_length`.
- **`njmerge.py`**: Wrapper around `nj_core.neighbor_joining_core` raising `NJMergeFailure` without fallback when compatibility fails.
- **`reconstruction.py`**: FASTA loading, uint8 sequence encoding, and fast `matmul` / reference `naive` pairwise-deletion distance-matrix kernels (`compute_distance_rows`).
- **`thread_env.py`**: BLAS/OpenMP thread pinning (`--blas-threads 1` default), `threadpoolctl` verification, and CPU topology detection (`physical_cores`, `logical_cores`, `smt_enabled`).

### Distributed, Timing, Evaluation, and Runner Packages
- **`dist/`**: `protocol.py` (MsgPack framing + raw float64 ndarray bytes), `partition.py` (`random` and `agglomerative` average-linkage + `min_cluster_size=3` merge, ascending global IDs), `worker.py` (`python -m dist.worker` ZeroMQ `DEALER` subprocess, decimal global indices in transit, no file/sequence I/O, no `skbio`/`dendropy`), `coordinator.py` (ZeroMQ `ROUTER` parallel pipeline + `serial-subsets` in-process control).
- **`benchmark/`**: `timing.py` (exact coordinator-side `StageTimings`, worker diagnostics, speedup decomposition) and `baseline.py` (single-machine NJ/BME baseline).
- **`evaluation/`**: `trees.py` (general pure-Python unrooted Newick parser, pruning, short-branch collapsing, Colless index), `rf.py` (exact unrooted `RF_raw`, `nRF`, and `ref_split_recovery` with manifest-driven `collapse_zero_length`), `references.py` (local-file-only Nextstrain/Newick and TSV loaders).
- **`generate_synthetic.py`**: Deterministic ladder-like JC69 synthetic dataset generator matching the primary real alignment's column count and mean pairwise JC69 distance (outputs aligned FASTA, true Newick, `provenance.json`, and updates `data/manifest.json`).
- **`run_all.py` & `experiment_config.json`**: Manifest-driven preflight and experiment runner (`smoke` and `full` profiles, round-robin interleaved scheduling, 6-hour safety guard unless `--force`).
- **`tools/`**: Standalone utilities (`setup_reference.sh` pinned to `ekmolloy/njmerge@b8343ac0a0f46f3a1a993ee6acb3f7706dc3c61d`, `check_reference_overlap.py`, `diagnostics.py`, `reference_baselines.py`) — never imported by the runner.

## Timing & GC Protocol

- **Clock**: `time.perf_counter()` read in the coordinator/baseline process only. Worker-side `compute_sec` and `serialize_sec` are logged strictly as diagnostics (`load_imbalance`, `parallel_efficiency`, `comm_overhead`) and never added to coordinator totals.
- **Outside timers**: FASTA parsing, uint8 encoding, reference tree loading, worker spawn + `READY` (`T_spawn`, reported separately alongside `T_end_to_end = T_spawn + T_pipeline`), `STOP` and worker shutdown, tip/binary/constraint validation, RF scoring, logging, and file writes.
- **GC handling**: Immediately before `t0` (and in ZeroMQ workers around subtree compute), all execution paths (`baseline`, `parallel` coordinator + workers, `serial-subsets`) call `gc.collect()` followed by `gc.disable()`, and re-enable GC in a `finally:` block immediately afterward. On 431-taxon benchmarks (`drift_gc_check.json`), no significant effect detected (n=15 per variant, table attached); round-robin trial interleaving is enabled and `cpu_governor` / `cpu_temperature` (when readable from sysfs) are logged to `run_metadata.json`.

| Variant (n=15) | Median (s) | IQR (s) | CV (%) | Spearman rho (p) | Last-5 / First-5 |
|---|---:|---:|---:|---:|---:|
| `bme_a_1proc_gc_on` | 2.3835 | 0.1935 | 5.56% | -0.2357 (0.3977) | 0.9353 |
| `bme_b_1proc_gc_off` | 2.3411 | 0.0710 | 4.65% | +0.2000 (0.4748) | 1.0012 |
| `bme_c_fresh_proc` | 2.3782 | 0.1551 | 4.35% | -0.0429 (0.8795) | 0.9923 |
| `njmerge_k8_a_1proc_gc_on` | 0.2154 | 0.0238 | 6.93% | -0.1821 (0.5159) | 1.0119 |
| `njmerge_k8_b_1proc_gc_off` | 0.2116 | 0.0145 | 6.41% | +0.2571 (0.3549) | 1.0218 |
| `njmerge_k8_c_fresh_proc` | 0.2079 | 0.0264 | 7.53% | +0.4714 (0.0761) | 1.0446 |
- **Stage columns**:
  - **Baseline**: `t_dm`, `t_tree` (single-machine NJ/BME tree build), `t_final_newick`; `t_send` and `t_wait` are left empty (`None`).
  - **Distributed / Serial-subsets**: `t_dm`, `t_partition`, `t_send`, `t_wait`, `t_parse`, `t_merge`, `t_final_newick`; `t_tree` is left empty (`None`).
- **Timing validity rule**: `t_other = T_pipeline - sum(stages)`. A run is marked `INVALID_OUTPUT` (reason `"timing"`) only if `t_other > max(0.02 * T_pipeline, 0.003)` (greater than 2% of `T_pipeline` and greater than 3 ms).

## Quick Commands

```bash
# Set up pinned ekmolloy/njmerge reference (for reference equivalence tests)
bash tools/setup_reference.sh

# Run full pytest suite (reference tests fail if .ref_njmerge is missing unless ALLOW_SKIP_REFERENCE=1)
.venv/bin/pytest -v

# Check Nextstrain real-data reference overlap (once data/real/nextstrain_h3n2_ha_12y.nwk or .json is placed)
.venv/bin/python tools/check_reference_overlap.py --fasta data/real/h3n2_qc.fasta --tree data/real/nextstrain_h3n2_ha_12y.nwk

# Generate synthetic datasets and data/manifest.json
.venv/bin/python generate_synthetic.py

# Run preflight / smoke profile
.venv/bin/python run_all.py --profile smoke --preflight-only
.venv/bin/python run_all.py --profile smoke --skip-blocked-real
```
