# Phylogenetic-Inference

Distributed divide-and-conquer phylogenetic inference over ZeroMQ (`ROUTER`/`DEALER` + binary `MsgPack`) using Neighbor-Joining (NJ), Balanced Minimum Evolution (BME + BNNI), and NJMerge.

All reconstruction and merge algorithms run in-process in Python + NumPy, with no compiled tree libraries. SciPy is used for agglomerative hierarchical clustering. Worker processes are launched via `subprocess`; no subprocess is used inside any reconstruction or merge path. NumPy matrix products use compiled BLAS (pinned to 1 thread per process by default).

## Repository Layout

```text
.
├── run_all.py                 # Main experiment runner (baselines, parallel ZeroMQ, serial-subsets)
├── analyze_results.py         # Summarizes results/<run_id>/trials.csv into accuracy/speed/strategy tables
├── generate_synthetic.py      # Deterministic ladder-like JC69 synthetic dataset generator
├── core/                      # Core pure Python + NumPy phylogenetic engine
│   ├── nj_core.py             # Vectorized Saitou-Nei NJ, NJMerge constraint engine, iterative Newick I/O
│   ├── njmerge.py             # NJMerge entry points (raises NJMergeFailure without fallback)
│   ├── tree_methods.py        # build_nj, build_bme (TaxAdd_BalME + BNNI), Pauplin tree length, RF helpers
│   ├── reconstruction.py      # FASTA loading, uint8 encoding, pairwise-deletion matmul/naive JC69 kernels
│   └── thread_env.py          # BLAS/OpenMP thread pinning, threadpoolctl checks, CPU topology detection
├── dist/                      # ZeroMQ distributed divide-and-conquer layer
│   ├── protocol.py            # MsgPack framing + raw float64 ndarray bytes
│   ├── partition.py           # Random & agglomerative (average-linkage, min_cluster_size=3) partitioning
│   ├── worker.py              # ZeroMQ DEALER worker subprocess (python -m dist.worker)
│   └── coordinator.py         # ZeroMQ ROUTER coordinator + serial-subsets in-process control
├── benchmark/                 # Timing boundaries, single-machine baselines, preflight sanity guards, metadata
├── evaluation/                # Pure-Python unrooted Newick parser, pruning, short-branch collapsing, RF scoring
├── tools/                     # Standalone dataset-building, reference-setup, and diagnostic utilities
├── notebooks/                 # Real-data QC, PyFAMSA alignment, and PyTrimAl preprocessing notebook
├── data/                      # Primary H3N2 real alignment, Nextclade reference tree, synthetic datasets, manifest
├── results/                   # Final experiment runs (monday_real_01, monday_syn_01) and combined summary CSVs
└── tests/                     # Pytest unit, equivalence, timing, preflight, and synthetic integrity suite
```

## Timing & GC Protocol

- **Clock**: `time.perf_counter()` read in the coordinator/baseline process only. Worker-side `compute_sec` and `serialize_sec` are logged strictly as diagnostics (`load_imbalance`, `parallel_efficiency`, `comm_overhead`) and never added to coordinator totals.
- **Outside timers**: FASTA parsing, uint8 encoding, reference tree loading, worker spawn + `READY` (`T_spawn`, reported separately alongside `T_end_to_end = T_spawn + T_pipeline`), `STOP` and worker shutdown, tip/binary/constraint validation, RF scoring, logging, and file writes.
- **GC handling**: Immediately before `t0` (and in ZeroMQ workers around subtree compute), all execution paths (`baseline`, `parallel` coordinator + workers, `serial-subsets`) call `gc.collect()` followed by `gc.disable()`, and re-enable GC in a `finally:` block immediately afterward.
- **Stage columns**:
  - **Baseline**: `t_dm`, `t_tree` (single-machine NJ/BME tree build), `t_final_newick`; `t_send` and `t_wait` are left empty (`None`).
  - **Distributed / Serial-subsets**: `t_dm`, `t_partition`, `t_send`, `t_wait`, `t_parse`, `t_merge`, `t_final_newick`; `t_tree` is left empty (`None`).
- **Timing validity rule**: `t_other = T_pipeline - sum(stages)`. A run is marked `INVALID_OUTPUT` (reason `"timing"`) only if `t_other > max(0.02 * T_pipeline, 0.003)`.

## Quick Commands

```bash
# Set up pinned ekmolloy/njmerge reference (for reference equivalence tests in pytest)
bash tools/setup_reference.sh

# Run full pytest suite (set ALLOW_SKIP_REFERENCE=1 if .ref_njmerge is not installed)
.venv/bin/pytest -v

# Generate synthetic datasets and update data/manifest.json
.venv/bin/python generate_synthetic.py

# Run smoke or full experiment profiles
.venv/bin/python run_all.py --profile smoke
.venv/bin/python run_all.py --profile monday --expect-ladder 431=0.40,1645=0.20

# Summarize experiment trials into accuracy, speed, and strategy CSV tables
.venv/bin/python analyze_results.py results/monday_real_01 results/monday_syn_01
```
