# Cleanup Plan (Phase 1 — Project Restart)

Generated from `git ls-files` at tag `pre-restart` (`00eb58e`) and AST import graph analysis.
Branch: `master` (per user instruction: no separate branch created; no push).
Archive directory: `archive/2026-12-01/`.

## Classification Table

| Path | Class | Reason | Imported By (at `pre-restart`) |
|---|---|---|---|
| `reconstruction.py` | **KEEP** | Verified FASTA loading and fast `matmul`/reference `naive` distance-matrix kernels. Behaviour preserved unchanged. | `coordinator.py`, `diagnostics.py`, `generate_synthetic.py`, `run_experiments.py`, `subset_consistency.py`, `tests/test_dm_kernel.py`, `tests/test_pipeline_integration.py`, `tests/test_tree_methods_validation.py`, `worker.py` |
| `tree_methods.py` | **KEEP** | Verified pure Python + NumPy NJ and BME (TaxAdd_BalME + BNNI) implementations. Behaviour preserved unchanged. | `coordinator.py`, `diagnostics.py`, `reconstruction.py`, `run_experiments.py`, `subset_consistency.py`, `tests/test_njmerge.py`, `tests/test_pipeline_integration.py`, `tests/test_tree_methods_validation.py` |
| `nj_core.py` | **KEEP** | Verified shared NJ core (`neighbor_joining_core`), `TreeStruct`, Newick parser/serializer, and NJMerge constraint tracker. | `coordinator.py`, `generate_synthetic.py`, `njmerge.py`, `run_experiments.py`, `subset_consistency.py`, `tests/test_njmerge.py`, `tests/test_pipeline_integration.py`, `tests/test_tree_methods_validation.py`, `tools/check_reference_overlap.py`, `tree_methods.py` |
| `njmerge.py` | **KEEP** | Verified NJMerge entry points (`njmerge`, `njmerge_with_timings`, `NJMergeFailure`). | `coordinator.py`, `subset_consistency.py`, `tests/test_njmerge.py` |
| `thread_env.py` | **KEEP** | BLAS/OpenMP thread control, `threadpoolctl` verification, and CPU topology detection (`physical_cores`, `logical_cores`, `smt_enabled`). | `coordinator.py`, `diagnostics.py`, `generate_synthetic.py`, `reconstruction.py`, `run_experiments.py`, `run_real_world_experiments.py`, `subset_consistency.py`, `tests/test_pipeline_integration.py`, `worker.py` |
| `tests/test_dm_kernel.py` | **KEEP (adjusted)** | Kept distance-kernel precision/correctness tests; `test_parallel_dm_zmq_matches_serial` archived to `archive/2026-12-01/archived_removed_tests.py` (parallel DM removed per D5 & Adjustment #4). Real FASTA paths updated to `data/real/`. | (test module) |
| `tests/test_njmerge.py` | **KEEP** | Kept shared NJ core, Theorem 3, additive, caterpillar, R3e real 431-taxon regression, and R3f reference-equivalence tests. | (test module) |
| `tests/test_tree_methods_validation.py` | **KEEP (adjusted)** | Kept BME brute-force, by-definition, additive branch-length, and oracle validation tests; `graft`-parametrised `test_bme_worker_taxon_order_matches_global_order` archived to `archive/2026-12-01/archived_removed_tests.py` (Adjustment #4; non-graft ascending-order check moves to Phase 2 `dist/partition.py` tests). | (test module) |
| `tests/data/*` | **KEEP** | Stored 9 real 431-taxon H3N2 QC NJMerge regression instances and equivalence summaries. | `tests/test_njmerge.py` |
| `tools/check_reference_overlap.py` | **KEEP** | Standalone Phase 0b Nextstrain tip-overlap & mapping builder (never imported by runner). | (standalone CLI) |
| `reference_patches.diff`, `reference_patches_note.md`, `reference_equivalence_report.json` | **KEEP** | Phase 0 reference equivalence documentation and exact unified diff of upstream prototype fixes. | (documentation) |
| `.gitignore`, `LICENSE`, `README.md` | **KEEP** | Repository metadata and documentation. | (non-Python) |
| `trimal_cleaned_output.fasta` | **KEEP -> `data/real/`** | Primary real aligned dataset (431 taxa, FAMSA codon + trimAl, D1). Moved cleanly into `data/real/`. | (data file) |
| `h3n2_qc.fasta`, `h3n2_qc_aligned.fasta`, `h3n2_raw.fasta`, `h3n2_raw_aligned.fasta`, `aligned_sequences_famsa.fasta` | **KEEP -> `data/real/`** | Original FASTAs with full GenBank headers (`h3n2_qc.fasta`, `h3n2_raw.fasta`) for Phase 0b strain mapping and secondary real datasets (`h3n2_qc_aligned.fasta`, `h3n2_raw_aligned.fasta`, D1). | (data files) |
| `reference_baselines.py` | **KEEP -> `tools/reference_baselines.py`** | Standalone reference `skbio` helper; moved to `tools/`, never imported by the new runner. | `run_experiments.py` (archived) |
| `diagnostics.py` | **KEEP -> `tools/diagnostics.py`** | Standalone alignment/bootstrap diagnostic CLI; moved to `tools/`, never imported by the new runner. | `tests/test_pipeline_integration.py` (archived) |
| `coordinator.py` | **REWRITE -> `archive/2026-12-01/`** | Replaced by clean `dist/coordinator.py`, `dist/protocol.py`, `dist/partition.py` (removes parallel DM, graft merge, oracle strategy, legacy timing). | `run_experiments.py`, `subset_consistency.py`, `tests/test_dm_kernel.py`, `tests/test_pipeline_integration.py`, `tests/test_tree_methods_validation.py` |
| `worker.py` | **REWRITE -> `archive/2026-12-01/`** | Replaced by `dist/worker.py` (`python -m dist.worker`, MsgPack + raw float64 DM bytes, decimal global indices, no sequence/file I/O). | (spawned subprocess) |
| `run_experiments.py` | **REWRITE -> `archive/2026-12-01/`** | Replaced by `run_all.py` + `experiment_config.json` + `benchmark/` + `evaluation/` + `analysis/`. | `run_real_world_experiments.py` |
| `run_real_world_experiments.py` | **REWRITE -> `archive/2026-12-01/`** | Superseded by unified `run_all.py` driven by `experiment_config.json` and `data/manifest.json`. | (standalone CLI) |
| `generate_synthetic.py` | **REWRITE -> `archive/2026-12-01/`** | Replaced by Phase 5 ladder-only JC69 synthetic generator (Yule removed per D3 patch). | `tests/test_pipeline_integration.py` |
| `tests/test_pipeline_integration.py` | **ARCHIVE -> `archive/2026-12-01/`** | Tested legacy `coordinator.py`, `run_experiments.py`, graft merge, parallel DM, and mock mode. Replaced by Phase 8 test suite. | (test module) |
| `subset_consistency.py` | **ARCHIVE -> `archive/2026-12-01/`** | Pre-restart Round 2 diagnostic script importing legacy `coordinator.py`. | (standalone CLI) |
| `experiment_results.*`, `experiment_summary.*`, `experiment_trees/` | **ARCHIVE -> `archive/2026-12-01/`** | Pre-restart experimental results and trees. | (results) |
| `real_h3n2_trials.*`, `real_h3n2_summary.*`, `real_h3n2_trees/` | **ARCHIVE -> `archive/2026-12-01/`** | Pre-restart real H3N2 results and trees. | (results) |
| `smoke_trials.*`, `smoke_summary.*`, `smoke_trees/`, `smoke_trees_2/`, `smoke_trials_run_metadata.json` | **ARCHIVE -> `archive/2026-12-01/`** | Pre-restart smoke results, metadata, and trees. | (results) |
| `h3n2_qc_distributed_*.nwk`, `h3n2_raw_distributed_*.nwk` | **ARCHIVE -> `archive/2026-12-01/`** | Pre-restart standalone distributed Newick outputs. | (results) |
| `VERIFICATION_REPORT.md`, `audit_imports.txt`, `bme_convergence_bench.json`, `cprofile_nj_ahc_k2*.txt`, `drift_*`, `pytest_output*.txt`, `run_metadata*.json`, `subset_consistency.csv`, `validation_report.json`, `data pre-processing.ipynb` | **ARCHIVE -> `archive/2026-12-01/`** | Pre-restart audit logs, profiles, drift reports, and exploratory notebook. | (logs / reports) |
| `__pycache__/`, `tests/__pycache__/`, `.pytest_cache/`, `*.pyc`, `*.tmp` | **DELETE** | Generated Python bytecode and pytest cache junk. | (generated) |
