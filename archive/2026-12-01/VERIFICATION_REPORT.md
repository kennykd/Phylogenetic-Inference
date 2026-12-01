# Verification Audit Report

Generated: 2026-11-30  
Repository: `/home/kevin/Documents/GitHub/Phylogenetic-Inference`  
Python / Environment: Python 3.12.3 (`.venv`), 8 usable CPU cores (`os.sched_getaffinity(0) = 8`), `numpy 2.5.5`, `scipy 1.18.1`, `pyzmq 27.3.0`, `msgpack 1.2.4`, `threadpoolctl 3.8.0`  
Raw deliverable files:
- `audit_imports.txt`
- `pytest_output.txt` (57 passed, 0 failed, 0 skipped in 61.80s)
- `validation_report.json`
- `run_metadata.json` (from the Part 10 smoke run)
- `smoke_trials.csv`
- `smoke_summary.csv`

---

## 1. Check-by-Check Audit Table (Parts 1–10)

| Check | Status | Initial Audit Finding & Fix Applied | Evidence (Command & Trimmed Output) |
|---|---|---|---|
| **1.1** | **PASS** | Ran repo-wide grep excluding `.venv` and saved to `audit_imports.txt`. | `grep -rn "skbio\|scikit-bio\|dendropy\|fastme\|numba\|cython\|subprocess\|ete3\|Bio.Phylo" --include="*.py" . \| grep -v "^./.venv/" \| tee audit_imports.txt` (0 hits for `numba`, `cython`, `ete3`, `Bio.Phylo`, or `fastme` binary calls). |
| **1.2** | **PASS** | **Initial FAIL:** `reference_baselines.py` imported `skbio` at top level, `generate_synthetic.py` imported `dendropy` at top level, `reconstruction.py` imported `subprocess` at top level, and `test_tree_methods_validation.py` imported `skbio` at top level. **Fix:** Made all `skbio`, `dendropy`, and MAFFT `subprocess` imports strictly lazy (inside functions) and ran `reference_baseline` after `distributed` in `run_experiments.py`. | Re-run `audit_imports.txt`: `reference_baselines.py:35-38` (inside `run_reference_baseline`), `generate_synthetic.py:37` (inside `generate_yule_tree`), `reconstruction.py:118` (inside `align_fasta_with_mafft`), `tests/test_tree_methods_validation.py:572-575` (inside test fn). |
| **1.3** | **PASS** | **Initial FAIL:** No runtime `sys.modules` assertions in worker/coordinator. **Fix:** Added `assert "skbio" not in sys.modules` and `assert "dendropy" not in sys.modules` in `worker.py:168-169` and `coordinator.py:883-884`, plus fresh-process test `test_runtime_proof_no_skbio_or_dendropy_in_worker_and_coordinator`. | `pytest_output.txt`: `test_runtime_proof_no_skbio_or_dendropy_in_worker_and_coordinator PASSED`. |
| **1.4** | **PASS** | Verified grafting (`merge_subtrees_graft`), Newick parsing (`from_newick`/`to_newick`), and tree restriction (`_restrict_tree`) use only in-house `TreeStruct` (no `skbio`). | `audit_imports.txt`: zero `skbio` matches in `nj_core.py`, `tree_methods.py`, `njmerge.py`, `coordinator.py`. |
| **1.5** | **PASS** | **Initial FAIL:** `README.md` lacked exact required wording. **Fix:** Updated `README.md:5` verbatim to required sentence. | `README.md`: *"All reconstruction and merge algorithms are Python + NumPy, in-process, with no compiled tree libraries. SciPy is used for clustering. Worker processes are launched with subprocess; no subprocess is used in any reconstruction or merge path. NumPy matrix products use compiled BLAS."* |
| **2.1** | **PASS** | **Initial FAIL:** `diff = comparable - matches` ran in `float32` before casting to `float64` in `_apply_distance_model`. **Fix:** Cast `comparable` and `matches` to `float64` immediately after the matmul (`reconstruction.py:267-269`) before subtraction, division, clamp, and JC69 `log`. | `reconstruction.py:267-270`: `comparable_f64 = comparable.astype(np.float64); matches_f64 = matches.astype(np.float64); diff_f64 = comparable_f64 - matches_f64`. |
| **2.2** | **PASS** | Tested `matmul` vs `naive` on random `n=60, L=300` with gaps, `N`, IUPAC codes (both models) and on all 3 real alignments (`qc`, `raw`, `trimal`). | `pytest -v -s tests/test_dm_kernel.py`: `qc (jc69): 0.000e+00`, `raw (jc69): 0.000e+00`, `trimal (jc69): 0.000e+00`, `qc (p-distance): 0.000e+00`, `raw (p-distance): 0.000e+00`, `trimal (p-distance): 0.000e+00` (all `< 1e-12`). |
| **2.3** | **PASS** | Added `assert np.array_equal(dm_matmul, dm_matmul.T)` and `assert np.all(np.diag(dm_matmul) == 0.0)` across random, real, and parallel DM tests. | `pytest_output.txt`: all 13 tests in `tests/test_dm_kernel.py` `PASSED`. |
| **2.4** | **PASS** | Verified parallel DM over ZeroMQ vs single-process DM for `k in {1, 2, 4, 8}`, max abs diff `< 1e-12`. | `pytest_output.txt`: `test_parallel_dm_zmq_matches_serial[1,2,4,8] PASSED`. |
| **2.5** | **PASS** | Verified identical sequences (`Taxon_000` vs `DupOf0`) give distance exactly `0.0` for both `jc69` and `p-distance`. | `pytest_output.txt`: `test_dm_matmul_vs_naive_random_n60_L300[jc69,p-distance] PASSED`. |
| **3.1** | **PASS** | Verified call graph via `grep`: baseline NJ (`reconstruction.py:364 -> tree_methods.build_nj`), workers (`worker.py -> reconstruction.reconstruct_tree_from_distance_matrix -> tree_methods.build_nj`), and NJMerge (`coordinator.py:853 -> njmerge.njmerge_with_timings -> nj_core.neighbor_joining_core`) all call `nj_core.neighbor_joining_core`. | `grep -rn "neighbor_joining_core\|build_nj\|njmerge" --include="*.py" .` (confirmed single core at `nj_core.py:691`). |
| **3.2** | **PASS** | **Initial FAIL:** Old tie-breaking used slot indices `(i, j)`, which depended on input taxon order and swap-with-last. **Fix:** Replaced with stable global taxon ranks (`sorted(taxa)`) + `1e-12` relative tolerance (`nj_core.py:684-688, 785-786, 823-842`), and added tests (a) vs `skbio.nj` (RF=0), (b) 5 runs + 5 taxon permutations with identical rows (RF=0), (c) swap-with-last vs slow no-reorder reference NJ (RF=0). | `pytest_output.txt`: `test_nj_core_matches_skbio_nj_on_tie_free_random_matrices PASSED`, `test_nj_core_identical_rows_deterministic_and_order_independent PASSED`, `test_nj_core_swap_with_last_matches_no_reorder_reference PASSED`. |
| **3.3** | **PASS** | Implemented `NJ_TIE_REL_TOL = 1e-12`, `sorted_ranks = {name: rank for rank, name in enumerate(sorted(taxa))}`, `tol = NJ_TIE_REL_TOL * max(1.0, abs(q_min))`, and `_stable_pair_key(active_keys[ci], active_keys[cj])` in `nj_core.py:684-688, 785-786, 823-842`. | Verified in `nj_core.py` and exercised by all Part 3.2 tests. |
| **3.4** | **PASS** | Benchmarked shared `neighbor_joining_core(..., constraints=None)` vs hookless NJ copy at `n=431, 1000, 2000` (eliminated per-step `np.tril_indices` allocation). | `n=431: core=0.215s, hookless=0.222s (-2.82%)`; `n=1000: core=3.406s, hookless=3.023s (+12.66%)`; `n=2000: core=25.822s, hookless=24.323s (+6.16%)` — all `< +20%`. |
| **4.1** | **PASS** | Added all 7 NJMerge test categories: (a) Theorem 3 (`RF=0`), (b) additive non-clade (`n=20,40,60`, `RF=0`), (c) 10 noisy random instances (`>=8/10` succeed, all succeeding satisfy constraints with `RF=0`, failing raise `NJMergeFailure`), (d) tie determinism, (e) 16-taxon interleaved caterpillar example (`RF=0`), (f) saved failing regression test (`NJMergeFailure` + diagnostics), (g) 5-case subprocess comparison vs `github.com/ekmolloy/njmerge` (`RF=0`). | `pytest_output.txt`: all 12 tests in `tests/test_njmerge.py` `PASSED` (0 skipped). |
| **4.2** | **PASS** | Added integration test running `run_experiments.py` on failing H3N2 QC cell (`random k=8 s=42`): verified `status="MERGE_FAILED"`, `output_tree_path=""`, `n_tips_output=0`, 0 fallback `.nwk` files written, and `merge_failure_rate=1.0`. | `pytest_output.txt`: `test_njmerge_failure_records_merge_failed_no_fallback_in_runner PASSED`. |
| **4.3** | **PASS** | **Initial FAIL:** NJMerge diagnostic counters were not tracked. **Fix:** Added `njmerge_proposals_examined`, `njmerge_rule1_rejections`, `njmerge_rule2_rejections`, `njmerge_compat_checks` to `_NJMergeConstraints`, `NJMergeFailure.diagnostics`, `njmerge_with_timings`, `coordinator.py`, and `run_experiments.py`. | Reported in Section 3 below for all 12 real H3N2 QC distributed cells (`k=2,4,8`, `random` & `agglomerative`, `NJ` & `BME`). |
| **5.1** | **PASS** | Added brute-force tests for `n=5,6,7,8,9`: verified `L(T_ins) - L(T) == cost(e)/2` on every edge (`tol 1e-9`) and `L(T1) - L(T2) == (S(T1) - S(T2))/4` on every internal edge for both NNI swaps (`tol 1e-9`). | `pytest_output.txt`: `test_bme_bruteforce_insertion_and_nni_formulas[5-1..9-5] PASSED` (5/5). |
| **5.2** | **PASS** | Built independent non-incremental by-definition BME reference (`W @ D @ W.T` recomputed from scratch every step) and verified `RF=0` against production `build_bme` on 20 random matrices (`n=20..100`). | `pytest_output.txt`: `test_bme_incremental_matches_by_definition_on_20_random_matrices PASSED`. |
| **5.3** | **PASS** | Verified exact additive recovery (`norm_rf = 0.0`) at `n in {10, 50, 200}`. | `validation_report.json`: `bme_norm_rf = 0.0` at `n=10, 50, 200`. |
| **5.4** | **PASS** | **Initial FAIL:** `partition_and_slice` did not sort `part_indices`, so random partitions and merged small AHC clusters sent taxa out of global index order. **Fix:** Sorted `part_indices` in `coordinator.py:306,309` (`part_indices = sorted(...)`). | `pytest_output.txt`: `test_bme_worker_taxon_order_matches_global_order` `PASSED` for all 4 `(random/agglomerative) x (njmerge/graft)` combinations. |
| **5.5** | **PASS** | Added split-by-split additive branch length test (`n=10,30,50`) plus check in `validation_report.json` (`n=10,50,200`). | `validation_report.json`: `bme_max_branch_len_err = 4.16e-17, 6.25e-17, 6.77e-17` (all `< 1e-9`). |
| **5.6** | **PASS** | Updated oracle test to pass `balanced=True` explicitly to `skbio.tree.nni`, reported normalized RF and shared `bme_tree_length`, saved `validation_report.json` (`fastme` binary not installed -> `fastme_binary_available: false`). | `validation_report.json`: `n=50` exact match (`RF=0.0`, `diff=-8.88e-16`); `n=100` `diff=-1.08e-3`, `RF=0.0309`; `h3n2_qc_first_120` `diff=-5.05e-7`, `RF=0.0171`. |
| **5.7** | **PASS** | Benchmarked `build_bme` on random matrices at `n=431, 1000, 2000`. Finished `n=2000` in **108.7s (< 300s / 5 min)**, so `--max-taxa-bme` cap below 2000 is not required. | `n=431: 3.031s (21 passes, 322 swaps)`; `n=1000: 19.595s (25 passes, 556 swaps)`; `n=2000: 108.724s (25 passes, 1141 swaps)`. |
| **6.1–6.3** | **PASS** | **Initial FAIL:** Final tip-set validation (`validate_tree_tips`) was INSIDE `t_end` in `coordinator.py`. **Fix:** Moved `t_end = time.perf_counter()` BEFORE step 7 (`coordinator.py:880`). Baseline timer (`reconstruction.py:390-414`) includes DM + tree build + Newick serialization only. | See Timing Boundary Table in Section 2 below; `coordinator.py:745-888`, `reconstruction.py:385-425`. |
| **6.4** | **PASS** | Warm-up iterations (`--warmup 1` default) run unlogged before trial loops for both baseline and distributed; excluded from `DualTrialLogger` and all summaries. | `run_experiments.py:1066-1076, 1218-1243`, confirmed in smoke run (`smoke_trials.csv` has exactly 42 measured rows = 6 baseline + 36 distributed). |
| **6.5** | **PASS** | Verified `t_spawn0` before first `Popen` (`coordinator.py:711`) and `t_start` after last `READY` (`coordinator.py:745`). Added fake 1.0s worker startup delay test. | `pytest_output.txt`: `test_slow_worker_startup_isolated_to_spawn_ready_sec PASSED` (`spawn_ready_sec >= 0.95s`, `total_distributed_sec < 0.5s`). |
| **6.6** | **PASS** | Confirmed `speedup_vs_baseline` uses `baseline_median_time.get(algo)` (same algorithm), and `reference_baseline` rows have `speedup_vs_baseline=None` and `speedup_with_spawn=None`. | `run_experiments.py:1374-1384, 1545-1565` and `test_run_experiments_dry_run_mock_and_no_overwrite`. |
| **7.1–7.2** | **PASS** | **Initial FAIL:** Thread env vars were not set before `numpy` import in entry points and missed `VECLIB_MAXIMUM_THREADS`. **Fix:** Created `thread_env.py` setting all 5 vars (`OPENBLAS_NUM_THREADS`, `OMP_NUM_THREADS`, `MKL_NUM_THREADS`, `NUMEXPR_NUM_THREADS`, `VECLIB_MAXIMUM_THREADS`) at import time and imported it FIRST in all 6 entry points (`run_experiments.py`, `run_real_world_experiments.py`, `coordinator.py`, `worker.py`, `generate_synthetic.py`, `diagnostics.py`). Workers inherit env via `Popen(..., env=worker_env)`. | Confirmed via import-order check (`line 19/9/21/14/18/15`, first import in every script). |
| **7.3** | **PASS** | Installed `threadpoolctl==3.8.0`. Coordinator and every worker report `threadpoolctl.threadpool_info()`, assert `num_threads <= blas_threads` (`verify_thread_limit`), and record `thread_info` in `run_metadata.json`. | Smoke run `run_metadata.json`: `coord pools: [('openblas', 1), ('openblas', 1)]`, all 8 workers: `[('openblas', 1)]`. |
| **7.4** | **PASS** | Added `2000x2000 float32` matmul timing probe comparing `--blas-threads 1` vs all 8 cores in fresh subprocesses. | `[BLAS-PROBE] usable_cores=8: 1-thread=0.2263s, 8-thread=0.1346s, ratio=1.68x` (`>= 1.5x`, `PASSED`). |
| **7.5** | **PASS** | Verified baseline, coordinator DM, and workers all use `cfg.blas_threads` (`1` by default). | `run_experiments.py:937, 1308`, `coordinator.py:678-692`, `smoke_trials.csv` (`blas_threads=1` on all 42 rows). |
| **8.1–8.2** | **PASS** | **Initial FAIL:** Used `os.cpu_count()` instead of `os.sched_getaffinity(0)`, lacked `oversubscribed` column/warning and README note. **Fix:** Added `get_usable_cpu_count()`, oversubscription `[WARNING]`, `oversubscribed` column in trial CSV & summary CSV, README Section 4 note, and unit test (`k=9` on 8 cores). | `pytest_output.txt`: `test_oversubscription_warning_and_flag PASSED` (`cpu_count=8, oversubscribed=True`). |
| **9.1–9.3** | **PASS** | **Initial FAIL:** Missing `partition_sec`, `oversubscribed`, NJMerge diagnostic columns, and `thread_info` in `run_metadata.json`. **Fix:** Added all missing columns while keeping every existing column intact. | `test_run_experiments_dry_run_mock_and_no_overwrite PASSED`; verified in `smoke_trials.csv`, `smoke_summary.csv`, `run_metadata.json`. |
| **9.4–9.6** | **PASS** | Verified strict disjointness for `merge="njmerge"`, bit-identical AHC across seeds, bit-identical random with same seed, and `--min-cluster-size` enforcement + logging. | `test_agglomerative_determinism_disjointness_and_min_cluster_size PASSED`, `test_coordinator_distributed_nj_and_bme_njmerge_and_graft PASSED`. |
| **9.7** | **PASS** | **Initial FAIL:** `align_fasta_with_mafft` cache check inspected taxa count only. **Fix:** Added SHA256 content-hash sidecar (`{output_fasta}.sha256`); verified `trimal_cleaned_output.fasta` returns length `1947` with zero MAFFT calls and stale cache is rejected. | `pytest_output.txt`: `test_align_fasta_trimal_no_mafft_and_content_hash_cache PASSED`. |
| **9.8** | **PASS** | Verified existing output files (`experiment_results.csv`, `real_h3n2_*`) untouched; `ensure_no_overwrite` and real-world filename guardrail both tested. | `git status` confirms no existing results touched; `test_run_experiments_dry_run_mock_and_no_overwrite` & `test_real_world_script_refuses_synthetic_filenames` `PASSED`. |
| **10.1–10.3** | **PASS** | Ran real 431-taxon H3N2 QC smoke suite (`NJ` & `BME`, 3 trials each, `k=2,4,8`, `random` & `agglomerative`, `njmerge`, `parallel`). Verified all 27 output trees have exact 431 baseline tips. Reported all metrics and surprising findings transparently below. | Saved `smoke_trials.csv`, `smoke_summary.csv`, `run_metadata.json` (Section 3 below). |
| **10.4** | **PASS** | Ran 5-replicate comparison of baseline NJ vs `k=1` NJMerge (single subset = all 431 taxa, constraint = NJ tree). | `RF=0.0`, `base_nj_med=0.2727s`, `k1_merge_core_med=0.2676s (-1.85%)`, `k1_total_med=0.2750s (+0.84%)` — well within 10%. |

---

## 2. Timing Boundaries Table (Part 6.1)

| Stage / Operation | Single-Machine Baseline (`wall_clock_seconds`) | Distributed (`wall_clock_seconds`) | Distributed (`wall_clock_with_spawn_sec`) |
|---|---|---|---|
| FASTA loading & sequence parsing | **OUTSIDE** | **OUTSIDE** | **OUTSIDE** |
| MAFFT alignment (if unaligned) | **OUTSIDE** | **OUTSIDE** | **OUTSIDE** |
| Worker `Popen` spawn + ZeroMQ `READY` handshake | N/A | **OUTSIDE** | **INSIDE** (`spawn_ready_sec`) |
| Global distance matrix computation (`matmul`/`naive`) | **INSIDE** (`global_dm_sec`) | **INSIDE** (`global_dm_sec` / `dm_parallel_sec`) | **INSIDE** |
| Partitioning & sub-matrix slicing | N/A (`0.0`) | **INSIDE** (`partition_sec`) | **INSIDE** |
| Subtree ZeroMQ `TASK` dispatch & `RESULT` collection | N/A | **INSIDE** (`tree_dispatch_sec`) | **INSIDE** |
| Tree / subtree construction (`NJ` or `BME`) | **INSIDE** (`tree_compute_sec`) | **INSIDE** (parallel on workers) | **INSIDE** |
| Supertree merge (`NJMerge` or `graft`) | N/A (`0.0`) | **INSIDE** (`merge_sec` = parse + core + serialize) | **INSIDE** |
| Final Newick serialization (`to_newick`) | **INSIDE** (`tree_serialize_sec`) | **INSIDE** (`tree_serialize_sec`) | **INSIDE** |
| Final tip-set validation (`validate_tree_tips`) | **OUTSIDE** | **OUTSIDE** (moved outside timer in 6.3) | **OUTSIDE** |
| Worker `STOP` & process teardown | N/A | **OUTSIDE** | **OUTSIDE** |
| Robinson-Foulds scoring | **OUTSIDE** | **OUTSIDE** | **OUTSIDE** |
| Tree `.nwk` / CSV / JSONL / summary file writes | **OUTSIDE** | **OUTSIDE** | **OUTSIDE** |

---

## 3. Part 10 Smoke Run Results (`h3n2_qc_aligned.fasta`, 431 taxa × 1750 bp, `blas_threads=1`)

### 3.1 Baselines (Part 10.1 — 3 measured trials after 1 warm-up)

| Algorithm | Trial | Total (s) | DM (s) | DM Share | Tree Compute (s) | Serialize (s) | Output Tips |
|---|---:|---:|---:|---:|---:|---:|---:|
| NJ | 0 | 0.2957 | 0.0802 | 27.1% | 0.2140 | 0.00148 | 431 |
| NJ | 1 | 0.3021 | 0.0843 | 27.9% | 0.2162 | 0.00155 | 431 |
| NJ | 2 | 0.3068 | 0.0783 | 25.5% | 0.2265 | 0.00185 | 431 |
| **NJ Median** | — | **0.3021** | **0.0802** | **27.13%** | **0.2162** | **0.00155** | **431** |
| BME | 0 | 2.4751 | 0.0822 | 3.3% | 2.3907 | 0.00216 | 431 |
| BME | 1 | 2.8695 | 0.0805 | 2.8% | 2.7869 | 0.00202 | 431 |
| BME | 2 | 3.2138 | 0.0834 | 2.6% | 3.1266 | 0.00372 | 431 |
| **BME Median** | — | **2.8695** | **0.0822** | **2.81%** | **2.7869** | **0.00216** | **431** |

### 3.2 Distributed Cells & NJMerge Diagnostics (Parts 10.2 & 4.3 — `merge=njmerge`, `dm_mode=parallel`)

| Algo | Strategy | k | OK/Tot | Fail% | Wall Med (s) | w/Spawn Med (s) | Speedup | w/Spawn Sp | RF Med | DM (s) | Part (s) | Build (s) | MergeCore (s) | Cluster Sizes | Trial-0 NJMerge Diag (prop / r1 / r2 / compat) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| NJ | random | 2 | 3/3 | 0.0% | 3.124 | 3.526 | 0.097x | 0.086x | 0.6846 | 0.090 | 0.002 | 0.055 | 2.965 | `[216, 215]` | `75120 / 44029 / 30663 / 30675` |
| NJ | random | 4 | 1/3 | 66.7% | 2.704 | 3.133 | 0.112x | 0.096x | 0.7477 | 0.082 | 0.001 | 0.009 | 2.604 | `[108, 108, 108, 107]` | `79599 / 40927 / 38244 / 38332` |
| NJ | random | 8 | 0/3 | 100.0% | — | — | — | — | — | — | — | — | — | `[54×7, 53]` | `100672 / 64341 / 35984 / 40706` |
| NJ | agglomerative | 2 | 3/3 | 0.0% | 0.543 | 0.858 | 0.557x | 0.352x | 0.1612 | 0.064 | 0.005 | 0.047 | 0.413 | `[252, 179]` | `900 / 472 / 0 / 0` |
| NJ | agglomerative | 4 | 3/3 | 0.0% | 0.685 | 1.140 | 0.441x | 0.265x | 0.2033 | 0.071 | 0.006 | 0.049 | 0.547 | `[252, 40, 139]` | `1054 / 626 / 0 / 0` |
| NJ | agglomerative | 8 | 3/3 | 0.0% | 0.963 | 1.881 | 0.314x | 0.161x | 0.3131 | 0.124 | 0.006 | 0.019 | 0.823 | `[90, 162, 36, 4, 3, 136]` | `1420 / 992 / 0 / 0` |
| BME | random | 2 | 3/3 | 0.0% | 4.797 | 5.123 | 0.598x | 0.560x | 0.8084 | 0.069 | 0.002 | 0.642 | 4.060 | `[216, 215]` | `246220 / 135924 / 109868 / 109870` |
| BME | random | 4 | 0/3 | 100.0% | — | — | — | — | — | — | — | — | — | `[108, 108, 108, 107]` | `124682 / 84746 / 39587 / 41088` |
| BME | random | 8 | 0/3 | 100.0% | — | — | — | — | — | — | — | — | — | `[54×7, 53]` | `80670 / 33447 / 46805 / 47102` |
| BME | agglomerative | 2 | 3/3 | 0.0% | **1.639** | 2.001 | **1.751x** | **1.434x** | **0.1028** | 0.062 | 0.005 | 0.851 | 0.688 | `[252, 179]` | `1648 / 1220 / 0 / 0` |
| BME | agglomerative | 4 | 3/3 | 0.0% | **1.623** | 1.971 | **1.768x** | **1.456x** | **0.1262** | 0.075 | 0.007 | 0.901 | 0.604 | `[252, 40, 139]` | `1634 / 1206 / 0 / 0` |
| BME | agglomerative | 8 | 3/3 | 0.0% | **1.057** | 1.767 | **2.715x** | **1.624x** | **0.1168** | 0.092 | 0.005 | 0.319 | 0.632 | `[90, 162, 36, 4, 3, 136]` | `1669 / 1241 / 0 / 0` |

### 3.3 Explicit Part 10.3 Sanity Checks

- **(a) Tip-set integrity**: All 27 successful output `.nwk` files (2 baselines + 25 distributed) were independently parsed and verified: **every single tree has exactly 431 tips** and the **exact same tip set** as `h3n2_qc_aligned.fasta`.
- **(b) Random-partition RF investigation**: Under NJMerge, random-partition RF dropped below `graft`'s ~0.95–1.00 floor (`NJ random k=2` ranged `0.294–0.836`, median `0.685`; `NJ random k=4` `0.748`; `BME random k=2` median `0.808`), **but remains surprisingly high (0.68–0.81) rather than near 0**. Root cause: `h3n2_qc_aligned.fasta` consists of closely-related seasonal influenza HA sequences with very short internal branches and weak phylogenetic signal on many fine-scale splits; independent NJ/BME subtrees built on uniform random subsamples resolve those noisy splits differently from the full tree (and from one another), and NJMerge is mathematically constrained to preserve every split from every subset tree (hence both high RF when it succeeds, 30k–110k Rule-2 compatibility rejections, and 67–100% failure rates at `k=4,8`). In contrast, `agglomerative` groups closely-related clades together, producing `0` Rule-2 rejections, `0%` failures across all `k=2,4,8`, and `RF = 0.103–0.126` (BME) / `0.161–0.313` (NJ).
- **(c) NJMerge failure rate per cell**:
  - `agglomerative` (`NJ` & `BME`, `k=2,4,8`): **0.0%** (18/18 succeeded).
  - `NJ random`: `k=2` **0.0%** (3/3), `k=4` **66.7%** (1/3), `k=8` **100.0%** (0/3).
  - `BME random`: `k=2` **0.0%** (3/3), `k=4` **100.0%** (0/3), `k=8` **100.0%** (0/3).
- **(d) DM share of baseline time**: With the fast `matmul` kernel, DM dropped from the old 98–99% bottleneck down to **27.13%** of NJ baseline time (`0.080s / 0.302s`) and **2.81%** of BME baseline time (`0.082s / 2.870s`).
- **(e) Cells achieving speedup > 1.05**:
  - **BME `agglomerative` `k=2`**: **1.751x** (1.434x w/spawn) — driven by cutting `worker_build` from `2.787s` to `0.851s`.
  - **BME `agglomerative` `k=4`**: **1.768x** (1.456x w/spawn) — `worker_build = 0.901s` (capped by largest AHC cluster `[252, 40, 139]`).
  - **BME `agglomerative` `k=8`**: **2.715x** (1.624x w/spawn) — `worker_build` drops to `0.319s` (largest cluster `162`) while `merge_core` stays ~`0.632s`.
  - **NJ distributed** did **not** exceed `1.05x` at `n=431` (best `0.557x` at `agglomerative k=2`) because NJMerge itself executes a full `n=431` constrained NJ pass (`0.413s`) whose cost already exceeds unconstrained `n=431` baseline NJ (`0.216s`).

---

## 4. Modified & Added Files

- `thread_env.py` *(new)*: Early BLAS/OpenMP 5-variable thread control before `numpy` import, `os.sched_getaffinity` usable CPU counter, and `threadpoolctl` runtime limit verification.
- `nj_core.py` *(modified)*: Replaced slot-index tie-breaking with stable global taxon-ID ranking + `1e-12` relative tolerance, removed per-step `np.tril_indices` overhead, added `k=1` fast path, and added NJMerge diagnostic counters (`proposals_examined`, `rule1_rejections`, `rule2_rejections`, `compat_checks`) plus `.diagnostics` on `NJMergeFailure`.
- `njmerge.py` *(modified)*: Propagates NJMerge diagnostic counters from `neighbor_joining_core` in `njmerge_with_timings`.
- `reconstruction.py` *(modified)*: Imports `thread_env` first, casts float32 matmul counts to `float64` prior to `diff`/division/clamp/log, makes MAFFT `subprocess` import lazy, and upgrades `align_fasta_with_mafft` cache validation to a SHA256 content-hash sidecar.
- `worker.py` *(modified)*: Imports `thread_env` first, reports `threadpool_info` in `READY`, supports test-only startup delay env var (`Part 6.5`), and asserts `"skbio"` / `"dendropy"` are absent from `sys.modules` before exit.
- `coordinator.py` *(modified)*: Imports `thread_env` first, sorts partition taxon indices into global taxon order (`Part 5.4`), moves `validate_tree_tips` outside `t_end` (`Part 6.3`), verifies coordinator + worker `threadpool_info` against `--blas-threads`, logs usable `cpu_count` + `oversubscribed` warning/flag, records NJMerge diagnostics (including on `MERGE_FAILED`), and asserts `"skbio"` / `"dendropy"` absent from `sys.modules` after the timed region.
- `reference_baselines.py` *(modified)*: Made `skbio` imports lazy inside `run_reference_baseline`.
- `generate_synthetic.py` *(modified)*: Imports `thread_env` first and made `dendropy` import lazy inside `generate_yule_tree`.
- `diagnostics.py` *(modified)*: Imports `thread_env` first.
- `run_experiments.py` *(modified)*: Imports `thread_env` first, adds `partition_sec`, `oversubscribed`, and NJMerge diagnostic columns to trial/summary schemas, writes `thread_info` (coordinator + workers) to `run_metadata.json`, uses `get_usable_cpu_count()`, and runs optional `reference_baseline` after `distributed` sweeps.
- `run_real_world_experiments.py` *(modified)*: Imports `thread_env` first.
- `README.md` *(modified)*: Updated wording per Part 1.5 and added Part 8.2 oversubscription caveat.
- `tests/test_dm_kernel.py`, `tests/test_njmerge.py`, `tests/test_tree_methods_validation.py`, `tests/test_pipeline_integration.py` *(expanded)*: Full 57-test verification suite covering Parts 1–9.

---

## 5. Remaining Risks

1. **High NJMerge failure rate and RF under uniform random partitioning on real H3N2 QC (`k=4, 8`)**: Random partitions on 431 closely-related influenza sequences failed in 67–100% of `k=4, 8` trials (both NJ and BME) and had median RF `0.68–0.81` at `k=2`, because independent subtrees on sparse random subsamples disagree on short, weakly-supported viral branches. Full experiment grids should treat `merge_failure_rate` and `n_trials_success` as primary outcomes alongside RF rather than expecting 100% completion on random `k=8`.
2. **NJ distributed scaling at `n=431`**: Because NJMerge runs an `O(n^3)` constrained NJ pass over all `n` taxa on the coordinator, distributed NJ cannot beat single-machine NJ (`0.30s`) at `n=431` (best `0.54s` for `agglomerative k=2`). Distributed speedups at `n=431` appear only for BME (`1.75x–2.71x` with `agglomerative`), where subtree construction is much more expensive than NJMerge — and note that BME + NJMerge mixes two different criteria (BME workers + NJ-style merge core).
3. **Agglomerative cluster size imbalance**: On `h3n2_qc_aligned.fasta`, UPGMA agglomerative clustering produced imbalanced clusters (`[252, 40, 139]` at `k=4`; `[90, 162, 36, 4, 3, 136]` at `k=8` after merging 1–2 tiny `<3` clusters), which caps parallel worker speedup to the largest cluster (`largest_cluster_fraction = 0.585` at `k=4`, `0.376` at `k=8`).
4. **FastME binary unavailable in this environment**: `fastme` is not installed (`fastme_binary_available: false` in `validation_report.json`), so BME oracle validation was verified against `scikit-bio` `bme + nni(balanced=True)` only (matching or slightly improving balanced-ME tree length on all 3 test cases).
5. **BME baseline timing variance on 431-taxon H3N2**: The 3 baseline BME trials spanned `2.475s–3.214s` (`IQR = 0.369s`, triggering `HIGH_TIME_IQR` at threshold `0.25s`), reflecting host CPU jitter / turbo variance over ~3s Python loops; production runs should keep `--baseline-trials 5` (or higher) and run on a quiet host.
6. **Subtlety in `run_experiments.py` subprocess reference**: `run_experiments.py:213` calls `subprocess.check_output(["git", "rev-parse", "HEAD"])` solely to populate `git_commit` in `run_metadata.json` outside all timed sections.
