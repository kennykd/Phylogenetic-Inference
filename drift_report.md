# Timing Drift, Memory Leak, and NJMerge Noise Report (R2)

## Hardware & Environment
- **CPU**: `Intel(R) Core(TM) i5-1035G1 CPU @ 1.00GHz`
- **Physical cores**: 4 | **Logical cores**: 8 | **SMT (Hyper-Threading)**: Enabled (`true`)
- **BLAS threads**: `1` (`OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `NUMEXPR_NUM_THREADS=1`, `VECLIB_MAXIMUM_THREADS=1`)
- **Dataset**: `h3n2_qc_aligned.fasta` (431 taxa, 1,701 aligned sites, JC69, `matmul` DM kernel)
- **Protocol**: 1 unlogged warm-up + 15 measured trials per condition, with zero-overhead timing (`time.perf_counter()`), RSS (`/proc/self/status`), CPU frequency (`/sys/devices/system/cpu/cpu*/cpufreq/scaling_cur_freq`), and GC generation counts (`gc.get_count()`). Memory leak auditing (`tracemalloc`) was run in a separate post-timing step because active `tracemalloc` hooks slow Python-loop BME by ~18× (`3.0s -> 55s`).

## Summary Table (`drift_trials.csv`)

| Condition | n | Median (s) | Mean (s) | Std (s) | IQR (s) | CV (%) | Min–Max (s) | Spearman ρ (p) | Last-5 / First-5 Med | RSS Δ (MB) | Freq Med First-5 -> Last-5 (MHz) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `baseline_nj_1proc` | 15 | 0.3997 | 0.4017 | 0.0151 | 0.0182 | 3.77% | 0.3783–0.4374 | +0.1893 (0.499) | 1.0275× | +0.059 | 1677.6 -> 1668.6 |
| `baseline_bme_1proc` | 15 | 2.7266 | 2.8078 | 0.2600 | 0.1536 | 9.26% | 2.5632–3.5841 | −0.5143 (0.050) | 0.9455× | +0.016 | 1393.2 -> 1703.9 |
| `baseline_bme_1proc_gc` | 15 | 2.7073 | 2.7920 | 0.2575 | 0.1665 | 9.22% | 2.5523–3.4152 | +0.3857 (0.156) | 1.0609× | 0.000 | 2074.9 -> 2274.0 |
| `baseline_bme_fresh_proc` | 15 | 2.8130 | 2.9274 | 0.3468 | 0.3011 | 11.85% | 2.5808–3.8604 | +0.2250 (0.420) | 1.1023× | +0.008 | 1767.0 -> 1910.1 |
| `njmerge_ahc_k8_repeat` | 15 | 0.7686 | 0.7937 | 0.0718 | 0.0506 | 9.04% | 0.7232–1.0009 | −0.4250 (0.114) | 0.9464× | +0.317 | 1724.2 -> 1957.3 |

## Memory Leak & State Growth Audit
- **Process RSS**: Flat across all 15 repeated trials in every condition (`baseline_bme_1proc_gc` RSS remained `114.102 MB` across all 15 trials, Δ = `0.000 MB`; `baseline_bme_1proc` Δ = `+0.016 MB`; `baseline_nj_1proc` Δ = `+0.059 MB`).
- **Dedicated `tracemalloc` audit (after `gc.collect()`)**:
  - 3 consecutive baseline NJ runs: net traced memory delta = **+160 bytes** (zero leak).
  - 1 consecutive baseline BME run (post-warmup): net traced memory delta = **+32 bytes** (zero leak).
- **Module-level state**: Audited `nj_core.py`, `njmerge.py`, `tree_methods.py`, `reconstruction.py`, `coordinator.py` — no growing caches or global lists exist between trials.
- **Identical NJMerge determinism**: All 15 repeats of `njmerge_ahc_k8_repeat` (`cluster_sizes=[90, 162, 36, 4, 3, 136]`) produced bit-identical Newick strings.

## Root Cause of Runtime Variance & Mitigation
1. **No software leak or GC-induced monotonic drift**: Comparing single-process (`2.727s`, CV `9.26%`), single-process with explicit `gc.collect()` (`2.707s`, CV `9.22%`), and fresh-process-per-trial (`2.813s`, CV `11.85%`) shows statistically indistinguishable medians and spreads, with Spearman correlation changing sign across runs (`−0.51` in `1proc`, `+0.39` in `1proc_gc`, `+0.23` in `fresh_proc`).
2. **Hardware DVFS / Turbo-Boost thermal envelope**: On this 15W laptop CPU (`i5-1035G1`, 1.0 GHz base / 3.6 GHz turbo), instantaneous clock frequency fluctuates across `565–2812 MHz` during sustained single-core bursts, producing ~9–12% trial-to-trial runtime variation (CV `9.04%` even on identical deterministic `njmerge_ahc_k8_repeat` calls).
3. **Mitigation implemented (`--interleave-trials`, default ON)**: `run_experiments.py` now executes all trials round-robin across baseline and distributed configurations (`trial_order_index` logged per row) so any slow thermal/frequency wave affects all cells symmetrically rather than biasing sequential blocks.
4. **Physical-core oversubscription tracking**: `run_metadata_2.json` records `cpu_model`, `physical_cores=4`, `logical_cores=8`, `smt_enabled=true`, and both trial and summary CSVs record `oversubscribed_physical` (`k > 4`, which flags `k=8` even though `k <= logical_cores=8`).
