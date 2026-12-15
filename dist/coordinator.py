"""
Distributed ZeroMQ ROUTER coordinator and serial-subsets control (Phases 2 & 3).

Execution modes (D6):
  - "parallel": Spawns k_nominal worker subprocesses (`python -m dist.worker`),
    communicates over ZeroMQ ROUTER <-> DEALER with MsgPack payloads (no shared
    files), and merges constraint subtrees with NJMerge.
  - "serial-subsets": Exact same code path, slicing, and Newick round trip
    executed sequentially in-process without workers (control for speedup
    decomposition).

Exact Phase 3 timing contract:
  - Clock: `time.perf_counter()` read in the coordinator process ONLY.
  - Prepared outside timers: FASTA parsing, uint8 encoding, reference loading,
    worker spawn & READY (`T_spawn`).
  - `gc.collect()` called immediately before `t0`.
  - Timed stages (`t0 -> t1`):
      S1 (`t_dm`):           serial global distance matrix from uint8 codes
      S2 (`t_partition`):    random or agglomerative partitioning
      S3 (`t_send`):         slice, pack, and send all TASK messages
      S4 (`t_wait`):         wait from last send until last RESULT arrives
                             (in serial-subsets: sequential slice + build + Newick)
      S5 (`t_parse`):        parse subtree Newicks & remap decimal IDs to taxa
      S6 (`t_merge`):        NJMerge core (`neighbor_joining_core` with constraints)
      S7 (`t_final_newick`): serialize final merged tree to Newick string
  - `t1` read immediately after `final_newick` exists in coordinator memory.
  - `t_other = T_pipeline - sum(S1..S7)`; if `abs(t_other) > 0.02 * T_pipeline`,
    status becomes `INVALID_OUTPUT` with reason `"timing"`.
  - Excluded from all timers: STOP & worker shutdown, tip validation, binary
    topology check, constraint-satisfaction check, RF scoring, logging, file I/O.
"""

import gc
import os
import subprocess
import sys
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np
import zmq

from benchmark.timing import (
    StageTimings,
    build_stage_timings,
    compute_dm_from_codes,
    compute_worker_diagnostics,
)
from dist.partition import PartitionResult, partition_taxa, validate_partition
from dist.protocol import (
    MSG_ERROR,
    MSG_READY,
    MSG_RESULT,
    make_stop,
    make_task,
    pack_message,
    unpack_message,
)
from evaluation.rf import check_constraints_satisfied
from evaluation.trees import is_unrooted_binary
from core.nj_core import (
    InvalidOutputError,
    NJMergeFailure,
    TreeStruct,
    from_newick,
    neighbor_joining_core,
    to_newick,
)
from core import thread_env
from core.tree_methods import build_bme, build_nj, validate_tree_tips


STATUS_SUCCESS = "SUCCESS"
STATUS_MERGE_FAILED = "MERGE_FAILED"
STATUS_WORKER_ERROR = "WORKER_ERROR"
STATUS_TIMEOUT = "TIMEOUT"
STATUS_INVALID_OUTPUT = "INVALID_OUTPUT"
STATUS_ERROR = "ERROR"


@dataclass
class PipelineRunResult:
    status: str
    error_message: str
    execution_mode: str
    algorithm: str
    strategy: str
    k_nominal: int
    effective_k: int
    cluster_sizes_premerge: List[int]
    cluster_sizes: List[int]
    newick: Optional[str]
    timings: StageTimings
    bytes_sent: int
    bytes_received: int
    worker_diagnostics: Dict[str, Optional[float]]
    njmerge_diagnostics: Dict[str, Any]
    n_tips_output: int
    nni_passes_max: Optional[int]
    nni_converged: Optional[bool]
    constraints_satisfied: Optional[bool]
    worker_thread_info: List[Dict[str, Any]] = field(default_factory=list)


def _zero_timings(t_spawn: float = 0.0) -> StageTimings:
    return build_stage_timings(
        t_pipeline=0.0,
        t_dm=0.0,
        t_partition=0.0,
        t_send=0.0,
        t_wait=0.0,
        t_parse=0.0,
        t_merge=0.0,
        t_final_newick=0.0,
        t_spawn=t_spawn,
    )


def _remap_decimal_tips(tree: TreeStruct, taxa: List[str]) -> TreeStruct:
    """Remaps decimal global index tip labels ('0', '1', ...) back to real taxon names."""
    return TreeStruct(
        tip_names=[taxa[int(lbl)] for lbl in tree.tip_names],
        parent=tree.parent,
        children=tree.children,
        branch_lengths=tree.branch_lengths,
        root=tree.root,
    )


def _post_validate_output(
    *,
    final_newick: Optional[str],
    merged_tree: Optional[TreeStruct],
    taxa: List[str],
    part: PartitionResult,
    subset_newicks_named: List[str],
    timings: StageTimings,
) -> tuple[str, str, int, Optional[bool]]:
    """
    Post-timer validation (Phase 3 & Phase 6 — strictly OUTSIDE t0..t1):
      1. Timing gap check: abs(t_other) <= 2% of T_pipeline
      2. Partition disjointness & full coverage
      3. Output tip set == input taxa & unrooted binary topology
      4. Constraints satisfied (merged tree restricted to each subset has RF == 0)
    """
    if not timings.is_timing_valid():
        return (
            STATUS_INVALID_OUTPUT,
            f"timing: t_other={timings.t_other:.6f}s exceeds max(2% of T_pipeline, 3 ms)",
            0,
            None,
        )

    if final_newick is None or merged_tree is None:
        return STATUS_INVALID_OUTPUT, "missing final tree output", 0, None

    try:
        validate_partition(part.subsets, len(taxa))
        validate_tree_tips(merged_tree, taxa)
        if not is_unrooted_binary(merged_tree):
            raise InvalidOutputError("Merged output tree is not unrooted binary.")
    except Exception as exc:
        return STATUS_INVALID_OUTPUT, str(exc), 0, False

    constraints_ok = check_constraints_satisfied(final_newick, subset_newicks_named)
    if not constraints_ok:
        return (
            STATUS_INVALID_OUTPUT,
            "constraints_satisfied=False: merged tree violated one or more subset constraint trees.",
            merged_tree.n_tips,
            False,
        )

    return STATUS_SUCCESS, "", merged_tree.n_tips, True


def _reap_workers(
    router: zmq.Socket,
    ctx: zmq.Context,
    procs: List[subprocess.Popen],
    ready_identities: List[bytes],
) -> None:
    """
    Guaranteed cleanup after every run (success, failure, crash, or timeout):
    send STOP, wait/terminate/kill/reap all workers, close sockets, assert no
    worker process remains alive.
    """
    stop_bytes = pack_message(make_stop())
    for wid in ready_identities:
        try:
            router.send_multipart([wid, stop_bytes], flags=zmq.NOBLOCK)
        except Exception:
            pass

    deadline = time.monotonic() + 3.0
    for proc in procs:
        remaining = max(0.0, deadline - time.monotonic())
        if proc.poll() is None:
            try:
                proc.wait(timeout=remaining)
            except subprocess.TimeoutExpired:
                pass

    for proc in procs:
        if proc.poll() is None:
            try:
                proc.terminate()
            except Exception:
                pass

    term_deadline = time.monotonic() + 2.0
    for proc in procs:
        remaining = max(0.0, term_deadline - time.monotonic())
        if proc.poll() is None:
            try:
                proc.wait(timeout=remaining)
            except subprocess.TimeoutExpired:
                try:
                    proc.kill()
                except Exception:
                    pass
                proc.wait(timeout=5.0)

    # Close pipes to avoid ResourceWarning
    for proc in procs:
        if proc.stdout is not None:
            try:
                proc.stdout.close()
            except Exception:
                pass
        if proc.stderr is not None:
            try:
                proc.stderr.close()
            except Exception:
                pass

    try:
        router.close(linger=0)
    finally:
        ctx.term()

    alive = [p.pid for p in procs if p.poll() is None]
    assert not alive, f"Stray worker processes remained after cleanup: {alive}"


def run_distributed(
    *,
    taxa: List[str],
    codes: np.ndarray,
    k_nominal: int,
    algorithm: str,
    strategy: str,
    seed: int = 42,
    distance_model: str = "jc69",
    dm_kernel: str = "matmul",
    min_cluster_size: int = 3,
    blas_threads: int = 1,
    bme_max_nni_passes: Optional[int] = None,
    timeout_sec: float = 900.0,
    spawn_timeout_sec: float = 60.0,
    extra_worker_env: Optional[Dict[str, str]] = None,
) -> PipelineRunResult:
    """
    Runs the ZeroMQ distributed divide-and-conquer pipeline (execution_mode="parallel").
    """
    algo = algorithm.strip().upper()
    if algo not in ("NJ", "BME"):
        raise ValueError(f"Unsupported algorithm '{algorithm}'. Expected 'NJ' or 'BME'.")
    if k_nominal < 1:
        raise ValueError(f"k_nominal must be >= 1, got {k_nominal}.")

    blas_env = thread_env.apply_blas_thread_env(blas_threads)
    thread_env.apply_blas_thread_env(blas_threads)
    coord_tp = thread_env.get_threadpool_info()
    thread_env.verify_thread_limit(blas_threads, coord_tp)

    worker_env = os.environ.copy()
    worker_env.update(blas_env)
    if extra_worker_env:
        worker_env.update(extra_worker_env)

    ctx = zmq.Context()
    router = ctx.socket(zmq.ROUTER)
    router.setsockopt(zmq.LINGER, 0)
    port = router.bind_to_random_port("tcp://127.0.0.1")

    procs: List[subprocess.Popen] = []
    ready_identities: List[bytes] = []
    worker_thread_info: List[Dict[str, Any]] = []
    t_spawn = 0.0

    try:
        # --- T_spawn: just before first Popen to last READY (OUTSIDE t0..t1) ---
        t_spawn0 = time.perf_counter()
        for i in range(k_nominal):
            wid = f"w{i}"
            proc = subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "dist.worker",
                    "--worker-id",
                    wid,
                    "--port",
                    str(port),
                    "--blas-threads",
                    str(blas_threads),
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env=worker_env,
            )
            procs.append(proc)

        poller = zmq.Poller()
        poller.register(router, zmq.POLLIN)
        spawn_deadline = time.perf_counter() + spawn_timeout_sec

        while len(ready_identities) < k_nominal:
            # Check for early worker crash
            for idx_p, proc in enumerate(procs):
                rc = proc.poll()
                if rc is not None:
                    err_out = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
                    return PipelineRunResult(
                        status=STATUS_WORKER_ERROR,
                        error_message=f"Worker w{idx_p} exited during startup with code {rc}: {err_out.strip()}",
                        execution_mode="parallel",
                        algorithm=algo,
                        strategy=strategy,
                        k_nominal=k_nominal,
                        effective_k=0,
                        cluster_sizes_premerge=[],
                        cluster_sizes=[],
                        newick=None,
                        timings=_zero_timings(time.perf_counter() - t_spawn0),
                        bytes_sent=0,
                        bytes_received=0,
                        worker_diagnostics=compute_worker_diagnostics([], 0.0, 0),
                        njmerge_diagnostics={},
                        n_tips_output=0,
                        nni_passes_max=None,
                        nni_converged=None,
                        constraints_satisfied=None,
                        worker_thread_info=worker_thread_info,
                    )
            rem_ms = int(max(0.0, (spawn_deadline - time.perf_counter()) * 1000.0))
            if rem_ms <= 0:
                return PipelineRunResult(
                    status=STATUS_TIMEOUT,
                    error_message=f"Timed out waiting for {k_nominal} workers to send READY ({len(ready_identities)} ready).",
                    execution_mode="parallel",
                    algorithm=algo,
                    strategy=strategy,
                    k_nominal=k_nominal,
                    effective_k=0,
                    cluster_sizes_premerge=[],
                    cluster_sizes=[],
                    newick=None,
                    timings=_zero_timings(time.perf_counter() - t_spawn0),
                    bytes_sent=0,
                    bytes_received=0,
                    worker_diagnostics=compute_worker_diagnostics([], 0.0, 0),
                    njmerge_diagnostics={},
                    n_tips_output=0,
                    nni_passes_max=None,
                    nni_converged=None,
                    constraints_satisfied=None,
                    worker_thread_info=worker_thread_info,
                )
            events = dict(poller.poll(min(100, rem_ms)))
            if router in events:
                w_id, raw = router.recv_multipart()
                msg = unpack_message(raw)
                if msg["type"] == MSG_READY:
                    ready_identities.append(w_id)
                    worker_thread_info.append(
                        {
                            "worker_id": msg["worker_id"],
                            "pid": msg["pid"],
                            "blas_threads": msg["blas_threads"],
                            "thread_info": msg.get("thread_info", []),
                        }
                    )
                elif msg["type"] == MSG_ERROR:
                    return PipelineRunResult(
                        status=STATUS_WORKER_ERROR,
                        error_message=f"Worker error during startup: {msg.get('message')}",
                        execution_mode="parallel",
                        algorithm=algo,
                        strategy=strategy,
                        k_nominal=k_nominal,
                        effective_k=0,
                        cluster_sizes_premerge=[],
                        cluster_sizes=[],
                        newick=None,
                        timings=_zero_timings(time.perf_counter() - t_spawn0),
                        bytes_sent=0,
                        bytes_received=0,
                        worker_diagnostics=compute_worker_diagnostics([], 0.0, 0),
                        njmerge_diagnostics={},
                        n_tips_output=0,
                        nni_passes_max=None,
                        nni_converged=None,
                        constraints_satisfied=None,
                        worker_thread_info=worker_thread_info,
                    )

        # Deterministic worker ordering: w0, w1, ..., w{k-1}
        ready_identities.sort(key=lambda b: int(b.decode("utf-8")[1:]))
        t_spawn1 = time.perf_counter()
        t_spawn = t_spawn1 - t_spawn0

        # --- Phase 3 & Fix 5: gc.collect() immediately before t0; gc.disable() during t0..t1 ---
        gc.collect()
        gc_was_enabled = gc.isenabled()
        gc.disable()

        bytes_sent = 0
        bytes_received = 0
        results_by_task: Dict[int, Dict[str, Any]] = {}
        njmerge_diag: Dict[str, Any] = {}
        merged_tree: Optional[TreeStruct] = None
        final_newick: Optional[str] = None
        part: Optional[PartitionResult] = None
        subset_newicks_named: List[str] = []

        # Exact distributed timer start (t0)
        t0 = time.perf_counter()

        # S1: Distance matrix (serial in coordinator from pre-encoded uint8 codes)
        t_s1_0 = time.perf_counter()
        dm = compute_dm_from_codes(codes, model=distance_model, kernel=dm_kernel)
        t_s1_1 = time.perf_counter()

        # S2: Partition
        t_s2_0 = time.perf_counter()
        part = partition_taxa(
            dm,
            k=k_nominal,
            strategy=strategy,
            seed=seed,
            min_cluster_size=min_cluster_size,
        )
        t_s2_1 = time.perf_counter()

        # S3: Slice, pack, and send all TASKs (surplus workers remain idle if effective_k < k_nominal)
        t_s3_0 = time.perf_counter()
        n_tasks = part.effective_k
        assigned_worker_indices = list(range(n_tasks))
        for task_id, gids in enumerate(part.subsets):
            sub_dm = np.ascontiguousarray(dm[np.ix_(gids, gids)], dtype=np.float64)
            task_msg = make_task(
                task_id=task_id,
                global_ids=gids,
                dm=sub_dm,
                algorithm=algo,
                bme_max_nni_passes=bme_max_nni_passes,
            )
            payload = pack_message(task_msg)
            router.send_multipart([ready_identities[task_id], payload])
            bytes_sent += len(payload)
        t_s3_1 = time.perf_counter()

        # S4: Wait until every RESULT is received (last send to last RESULT)
        t_s4_0 = t_s3_1
        run_deadline = t0 + timeout_sec
        worker_err_msg: Optional[str] = None
        timed_out = False

        while len(results_by_task) < n_tasks:
            # Check for worker process crashes among active workers
            crashed_msg = None
            for w_idx in assigned_worker_indices:
                rc = procs[w_idx].poll()
                if rc is not None and w_idx not in results_by_task:
                    stderr_txt = ""
                    if procs[w_idx].stderr is not None:
                        try:
                            stderr_txt = procs[w_idx].stderr.read().decode("utf-8", errors="replace").strip()
                        except Exception:
                            pass
                    crashed_msg = f"Worker w{w_idx} crashed with exit code {rc}" + (
                        f": {stderr_txt}" if stderr_txt else ""
                    )
                    break
            if crashed_msg is not None:
                worker_err_msg = crashed_msg
                break

            rem_sec = run_deadline - time.perf_counter()
            if rem_sec <= 0.0:
                timed_out = True
                break

            events = dict(poller.poll(min(50, int(rem_sec * 1000.0) + 1)))
            if router in events:
                _w_id, raw = router.recv_multipart()
                bytes_received += len(raw)
                msg = unpack_message(raw)
                if msg["type"] == MSG_RESULT:
                    results_by_task[int(msg["task_id"])] = msg
                elif msg["type"] == MSG_ERROR:
                    worker_err_msg = f"Worker error on task {msg.get('task_id')}: {msg.get('message')}"
                    break
        t_s4_1 = time.perf_counter()

        if timed_out or worker_err_msg is not None:
            t_fail = time.perf_counter()
            timings_fail = build_stage_timings(
                t_pipeline=t_fail - t0,
                t_dm=t_s1_1 - t_s1_0,
                t_partition=t_s2_1 - t_s2_0,
                t_send=t_s3_1 - t_s3_0,
                t_wait=t_s4_1 - t_s4_0,
                t_parse=0.0,
                t_merge=0.0,
                t_final_newick=0.0,
                t_spawn=t_spawn,
            )
            return PipelineRunResult(
                status=STATUS_TIMEOUT if timed_out else STATUS_WORKER_ERROR,
                error_message=(
                    f"Run exceeded per-run timeout ({timeout_sec:.1f}s)."
                    if timed_out
                    else str(worker_err_msg)
                ),
                execution_mode="parallel",
                algorithm=algo,
                strategy=strategy,
                k_nominal=k_nominal,
                effective_k=part.effective_k,
                cluster_sizes_premerge=part.cluster_sizes_premerge,
                cluster_sizes=part.cluster_sizes,
                newick=None,
                timings=timings_fail,
                bytes_sent=bytes_sent,
                bytes_received=bytes_received,
                worker_diagnostics=compute_worker_diagnostics([], t_s4_1 - t_s4_0, part.effective_k),
                njmerge_diagnostics={},
                n_tips_output=0,
                nni_passes_max=None,
                nni_converged=None,
                constraints_satisfied=None,
                worker_thread_info=worker_thread_info,
            )

        # S5: Unpack and parse subtree Newicks (deterministic task_id order)
        t_s5_0 = time.perf_counter()
        constraint_trees: List[TreeStruct] = []
        compute_secs: List[float] = []
        nni_passes_list: List[int] = []
        nni_conv_list: List[bool] = []
        for task_id in range(n_tasks):
            res_msg = results_by_task[task_id]
            compute_secs.append(float(res_msg["compute_sec"]))
            if res_msg.get("nni_passes") is not None:
                nni_passes_list.append(int(res_msg["nni_passes"]))
            if res_msg.get("nni_converged") is not None:
                nni_conv_list.append(bool(res_msg["nni_converged"]))
            parsed_idx_tree = from_newick(res_msg["newick"])
            constraint_trees.append(_remap_decimal_tips(parsed_idx_tree, taxa))
        t_s5_1 = time.perf_counter()

        # S6: NJMerge core
        t_s6_0 = time.perf_counter()
        merge_failed_exc: Optional[NJMergeFailure] = None
        try:
            merged_tree = neighbor_joining_core(
                taxa,
                dm,
                constraints=constraint_trees,
                diagnostics=njmerge_diag,
            )
        except NJMergeFailure as exc:
            merge_failed_exc = exc
            if exc.diagnostics:
                njmerge_diag.update(exc.diagnostics)
        t_s6_1 = time.perf_counter()

        if merge_failed_exc is not None:
            t1_fail = time.perf_counter()
            timings_mf = build_stage_timings(
                t_pipeline=t1_fail - t0,
                t_dm=t_s1_1 - t_s1_0,
                t_partition=t_s2_1 - t_s2_0,
                t_send=t_s3_1 - t_s3_0,
                t_wait=t_s4_1 - t_s4_0,
                t_parse=t_s5_1 - t_s5_0,
                t_merge=t_s6_1 - t_s6_0,
                t_final_newick=0.0,
                t_spawn=t_spawn,
            )
            return PipelineRunResult(
                status=STATUS_MERGE_FAILED,
                error_message=str(merge_failed_exc),
                execution_mode="parallel",
                algorithm=algo,
                strategy=strategy,
                k_nominal=k_nominal,
                effective_k=part.effective_k,
                cluster_sizes_premerge=part.cluster_sizes_premerge,
                cluster_sizes=part.cluster_sizes,
                newick=None,
                timings=timings_mf,
                bytes_sent=bytes_sent,
                bytes_received=bytes_received,
                worker_diagnostics=compute_worker_diagnostics(compute_secs, t_s4_1 - t_s4_0, part.effective_k),
                njmerge_diagnostics=njmerge_diag,
                n_tips_output=0,
                nni_passes_max=max(nni_passes_list) if nni_passes_list else None,
                nni_converged=all(nni_conv_list) if nni_conv_list else None,
                constraints_satisfied=None,
                worker_thread_info=worker_thread_info,
            )

        # S7: Final Newick string serialization
        t_s7_0 = time.perf_counter()
        assert merged_tree is not None
        final_newick = to_newick(merged_tree)
        t_s7_1 = time.perf_counter()

        # Exact distributed timer end (t1): immediately after final Newick exists in memory
        t1 = time.perf_counter()
        if gc_was_enabled:
            gc.enable()

        # --- EVERYTHING BELOW IS OUTSIDE TIMERS ---
        assert "skbio" not in sys.modules, "skbio must not be imported in coordinator!"
        assert "dendropy" not in sys.modules, "dendropy must not be imported in coordinator!"

        timings = build_stage_timings(
            t_pipeline=t1 - t0,
            t_dm=t_s1_1 - t_s1_0,
            t_partition=t_s2_1 - t_s2_0,
            t_send=t_s3_1 - t_s3_0,
            t_wait=t_s4_1 - t_s4_0,
            t_parse=t_s5_1 - t_s5_0,
            t_merge=t_s6_1 - t_s6_0,
            t_final_newick=t_s7_1 - t_s7_0,
            t_spawn=t_spawn,
        )
        subset_newicks_named = [to_newick(ct) for ct in constraint_trees]
        status, err_msg, n_tips_out, constraints_ok = _post_validate_output(
            final_newick=final_newick,
            merged_tree=merged_tree,
            taxa=taxa,
            part=part,
            subset_newicks_named=subset_newicks_named,
            timings=timings,
        )

        return PipelineRunResult(
            status=status,
            error_message=err_msg,
            execution_mode="parallel",
            algorithm=algo,
            strategy=strategy,
            k_nominal=k_nominal,
            effective_k=part.effective_k,
            cluster_sizes_premerge=part.cluster_sizes_premerge,
            cluster_sizes=part.cluster_sizes,
            newick=final_newick if status == STATUS_SUCCESS else None,
            timings=timings,
            bytes_sent=bytes_sent,
            bytes_received=bytes_received,
            worker_diagnostics=compute_worker_diagnostics(compute_secs, t_s4_1 - t_s4_0, part.effective_k),
            njmerge_diagnostics=njmerge_diag,
            n_tips_output=n_tips_out,
            nni_passes_max=max(nni_passes_list) if nni_passes_list else None,
            nni_converged=all(nni_conv_list) if nni_conv_list else None,
            constraints_satisfied=constraints_ok,
            worker_thread_info=worker_thread_info,
        )
    except Exception as exc:
        return PipelineRunResult(
            status=STATUS_ERROR,
            error_message=str(exc),
            execution_mode="parallel",
            algorithm=algo,
            strategy=strategy,
            k_nominal=k_nominal,
            effective_k=0,
            cluster_sizes_premerge=[],
            cluster_sizes=[],
            newick=None,
            timings=_zero_timings(t_spawn),
            bytes_sent=0,
            bytes_received=0,
            worker_diagnostics=compute_worker_diagnostics([], 0.0, 0),
            njmerge_diagnostics={},
            n_tips_output=0,
            nni_passes_max=None,
            nni_converged=None,
            constraints_satisfied=None,
            worker_thread_info=worker_thread_info,
        )
    finally:
        if not gc.isenabled():
            gc.enable()
        _reap_workers(router, ctx, procs, ready_identities)


def run_serial_subsets(
    *,
    taxa: List[str],
    codes: np.ndarray,
    k_nominal: int,
    algorithm: str,
    strategy: str,
    seed: int = 42,
    distance_model: str = "jc69",
    dm_kernel: str = "matmul",
    min_cluster_size: int = 3,
    blas_threads: int = 1,
    bme_max_nni_passes: Optional[int] = None,
) -> PipelineRunResult:
    """
    Serial-subsets control (D6 & Phase 3): exact same partitioning, sub-matrix
    slicing, decimal-index Newick round trip, and NJMerge core as `run_distributed`,
    executed sequentially in-process without ZeroMQ workers (`T_spawn = 0.0`).
    """
    algo = algorithm.strip().upper()
    if algo not in ("NJ", "BME"):
        raise ValueError(f"Unsupported algorithm '{algorithm}'. Expected 'NJ' or 'BME'.")
    if k_nominal < 1:
        raise ValueError(f"k_nominal must be >= 1, got {k_nominal}.")

    thread_env.apply_blas_thread_env(blas_threads)
    coord_tp = thread_env.get_threadpool_info()
    thread_env.verify_thread_limit(blas_threads, coord_tp)

    # Phase 3 & Fix 5: gc.collect() immediately before t0; gc.disable() during t0..t1
    gc.collect()
    gc_was_enabled = gc.isenabled()
    gc.disable()

    njmerge_diag: Dict[str, Any] = {}
    compute_secs: List[float] = []
    nni_passes_list: List[int] = []
    nni_conv_list: List[bool] = []
    sub_index_newicks: List[str] = []

    try:
        # Exact serial-subsets timer start (t0)
        t0 = time.perf_counter()

        # S1: Distance matrix
        t_s1_0 = time.perf_counter()
        dm = compute_dm_from_codes(codes, model=distance_model, kernel=dm_kernel)
        t_s1_1 = time.perf_counter()

        # S2: Partition
        t_s2_0 = time.perf_counter()
        part = partition_taxa(
            dm,
            k=k_nominal,
            strategy=strategy,
            seed=seed,
            min_cluster_size=min_cluster_size,
        )
        t_s2_1 = time.perf_counter()

        # S3/S4: In-process sequential slicing, tree build, and Newick serialization (same round trip)
        t_s3_0 = time.perf_counter()
        sub_dms: List[tuple[List[int], np.ndarray]] = [
            (gids, np.ascontiguousarray(dm[np.ix_(gids, gids)], dtype=np.float64))
            for gids in part.subsets
        ]
        t_s3_1 = time.perf_counter()

        t_s4_0 = t_s3_1
        for gids, sub_dm in sub_dms:
            index_labels = [str(gid) for gid in gids]
            tc0 = time.perf_counter()
            if algo == "NJ":
                st = build_nj(index_labels, sub_dm)
            else:
                st, bme_stats = build_bme(
                    index_labels,
                    sub_dm,
                    nni=True,
                    max_nni_passes=bme_max_nni_passes,
                    return_stats=True,
                )
                nni_passes_list.append(int(bme_stats["nni_passes"]))
                nni_conv_list.append(bool(bme_stats["nni_converged"]))
            tc1 = time.perf_counter()
            compute_secs.append(tc1 - tc0)
            sub_index_newicks.append(to_newick(st))
        t_s4_1 = time.perf_counter()

        # S5: Parse subtree Newicks & remap decimal IDs to real taxa
        t_s5_0 = time.perf_counter()
        constraint_trees: List[TreeStruct] = [
            _remap_decimal_tips(from_newick(nw), taxa) for nw in sub_index_newicks
        ]
        t_s5_1 = time.perf_counter()

        # S6: NJMerge core
        t_s6_0 = time.perf_counter()
        merge_failed_exc: Optional[NJMergeFailure] = None
        merged_tree: Optional[TreeStruct] = None
        try:
            merged_tree = neighbor_joining_core(
                taxa,
                dm,
                constraints=constraint_trees,
                diagnostics=njmerge_diag,
            )
        except NJMergeFailure as exc:
            merge_failed_exc = exc
            if exc.diagnostics:
                njmerge_diag.update(exc.diagnostics)
        t_s6_1 = time.perf_counter()

        if merge_failed_exc is not None:
            t1_fail = time.perf_counter()
            timings_mf = build_stage_timings(
                t_pipeline=t1_fail - t0,
                t_dm=t_s1_1 - t_s1_0,
                t_partition=t_s2_1 - t_s2_0,
                t_send=t_s3_1 - t_s3_0,
                t_wait=t_s4_1 - t_s4_0,
                t_parse=t_s5_1 - t_s5_0,
                t_merge=t_s6_1 - t_s6_0,
                t_final_newick=0.0,
                t_spawn=0.0,
            )
            return PipelineRunResult(
                status=STATUS_MERGE_FAILED,
                error_message=str(merge_failed_exc),
                execution_mode="serial-subsets",
                algorithm=algo,
                strategy=strategy,
                k_nominal=k_nominal,
                effective_k=part.effective_k,
                cluster_sizes_premerge=part.cluster_sizes_premerge,
                cluster_sizes=part.cluster_sizes,
                newick=None,
                timings=timings_mf,
                bytes_sent=0,
                bytes_received=0,
                worker_diagnostics=compute_worker_diagnostics(compute_secs, t_s4_1 - t_s4_0, part.effective_k),
                njmerge_diagnostics=njmerge_diag,
                n_tips_output=0,
                nni_passes_max=max(nni_passes_list) if nni_passes_list else None,
                nni_converged=all(nni_conv_list) if nni_conv_list else None,
                constraints_satisfied=None,
            )

        # S7: Final Newick string serialization
        t_s7_0 = time.perf_counter()
        assert merged_tree is not None
        final_newick = to_newick(merged_tree)
        t_s7_1 = time.perf_counter()

        # Exact serial-subsets timer end (t1)
        t1 = time.perf_counter()
    finally:
        if gc_was_enabled:
            gc.enable()

    # --- EVERYTHING BELOW IS OUTSIDE TIMERS ---
    assert "skbio" not in sys.modules, "skbio must not be imported during serial-subsets!"
    assert "dendropy" not in sys.modules, "dendropy must not be imported during serial-subsets!"

    timings = build_stage_timings(
        t_pipeline=t1 - t0,
        t_dm=t_s1_1 - t_s1_0,
        t_partition=t_s2_1 - t_s2_0,
        t_send=t_s3_1 - t_s3_0,
        t_wait=t_s4_1 - t_s4_0,
        t_parse=t_s5_1 - t_s5_0,
        t_merge=t_s6_1 - t_s6_0,
        t_final_newick=t_s7_1 - t_s7_0,
        t_spawn=0.0,
    )
    subset_newicks_named = [to_newick(ct) for ct in constraint_trees]
    status, err_msg, n_tips_out, constraints_ok = _post_validate_output(
        final_newick=final_newick,
        merged_tree=merged_tree,
        taxa=taxa,
        part=part,
        subset_newicks_named=subset_newicks_named,
        timings=timings,
    )

    return PipelineRunResult(
        status=status,
        error_message=err_msg,
        execution_mode="serial-subsets",
        algorithm=algo,
        strategy=strategy,
        k_nominal=k_nominal,
        effective_k=part.effective_k,
        cluster_sizes_premerge=part.cluster_sizes_premerge,
        cluster_sizes=part.cluster_sizes,
        newick=final_newick if status == STATUS_SUCCESS else None,
        timings=timings,
        bytes_sent=0,
        bytes_received=0,
        worker_diagnostics=compute_worker_diagnostics(compute_secs, t_s4_1 - t_s4_0, part.effective_k),
        njmerge_diagnostics=njmerge_diag,
        n_tips_output=n_tips_out,
        nni_passes_max=max(nni_passes_list) if nni_passes_list else None,
        nni_converged=all(nni_conv_list) if nni_conv_list else None,
        constraints_satisfied=constraints_ok,
    )
