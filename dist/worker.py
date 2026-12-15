"""
ZeroMQ DEALER worker subprocess for distributed phylogenetic inference (Phase 2).

Launched by the coordinator via:
    python -m dist.worker --worker-id w0 --port <port> --blas-threads <n>

Design guarantees:
  - `thread_env` is imported FIRST (before numpy) to pin BLAS/OpenMP threads.
  - Receives MsgPack TASK messages containing ascending `global_ids`, raw float64
    `dm` bytes, and `algorithm` ("NJ" or "BME").
  - Leaf labels in transit are decimal global taxon indices ("0", "1", ...).
  - Never reads files, never receives sequences, never imports `skbio` or `dendropy`.
"""

from core import thread_env  # noqa: F401  # MUST precede numpy/scipy imports

import argparse
import gc
import os
import sys
import time
import traceback

import zmq

from dist.protocol import (
    MSG_STOP,
    MSG_TASK,
    decode_ndarray,
    make_error,
    make_ready,
    make_result,
    pack_message,
    unpack_message,
)
from core.nj_core import to_newick
from core.tree_methods import build_bme, build_nj


def run_worker(worker_id: str, port: int, blas_threads: int) -> None:
    tp_info = thread_env.get_threadpool_info()
    thread_env.verify_thread_limit(blas_threads, tp_info)

    # Optional test-only startup delay hook (never set in production runs)
    delay_str = os.environ.get("PHYLO_TEST_WORKER_STARTUP_DELAY_SEC", "").strip()
    if delay_str:
        delay_val = float(delay_str)
        if delay_val > 0:
            time.sleep(delay_val)

    ctx = zmq.Context()
    sock = ctx.socket(zmq.DEALER)
    sock.setsockopt(zmq.IDENTITY, worker_id.encode("utf-8"))
    sock.setsockopt(zmq.LINGER, 0)
    sock.connect(f"tcp://127.0.0.1:{port}")

    try:
        ready_msg = make_ready(
            worker_id=worker_id,
            pid=os.getpid(),
            blas_threads=blas_threads,
            thread_info=tp_info,
        )
        sock.send(pack_message(ready_msg))

        while True:
            raw = sock.recv()
            msg = unpack_message(raw)
            msg_type = msg["type"]

            if msg_type == MSG_STOP:
                break

            if msg_type != MSG_TASK:
                err = make_error(
                    task_id=msg.get("task_id"),
                    message=f"Unexpected message type '{msg_type}' in worker {worker_id}.",
                )
                sock.send(pack_message(err))
                continue

            task_id = int(msg["task_id"])
            try:
                # Test-only fault injection hooks (no-op unless env vars are set)
                if os.environ.get("PHYLO_TEST_WORKER_CRASH_ON_TASK", "") == "1":
                    os._exit(42)
                sleep_task = os.environ.get("PHYLO_TEST_WORKER_SLEEP_ON_TASK_SEC", "").strip()
                if sleep_task:
                    time.sleep(float(sleep_task))

                global_ids = [int(x) for x in msg["global_ids"]]
                if global_ids != sorted(global_ids) or len(global_ids) != len(set(global_ids)):
                    raise ValueError(f"Task {task_id}: global_ids must be strictly ascending.")

                dm = decode_ndarray(msg["dm"], expected_dtype="float64")
                m = len(global_ids)
                if dm.shape != (m, m):
                    raise ValueError(f"Task {task_id}: dm shape {dm.shape} != ({m}, {m}).")

                # Leaf labels in transit are decimal global taxon indices
                index_labels = [str(gid) for gid in global_ids]
                algo = str(msg["algorithm"]).upper()

                # Fix 5: workers run gc.collect() then gc.disable() around compute,
                # and gc.enable() after, identical to coordinator and baseline paths.
                gc.collect()
                gc_was_enabled = gc.isenabled()
                gc.disable()
                try:
                    t_c0 = time.perf_counter()
                    nni_passes = None
                    nni_converged = None
                    if algo == "NJ":
                        tree = build_nj(index_labels, dm)
                    elif algo == "BME":
                        max_passes = msg.get("bme_max_nni_passes")
                        tree, bme_stats = build_bme(
                            index_labels,
                            dm,
                            nni=True,
                            max_nni_passes=max_passes,
                            return_stats=True,
                        )
                        nni_passes = int(bme_stats["nni_passes"])
                        nni_converged = bool(bme_stats["nni_converged"])
                    else:
                        raise ValueError(f"Unsupported algorithm '{algo}'. Expected 'NJ' or 'BME'.")
                    t_c1 = time.perf_counter()

                    t_s0 = time.perf_counter()
                    newick_str = to_newick(tree)
                    t_s1 = time.perf_counter()
                finally:
                    if gc_was_enabled:
                        gc.enable()

                res_msg = make_result(
                    task_id=task_id,
                    newick=newick_str,
                    compute_sec=t_c1 - t_c0,
                    serialize_sec=t_s1 - t_s0,
                    nni_passes=nni_passes,
                    nni_converged=nni_converged,
                )
                sock.send(pack_message(res_msg))
            except Exception as exc:
                err_msg = make_error(
                    task_id=task_id,
                    message=str(exc),
                    tb=traceback.format_exc(),
                )
                sock.send(pack_message(err_msg))
    finally:
        assert "skbio" not in sys.modules, "skbio must never be imported in worker process!"
        assert "dendropy" not in sys.modules, "dendropy must never be imported in worker process!"
        sock.close(linger=0)
        ctx.term()


def main() -> None:
    parser = argparse.ArgumentParser(description="ZeroMQ DEALER phylogenetic worker.")
    parser.add_argument("--worker-id", required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--blas-threads", type=int, default=1)
    args = parser.parse_args()
    run_worker(worker_id=args.worker_id, port=args.port, blas_threads=args.blas_threads)


if __name__ == "__main__":
    main()
