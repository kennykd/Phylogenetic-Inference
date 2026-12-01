"""
ZeroMQ DEALER worker process for distributed phylogenetic inference.

Supports reusing the same OS worker process across two sequential phases within
a trial (no second spawn):
  1. DM_TASK -> DM_RESULT: computes a contiguous row block [row_start, row_end)
     of the global pairwise-deletion distance matrix using the shared fast DM kernel.
  2. TASK -> RESULT: builds a local phylogenetic subtree (NJ or BME) in pure
     Python + NumPy and returns separated compute & serialize timings.

Protocol messages: READY, DM_TASK, DM_RESULT, TASK, RESULT, STOP.
"""

import thread_env  # noqa: F401  # Must precede numpy import (Part 7.1)

import os
import sys
import time

import msgpack
import numpy as np
import zmq

from reconstruction import (
    compute_distance_rows,
    reconstruct_tree_from_distance_matrix,
    reconstruct_tree_from_sequences,
)
from thread_env import get_threadpool_info


def run_worker(worker_id: str, coordinator_port: int = 5555) -> None:
    """
    Independent OS process acting as a ZeroMQ DEALER worker.
    """
    # Optional test-only startup delay (used exclusively by Part 6.5 timing-boundary unit test)
    delay_env = os.environ.get("PHYLO_TEST_WORKER_STARTUP_DELAY_SEC")
    if delay_env:
        try:
            delay_val = float(delay_env)
            if delay_val > 0.0:
                time.sleep(delay_val)
        except ValueError:
            pass

    context = zmq.Context()
    socket = context.socket(zmq.DEALER)

    socket.setsockopt_string(zmq.IDENTITY, worker_id)
    socket.connect(f"tcp://127.0.0.1:{coordinator_port}")

    # Send READY handshake (with runtime threadpool_info for Part 7.3 verification)
    ready_msg = msgpack.packb(
        {
            "type": "READY",
            "worker_id": worker_id,
            "threadpool_info": get_threadpool_info(),
        },
        use_bin_type=True,
    )
    socket.send(ready_msg)

    while True:
        packed_msg = socket.recv()
        message = msgpack.unpackb(packed_msg, raw=False)
        msg_type = message.get("type")

        if msg_type == "STOP":
            break

        elif msg_type == "DM_TASK":
            task_id = message["task_id"]
            codes_bytes = message["codes_bytes"]
            codes_shape = tuple(message["codes_shape"])
            row_start = int(message["row_start"])
            row_end = int(message["row_end"])
            distance_model = message.get("distance_model", "jc69")
            dm_kernel = message.get("dm_kernel", "matmul")

            try:
                t0 = time.perf_counter()
                codes = np.frombuffer(codes_bytes, dtype=np.uint8).reshape(codes_shape)
                dm_block = compute_distance_rows(
                    codes=codes,
                    row_start=row_start,
                    row_end=row_end,
                    model=distance_model,
                    kernel=dm_kernel,
                )
                dm_block = np.ascontiguousarray(dm_block, dtype=np.float64)
                t1 = time.perf_counter()

                result_payload = {
                    "type": "DM_RESULT",
                    "worker_id": worker_id,
                    "task_id": task_id,
                    "status": "SUCCESS",
                    "row_start": row_start,
                    "row_end": row_end,
                    "dm_block_bytes": dm_block.tobytes(),
                    "dm_block_shape": list(dm_block.shape),
                    "dm_time_sec": t1 - t0,
                }
            except Exception as exc:
                result_payload = {
                    "type": "DM_RESULT",
                    "worker_id": worker_id,
                    "task_id": task_id,
                    "status": "ERROR",
                    "error": str(exc),
                }

            socket.send(msgpack.packb(result_payload, use_bin_type=True))

        elif msg_type == "TASK":
            task_id = message["task_id"]
            sequences = message.get("sequences")
            algorithm = message["algorithm"]  # "NJ" or "BME"
            distance_model = message.get("distance_model", "jc69")
            dm_kernel = message.get("dm_kernel", "matmul")
            bme_max_nni_passes = message.get("bme_max_nni_passes")
            dm_bytes = message.get("distance_matrix_bytes")
            dm_shape = message.get("distance_matrix_shape")
            taxa = message.get("taxa")

            try:
                if dm_bytes is not None and dm_shape is not None and taxa is not None:
                    sub_dm = (
                        np.frombuffer(dm_bytes, dtype=np.float64)
                        .reshape(tuple(dm_shape))
                        .copy()
                    )
                    newick_subtree, timings = reconstruct_tree_from_distance_matrix(
                        taxa=taxa,
                        dm=sub_dm,
                        algorithm=algorithm,
                        bme_max_nni_passes=bme_max_nni_passes,
                    )
                else:
                    newick_subtree, timings = reconstruct_tree_from_sequences(
                        sequences=sequences,
                        algorithm=algorithm,
                        distance_model=distance_model,
                        dm_kernel=dm_kernel,
                        bme_max_nni_passes=bme_max_nni_passes,
                    )

                result_payload = {
                    "type": "RESULT",
                    "worker_id": worker_id,
                    "task_id": task_id,
                    "status": "SUCCESS",
                    "newick": newick_subtree,
                    "timings": timings,
                }
            except Exception as exc:
                result_payload = {
                    "type": "RESULT",
                    "worker_id": worker_id,
                    "task_id": task_id,
                    "status": "ERROR",
                    "error": str(exc),
                }

            socket.send(msgpack.packb(result_payload, use_bin_type=True))

    # Runtime proof (Part 1.3): compiled tree libraries must never be imported in a worker
    assert "skbio" not in sys.modules, "skbio must never be imported in worker process!"
    assert "dendropy" not in sys.modules, "dendropy must never be imported in worker process!"

    socket.close()
    context.term()


if __name__ == "__main__":
    w_id = sys.argv[1] if len(sys.argv) > 1 else "worker-1"
    port = int(sys.argv[2]) if len(sys.argv) > 2 else 5555
    run_worker(w_id, port)
