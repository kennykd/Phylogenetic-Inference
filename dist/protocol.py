"""
MsgPack wire protocol for ZeroMQ ROUTER (coordinator) <-> DEALER (workers).

All payloads are MsgPack dicts; numpy arrays are transmitted as raw bytes
plus explicit `shape` and `dtype` metadata (never pickled, no shared files).

Message types:
  - READY:  {type, worker_id, pid, blas_threads, [thread_info]}
  - TASK:   {type, task_id, global_ids (ascending), dm ({bytes, shape, dtype}), algorithm, [bme_max_nni_passes]}
  - RESULT: {type, task_id, newick, compute_sec, serialize_sec, nni_passes, nni_converged}
  - ERROR:  {type, task_id, message, traceback}
  - STOP:   {type}
"""

from typing import Any, Dict, List, Optional

import msgpack
import numpy as np

MSG_READY = "READY"
MSG_TASK = "TASK"
MSG_RESULT = "RESULT"
MSG_ERROR = "ERROR"
MSG_STOP = "STOP"


def encode_ndarray(arr: np.ndarray) -> Dict[str, Any]:
    """Serializes a contiguous numpy array into raw bytes + shape + dtype."""
    c_arr = np.ascontiguousarray(arr)
    return {
        "bytes": c_arr.tobytes(),
        "shape": list(c_arr.shape),
        "dtype": str(c_arr.dtype),
    }


def decode_ndarray(payload: Dict[str, Any], expected_dtype: Optional[str] = None) -> np.ndarray:
    """Reconstructs a numpy array from {bytes, shape, dtype} without copying if possible."""
    dtype = np.dtype(payload["dtype"])
    if expected_dtype is not None and dtype != np.dtype(expected_dtype):
        raise ValueError(f"Expected array dtype {expected_dtype}, got {dtype}")
    shape = tuple(int(x) for x in payload["shape"])
    raw_bytes = payload["bytes"]
    arr = np.frombuffer(raw_bytes, dtype=dtype).reshape(shape)
    return arr.copy()


def pack_message(msg: Dict[str, Any]) -> bytes:
    """Packs a protocol message dict into MsgPack bytes."""
    return msgpack.packb(msg, use_bin_type=True)


def unpack_message(raw: bytes) -> Dict[str, Any]:
    """Unpacks MsgPack bytes into a protocol message dict."""
    obj = msgpack.unpackb(raw, raw=False)
    if not isinstance(obj, dict) or "type" not in obj:
        raise ValueError("Invalid protocol message: expected dict with 'type' key.")
    return obj


def make_ready(
    worker_id: str,
    pid: int,
    blas_threads: int,
    thread_info: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    return {
        "type": MSG_READY,
        "worker_id": str(worker_id),
        "pid": int(pid),
        "blas_threads": int(blas_threads),
        "thread_info": thread_info if thread_info is not None else [],
    }


def make_task(
    task_id: int,
    global_ids: List[int],
    dm: np.ndarray,
    algorithm: str,
    bme_max_nni_passes: Optional[int] = None,
) -> Dict[str, Any]:
    if global_ids != sorted(global_ids) or len(global_ids) != len(set(global_ids)):
        raise ValueError("global_ids must be strictly ascending and unique.")
    m = len(global_ids)
    if dm.shape != (m, m):
        raise ValueError(f"Expected dm shape ({m}, {m}), got {dm.shape}.")
    dm_f64 = np.ascontiguousarray(dm, dtype=np.float64)
    return {
        "type": MSG_TASK,
        "task_id": int(task_id),
        "global_ids": [int(x) for x in global_ids],
        "dm": encode_ndarray(dm_f64),
        "algorithm": str(algorithm).upper(),
        "bme_max_nni_passes": bme_max_nni_passes,
    }


def make_result(
    task_id: int,
    newick: str,
    compute_sec: float,
    serialize_sec: float,
    nni_passes: Optional[int] = None,
    nni_converged: Optional[bool] = None,
) -> Dict[str, Any]:
    return {
        "type": MSG_RESULT,
        "task_id": int(task_id),
        "newick": str(newick),
        "compute_sec": float(compute_sec),
        "serialize_sec": float(serialize_sec),
        "nni_passes": int(nni_passes) if nni_passes is not None else None,
        "nni_converged": bool(nni_converged) if nni_converged is not None else None,
    }


def make_error(
    task_id: Optional[int],
    message: str,
    tb: str = "",
) -> Dict[str, Any]:
    return {
        "type": MSG_ERROR,
        "task_id": int(task_id) if task_id is not None else None,
        "message": str(message),
        "traceback": str(tb),
    }


def make_stop() -> Dict[str, Any]:
    return {"type": MSG_STOP}
