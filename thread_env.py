"""
Early BLAS/OpenMP thread control and CPU affinity utilities (Parts 7 & 8).

MUST be imported BEFORE `numpy` (or any library that imports `numpy`) in every
entry point:
  - run_experiments.py
  - run_real_world_experiments.py
  - coordinator.py
  - worker.py
  - generate_synthetic.py
  - diagnostics.py

At import time, parses `--blas-threads <N>` from `sys.argv` if present;
otherwise preserves an already-set `OPENBLAS_NUM_THREADS` / `OMP_NUM_THREADS`
(inherited by worker subprocesses) or defaults to 1, and exports all five
standard thread environment variables before NumPy/BLAS initializes.
"""

import os
import sys
from typing import Any, Dict, List, Optional

BLAS_THREAD_ENV_VARS = (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
)


def _detect_initial_blas_threads(argv: Optional[List[str]] = None) -> int:
    """Determines initial BLAS thread count from CLI `--blas-threads` or env (default 1)."""
    args = sys.argv[1:] if argv is None else argv
    for i, tok in enumerate(args):
        if tok == "--blas-threads" and i + 1 < len(args):
            try:
                return max(1, int(args[i + 1]))
            except ValueError:
                pass
        elif tok.startswith("--blas-threads="):
            try:
                return max(1, int(tok.split("=", 1)[1]))
            except ValueError:
                pass

    for var in ("PHYLO_BLAS_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
        raw = os.environ.get(var)
        if raw is not None:
            try:
                return max(1, int(raw))
            except ValueError:
                pass

    return 1


def apply_blas_thread_env(blas_threads: int = 1) -> Dict[str, str]:
    """
    Sets all five BLAS/OpenMP thread env vars in `os.environ` and (if
    `threadpoolctl` is installed and BLAS is already loaded) updates the live
    threadpool limit as well. Returns the dict of env vars set.
    """
    n_threads = max(1, int(blas_threads))
    val = str(n_threads)
    env_updates = {k: val for k in BLAS_THREAD_ENV_VARS}
    env_updates["PHYLO_BLAS_THREADS"] = val
    for k, v in env_updates.items():
        os.environ[k] = v

    # If NumPy/BLAS is already imported in this process, also update live pools
    if "numpy" in sys.modules:
        try:
            import threadpoolctl

            threadpoolctl.threadpool_limits(limits=n_threads)
        except Exception:
            pass

    return env_updates


def get_usable_cpu_count() -> int:
    """
    Returns the number of usable CPU cores for this process using
    `os.sched_getaffinity(0)` when available, else `os.cpu_count() or 1`.
    """
    if hasattr(os, "sched_getaffinity"):
        try:
            return max(1, len(os.sched_getaffinity(0)))
        except OSError:
            pass
    return max(1, os.cpu_count() or 1)


def get_cpu_topology() -> Dict[str, Any]:
    """
    Best-effort detection of CPU model, physical cores, logical cores, and SMT
    status via `/proc/cpuinfo` (Linux) or `psutil` if installed (Round 2 R2).
    """
    logical_cores = get_usable_cpu_count()
    cpu_model: Any = "unknown"
    physical_cores: Any = "unknown"
    smt_enabled: Any = "unknown"

    if os.path.exists("/proc/cpuinfo"):
        try:
            text = open("/proc/cpuinfo", "r", encoding="utf-8").read()
            phys_core_pairs = set()
            cur_phys = None
            cur_core = None
            reported_cpu_cores = None
            for line in text.splitlines():
                if not line.strip():
                    if cur_phys is not None and cur_core is not None:
                        phys_core_pairs.add((cur_phys, cur_core))
                    cur_phys = None
                    cur_core = None
                    continue
                if ":" not in line:
                    continue
                k, v = line.split(":", 1)
                k = k.strip()
                v = v.strip()
                if k == "model name" and cpu_model == "unknown" and v:
                    cpu_model = v
                elif k == "physical id":
                    cur_phys = v
                elif k == "core id":
                    cur_core = v
                elif k == "cpu cores" and reported_cpu_cores is None:
                    try:
                        reported_cpu_cores = int(v)
                    except ValueError:
                        pass
            if cur_phys is not None and cur_core is not None:
                phys_core_pairs.add((cur_phys, cur_core))
            if phys_core_pairs:
                physical_cores = len(phys_core_pairs)
            elif reported_cpu_cores is not None:
                physical_cores = reported_cpu_cores
        except OSError:
            pass

    if physical_cores == "unknown":
        try:
            import psutil  # type: ignore

            pc = psutil.cpu_count(logical=False)
            if pc:
                physical_cores = int(pc)
        except Exception:
            pass

    if isinstance(physical_cores, int) and physical_cores > 0:
        smt_enabled = bool(logical_cores > physical_cores)

    return {
        "cpu_model": cpu_model,
        "physical_cores": physical_cores,
        "logical_cores": logical_cores,
        "smt_enabled": smt_enabled,
    }


def get_cpu_freq_mhz() -> Optional[float]:
    """Reads current CPU frequency (MHz) on Linux best-effort, else None."""
    p = "/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq"
    if os.path.exists(p):
        try:
            khz = float(open(p, "r", encoding="utf-8").read().strip())
            return round(khz / 1000.0, 2)
        except Exception:
            pass
    if os.path.exists("/proc/cpuinfo"):
        try:
            freqs = []
            for line in open("/proc/cpuinfo", "r", encoding="utf-8"):
                if line.startswith("cpu MHz"):
                    freqs.append(float(line.split(":", 1)[1].strip()))
            if freqs:
                return round(sum(freqs) / len(freqs), 2)
        except Exception:
            pass
    return None


def get_process_rss_mb() -> float:
    """Returns current resident set size (RSS) in MiB (Linux /proc/self/statm)."""
    try:
        with open("/proc/self/statm", "r", encoding="utf-8") as f:
            parts = f.read().split()
            rss_pages = int(parts[1])
            return round(rss_pages * os.sysconf("SC_PAGE_SIZE") / (1024.0 * 1024.0), 3)
    except Exception:
        try:
            import resource

            return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 3)
        except Exception:
            return 0.0


def get_threadpool_info() -> List[Dict[str, Any]]:
    """
    Returns runtime BLAS/OpenMP threadpool info via `threadpoolctl.threadpool_info()`.
    Falls back to reporting environment variables if threadpoolctl is unavailable.
    """
    try:
        import threadpoolctl

        info = threadpoolctl.threadpool_info()
        # Return JSON-serializable copies
        cleaned: List[Dict[str, Any]] = []
        for entry in info:
            cleaned.append(
                {
                    "user_api": entry.get("user_api"),
                    "internal_api": entry.get("internal_api"),
                    "prefix": entry.get("prefix"),
                    "filepath": entry.get("filepath"),
                    "version": entry.get("version"),
                    "num_threads": entry.get("num_threads"),
                    "threading_layer": entry.get("threading_layer"),
                }
            )
        return cleaned
    except Exception:
        return [
            {
                "user_api": "env_fallback",
                "env": {k: os.environ.get(k) for k in BLAS_THREAD_ENV_VARS},
            }
        ]


def verify_thread_limit(max_threads: int, info: Optional[List[Dict[str, Any]]] = None) -> None:
    """
    Asserts that no active BLAS/OpenMP threadpool reports more threads than
    `max_threads` (Part 7.3).
    """
    pools = get_threadpool_info() if info is None else info
    for pool in pools:
        nt = pool.get("num_threads")
        if nt is not None and int(nt) > int(max_threads):
            raise RuntimeError(
                f"BLAS/OpenMP threadpool '{pool.get('internal_api')}' reports "
                f"{nt} threads, exceeding --blas-threads={max_threads}."
            )


# Apply immediately upon import (before numpy is imported anywhere)
INITIAL_BLAS_THREADS: int = _detect_initial_blas_threads()
apply_blas_thread_env(INITIAL_BLAS_THREADS)
