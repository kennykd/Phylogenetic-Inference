"""
System, hardware, thermal, and environment metadata helpers for `run_metadata.json`.
"""

import glob
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import numpy as np
import scipy
import zmq

from core.thread_env import get_cpu_topology, get_threadpool_info


def read_cpu_governors() -> Dict[str, Any]:
    """Reads Linux cpufreq scaling_governor files if readable."""
    paths = sorted(glob.glob("/sys/devices/system/cpu/cpu*/cpufreq/scaling_governor"))
    if not paths:
        return {"readable": False, "governors": {}, "unique_governors": []}
    govs: Dict[str, str] = {}
    for p in paths:
        cpu_name = os.path.basename(os.path.dirname(os.path.dirname(p)))
        try:
            with open(p, "r", encoding="utf-8") as fh:
                govs[cpu_name] = fh.read().strip()
        except OSError:
            continue
    return {
        "readable": bool(govs),
        "unique_governors": sorted(set(govs.values())),
        "governor_cpu0": govs.get("cpu0"),
        "n_cpus_read": len(govs),
    }


def read_cpu_temperatures_c() -> Dict[str, Any]:
    """Reads Linux sysfs thermal_zone temperatures in Celsius if readable."""
    zones = sorted(glob.glob("/sys/class/thermal/thermal_zone*"))
    if not zones:
        return {"readable": False, "zones": {}, "package_temp_c": None}
    readings: Dict[str, float] = {}
    pkg_temp: Optional[float] = None
    for tz in zones:
        type_path = os.path.join(tz, "type")
        temp_path = os.path.join(tz, "temp")
        try:
            with open(type_path, "r", encoding="utf-8") as fh:
                t_type = fh.read().strip()
            with open(temp_path, "r", encoding="utf-8") as fh:
                raw_milli = int(fh.read().strip())
            temp_c = round(raw_milli / 1000.0, 2)
            key = f"{os.path.basename(tz)}:{t_type}"
            readings[key] = temp_c
            if t_type in ("x86_pkg_temp", "Tctl", "k10temp") and pkg_temp is None:
                pkg_temp = temp_c
        except (OSError, ValueError):
            continue
    if pkg_temp is None and readings:
        for k, v in readings.items():
            if "acpitz" in k:
                pkg_temp = v
                break
    return {
        "readable": bool(readings),
        "package_temp_c": pkg_temp,
        "zones": readings,
    }


def get_git_commit_info(repo_root: Optional[str] = None) -> Dict[str, Any]:
    """Returns current git HEAD hash and dirty flag without modifying git state."""
    cwd = repo_root or os.getcwd()
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=cwd, text=True, stderr=subprocess.DEVNULL
        ).strip()
        status = subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=cwd, text=True, stderr=subprocess.DEVNULL
        ).strip()
        return {"commit": commit, "dirty": bool(status)}
    except Exception:
        return {"commit": None, "dirty": None}


def collect_run_metadata(
    extra: Optional[Dict[str, Any]] = None,
    repo_root: Optional[str] = None,
) -> Dict[str, Any]:
    """Builds the structured dictionary written to `run_metadata.json`."""
    meta: Dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "hostname": platform.node(),
        "platform": platform.platform(),
        "python_version": sys.version,
        "packages": {
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "pyzmq": zmq.__version__,
        },
        "cpu_topology": get_cpu_topology(),
        "cpu_governor": read_cpu_governors(),
        "cpu_temperature": read_cpu_temperatures_c(),
        "threadpool_info": get_threadpool_info(),
        "git": get_git_commit_info(repo_root=repo_root),
    }
    if extra:
        meta.update(extra)
    return meta
