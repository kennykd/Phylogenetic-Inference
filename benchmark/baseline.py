"""
Single-machine baseline runner with exact Phase 3 timing boundaries.

Timed region:
    gc.collect()
    t0 -> distance matrix (from pre-encoded uint8 codes) -> build tree (NJ/BME) -> final Newick string -> t1

Excluded from timer:
    FASTA parsing, uint8 encoding, tip/binary validation, RF scoring, logging, file writes.
"""

import gc
import sys
import time
from dataclasses import dataclass
from typing import List, Optional

import numpy as np

from benchmark.timing import StageTimings, build_stage_timings, compute_dm_from_codes
from evaluation.trees import is_unrooted_binary
from core.nj_core import InvalidOutputError, to_newick
from core.tree_methods import build_bme, build_nj, validate_tree_tips


@dataclass
class BaselineRunResult:
    status: str
    error_message: str
    newick: Optional[str]
    timings: StageTimings
    n_tips_output: int
    nni_passes: Optional[int]
    nni_converged: Optional[bool]
    algorithm: str


def run_baseline(
    taxa: List[str],
    codes: np.ndarray,
    algorithm: str,
    distance_model: str = "jc69",
    dm_kernel: str = "matmul",
    bme_max_nni_passes: Optional[int] = None,
) -> BaselineRunResult:
    """
    Runs a single-machine NJ or BME baseline on pre-encoded uint8 sequence codes.
    """
    algo = algorithm.strip().upper()
    if algo not in ("NJ", "BME"):
        raise ValueError(f"Unsupported algorithm '{algorithm}'. Expected 'NJ' or 'BME'.")

    nni_passes: Optional[int] = None
    nni_converged: Optional[bool] = None
    final_newick: Optional[str] = None
    tree = None

    # Phase 3 & Fix 5: gc.collect() immediately before t0; gc.disable() during t0..t1
    gc.collect()
    gc_was_enabled = gc.isenabled()
    gc.disable()
    try:
        # Exact baseline timer start (t0)
        t0 = time.perf_counter()

        # S1: Distance matrix from pre-encoded uint8 codes
        t_dm0 = time.perf_counter()
        dm = compute_dm_from_codes(codes, model=distance_model, kernel=dm_kernel)
        t_dm1 = time.perf_counter()

        # Tree build (recorded in t_tree; t_send and t_wait remain None/empty for baseline per Fix 4)
        t_tree0 = time.perf_counter()
        if algo == "NJ":
            tree = build_nj(taxa, dm)
        else:
            tree, bme_stats = build_bme(
                taxa,
                dm,
                nni=True,
                max_nni_passes=bme_max_nni_passes,
                return_stats=True,
            )
            nni_passes = int(bme_stats["nni_passes"])
            nni_converged = bool(bme_stats["nni_converged"])
        t_tree1 = time.perf_counter()

        # Final Newick string serialization
        t_nwk0 = time.perf_counter()
        final_newick = to_newick(tree)
        t_nwk1 = time.perf_counter()

        # Exact baseline timer end (t1): immediately after final Newick string exists in memory
        t1 = time.perf_counter()
    finally:
        if gc_was_enabled:
            gc.enable()

    # --- EVERYTHING BELOW IS OUTSIDE TIMERS ---
    assert "skbio" not in sys.modules, "skbio must not be imported during baseline!"
    assert "dendropy" not in sys.modules, "dendropy must not be imported during baseline!"

    timings = build_stage_timings(
        t_pipeline=t1 - t0,
        t_dm=t_dm1 - t_dm0,
        t_tree=t_tree1 - t_tree0,
        t_partition=0.0,
        t_send=None,
        t_wait=None,
        t_parse=0.0,
        t_merge=0.0,
        t_final_newick=t_nwk1 - t_nwk0,
        t_spawn=0.0,
    )

    status = "SUCCESS"
    error_message = ""
    n_tips_out = 0
    if not timings.is_timing_valid():
        status = "INVALID_OUTPUT"
        error_message = (
            f"timing: t_other={timings.t_other:.6f}s exceeds max(2% of T_pipeline, 3 ms)"
        )
    else:
        try:
            validate_tree_tips(tree, taxa)
            if not is_unrooted_binary(tree):
                raise InvalidOutputError("Baseline output tree is not unrooted binary.")
            n_tips_out = tree.n_tips
        except Exception as exc:
            status = "INVALID_OUTPUT"
            error_message = str(exc)

    return BaselineRunResult(
        status=status,
        error_message=error_message,
        newick=final_newick if status == "SUCCESS" else None,
        timings=timings,
        n_tips_output=n_tips_out,
        nni_passes=nni_passes,
        nni_converged=nni_converged,
        algorithm=algo,
    )
