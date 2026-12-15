"""
Exact Phase 3 timing, stage decomposition, worker diagnostics, and speedup helpers.

Timing contract (Phase 3):
  - All pipeline and stage timings are read from `time.perf_counter()` in the
    coordinator process ONLY. Worker-side timings are diagnostics and are NEVER
    added to coordinator totals.
  - Prepared outside `t0..t1`: FASTA parsing, uint8 sequence encoding, reference
    tree loading, worker spawn + READY (`T_spawn`).
  - `gc.collect()` is called immediately before `t0`.
  - `t1` is read immediately after the final Newick string exists in coordinator
    memory.
  - `t_other = T_pipeline - sum(stage_timers)`. If `abs(t_other) > 0.02 * T_pipeline`,
    the run is marked `INVALID_OUTPUT` with reason `"timing"`.
  - Excluded from every timer: STOP/shutdown, tip validation, constraint check,
    RF scoring, logging, and file writes.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from core.reconstruction import compute_distance_rows, encode_sequences, load_fasta

TIMING_GAP_FRACTION_LIMIT = 0.02
TIMING_GAP_ABS_FLOOR_SEC = 0.003  # 3 ms absolute floor (Fix 4)


@dataclass(frozen=True)
class PreparedAlignment:
    taxa: List[str]
    codes: np.ndarray
    n_taxa: int
    seq_length: int


def prepare_alignment(fasta_path: str) -> PreparedAlignment:
    """
    Untimed pre-step: parses aligned FASTA and encodes to uint8 code matrix.
    Raises ValueError if the FASTA is empty or sequences do not have equal length.
    """
    seqs = load_fasta(fasta_path)
    if not seqs:
        raise ValueError(f"Alignment FASTA is empty: {fasta_path}")
    lengths = {len(s) for s in seqs.values()}
    if len(lengths) != 1:
        raise ValueError(
            f"Alignment FASTA '{fasta_path}' has unequal sequence lengths: {sorted(lengths)[:5]}"
        )
    seq_length = next(iter(lengths))
    taxa, codes = encode_sequences(seqs)
    return PreparedAlignment(
        taxa=taxa,
        codes=codes,
        n_taxa=len(taxa),
        seq_length=seq_length,
    )


def compute_dm_from_codes(
    codes: np.ndarray,
    model: str = "jc69",
    kernel: str = "matmul",
) -> np.ndarray:
    """
    Computes the full symmetric zero-diagonal (N, N) float64 distance matrix
    serially from pre-encoded uint8 sequence codes (D5).
    """
    n = int(codes.shape[0])
    if n == 0:
        return np.zeros((0, 0), dtype=np.float64)
    dm = compute_distance_rows(
        codes=codes,
        row_start=0,
        row_end=n,
        model=model,
        kernel=kernel,
    )
    dm = 0.5 * (dm + dm.T)
    np.fill_diagonal(dm, 0.0)
    return dm


@dataclass(frozen=True)
class StageTimings:
    t_pipeline: float
    t_dm: float
    t_tree: Optional[float]
    t_partition: float
    t_send: Optional[float]
    t_wait: Optional[float]
    t_parse: float
    t_merge: float
    t_final_newick: float
    t_other: float
    t_spawn: float
    t_end_to_end: float

    @property
    def stage_sum(self) -> float:
        return (
            self.t_dm
            + (self.t_tree if self.t_tree is not None else 0.0)
            + self.t_partition
            + (self.t_send if self.t_send is not None else 0.0)
            + (self.t_wait if self.t_wait is not None else 0.0)
            + self.t_parse
            + self.t_merge
            + self.t_final_newick
        )

    def is_timing_valid(
        self,
        limit: float = TIMING_GAP_FRACTION_LIMIT,
        abs_floor_sec: float = TIMING_GAP_ABS_FLOOR_SEC,
    ) -> bool:
        """
        Fix 4 validity rule: invalid ONLY if t_other > max(2% of T_pipeline, 3 ms).
        """
        threshold = max(limit * self.t_pipeline, abs_floor_sec)
        return self.t_other <= threshold

    def to_dict(self) -> Dict[str, Optional[float]]:
        return {
            "T_pipeline": round(self.t_pipeline, 6),
            "t_dm": round(self.t_dm, 6),
            "t_tree": round(self.t_tree, 6) if self.t_tree is not None else None,
            "t_partition": round(self.t_partition, 6),
            "t_send": round(self.t_send, 6) if self.t_send is not None else None,
            "t_wait": round(self.t_wait, 6) if self.t_wait is not None else None,
            "t_parse": round(self.t_parse, 6),
            "t_merge": round(self.t_merge, 6),
            "t_final_newick": round(self.t_final_newick, 6),
            "t_other": round(self.t_other, 6),
            "T_spawn": round(self.t_spawn, 6),
            "T_end_to_end": round(self.t_end_to_end, 6),
        }


def build_stage_timings(
    *,
    t_pipeline: float,
    t_dm: float,
    t_partition: float,
    t_send: Optional[float],
    t_wait: Optional[float],
    t_parse: float,
    t_merge: float,
    t_final_newick: float,
    t_tree: Optional[float] = None,
    t_spawn: float = 0.0,
) -> StageTimings:
    stage_sum = (
        t_dm
        + (t_tree if t_tree is not None else 0.0)
        + t_partition
        + (t_send if t_send is not None else 0.0)
        + (t_wait if t_wait is not None else 0.0)
        + t_parse
        + t_merge
        + t_final_newick
    )
    t_other = t_pipeline - stage_sum
    return StageTimings(
        t_pipeline=float(t_pipeline),
        t_dm=float(t_dm),
        t_tree=float(t_tree) if t_tree is not None else None,
        t_partition=float(t_partition),
        t_send=float(t_send) if t_send is not None else None,
        t_wait=float(t_wait) if t_wait is not None else None,
        t_parse=float(t_parse),
        t_merge=float(t_merge),
        t_final_newick=float(t_final_newick),
        t_other=float(t_other),
        t_spawn=float(t_spawn),
        t_end_to_end=float(t_spawn + t_pipeline),
    )


def compute_worker_diagnostics(
    compute_secs: List[float],
    t_wait: float,
    effective_k: int,
) -> Dict[str, Optional[float]]:
    """
    Computes Phase 3 worker diagnostics (never added to coordinator totals):
      - load_imbalance = max_compute / mean_compute
      - parallel_efficiency = sum_compute / (effective_k * max_compute)
      - comm_overhead = t_wait - max_compute
    """
    if not compute_secs or effective_k <= 0:
        return {
            "worker_compute_sum_sec": None,
            "worker_compute_max_sec": None,
            "worker_compute_mean_sec": None,
            "load_imbalance": None,
            "parallel_efficiency": None,
            "comm_overhead": None,
        }
    sum_c = float(sum(compute_secs))
    max_c = float(max(compute_secs))
    mean_c = sum_c / len(compute_secs)
    load_imb = (max_c / mean_c) if mean_c > 0.0 else 1.0
    par_eff = (sum_c / (effective_k * max_c)) if max_c > 0.0 else 1.0
    comm_ovh = float(t_wait - max_c)
    return {
        "worker_compute_sum_sec": round(sum_c, 6),
        "worker_compute_max_sec": round(max_c, 6),
        "worker_compute_mean_sec": round(mean_c, 6),
        "load_imbalance": round(load_imb, 6),
        "parallel_efficiency": round(par_eff, 6),
        "comm_overhead": round(comm_ovh, 6),
    }


def compute_speedups(
    baseline_sec: Optional[float],
    t_pipeline: Optional[float],
    t_end_to_end: Optional[float],
    serial_subsets_sec: Optional[float] = None,
) -> Dict[str, Optional[float]]:
    """
    Computes Phase 3 speedup decomposition:
      - total_speedup = baseline / T_pipeline
      - decomposition_speedup = baseline / T_serial_subsets
      - parallelism_speedup = T_serial_subsets / T_pipeline
      - with_spawn variants use T_end_to_end.
    """
    def _ratio(num: Optional[float], den: Optional[float]) -> Optional[float]:
        if num is None or den is None or den <= 0.0 or num <= 0.0:
            return None
        return round(float(num) / float(den), 6)

    return {
        "total_speedup": _ratio(baseline_sec, t_pipeline),
        "total_speedup_with_spawn": _ratio(baseline_sec, t_end_to_end),
        "decomposition_speedup": _ratio(baseline_sec, serial_subsets_sec),
        "parallelism_speedup": _ratio(serial_subsets_sec, t_pipeline),
        "parallelism_speedup_with_spawn": _ratio(serial_subsets_sec, t_end_to_end),
    }
