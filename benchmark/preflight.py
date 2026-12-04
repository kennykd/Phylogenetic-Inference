"""
Phase 6 preflight checks for real alignments and manifests.

Alignment sanity guard (Item B):
  Refuses any real alignment whose:
    - max pairwise p-distance exceeds 0.20, OR
    - fraction of taxon pairs with p-distance > 0.30 exceeds 0.02.
  Always logs the measured alignment statistics.
"""

import logging
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional

import numpy as np

from benchmark.timing import compute_dm_from_codes, prepare_alignment

REAL_ALIGNMENT_MAX_PDIST_LIMIT = 0.20
REAL_ALIGNMENT_HIGH_PDIST_THRESHOLD = 0.30
REAL_ALIGNMENT_FRAC_GT_03_LIMIT = 0.02

_DEFAULT_LOGGER = logging.getLogger("phylo.preflight")


class PreflightError(RuntimeError):
    """Raised when a preflight safety or data-integrity guard refuses a run."""


@dataclass(frozen=True)
class AlignmentPreflightReport:
    fasta_path: str
    n_taxa: int
    seq_length: int
    n_pairs: int
    min_pdist: float
    median_pdist: float
    mean_pdist: float
    max_pdist: float
    frac_pdist_gt_03: float
    n_pairs_gt_03: int
    mean_jc69: float
    median_jc69: float
    max_jc69: float
    max_pdist_limit: float
    frac_gt_03_limit: float
    passed: bool
    reasons: List[str]

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def check_real_alignment_sanity(
    fasta_path: str,
    max_pdist_limit: float = REAL_ALIGNMENT_MAX_PDIST_LIMIT,
    frac_gt_03_limit: float = REAL_ALIGNMENT_FRAC_GT_03_LIMIT,
    raise_on_failure: bool = True,
    logger: Optional[logging.Logger] = None,
) -> AlignmentPreflightReport:
    """
    Computes pairwise p-distance and JC69 statistics on a real aligned FASTA
    and refuses the alignment if max(p-dist) > max_pdist_limit (0.20) or
    fraction(p-dist > 0.30) > frac_gt_03_limit (0.02).
    """
    log = logger or _DEFAULT_LOGGER
    prep = prepare_alignment(fasta_path)
    n = prep.n_taxa
    if n < 4:
        raise PreflightError(
            f"REFUSED real alignment '{fasta_path}': n_taxa={n} < 4."
        )

    dm_p = compute_dm_from_codes(prep.codes, model="p-distance", kernel="matmul")
    dm_jc = compute_dm_from_codes(prep.codes, model="jc69", kernel="matmul")
    iu = np.triu_indices(n, k=1)
    p_vals = dm_p[iu]
    jc_vals = dm_jc[iu]

    n_pairs = int(p_vals.size)
    min_p = float(np.min(p_vals))
    med_p = float(np.median(p_vals))
    mean_p = float(np.mean(p_vals))
    max_p = float(np.max(p_vals))
    n_gt_03 = int(np.sum(p_vals > REAL_ALIGNMENT_HIGH_PDIST_THRESHOLD))
    frac_gt_03 = float(n_gt_03 / n_pairs) if n_pairs > 0 else 0.0

    mean_jc = float(np.mean(jc_vals))
    med_jc = float(np.median(jc_vals))
    max_jc = float(np.max(jc_vals))

    reasons: List[str] = []
    if max_p > max_pdist_limit:
        reasons.append(
            f"max pairwise p-distance {max_p:.6f} exceeds limit {max_pdist_limit:.6f}"
        )
    if frac_gt_03 > frac_gt_03_limit:
        reasons.append(
            f"fraction of pairs with p-distance > {REAL_ALIGNMENT_HIGH_PDIST_THRESHOLD:.2f} "
            f"is {frac_gt_03:.6f} ({n_gt_03}/{n_pairs}), exceeding limit {frac_gt_03_limit:.6f}"
        )

    passed = len(reasons) == 0
    report = AlignmentPreflightReport(
        fasta_path=str(fasta_path),
        n_taxa=n,
        seq_length=prep.seq_length,
        n_pairs=n_pairs,
        min_pdist=min_p,
        median_pdist=med_p,
        mean_pdist=mean_p,
        max_pdist=max_p,
        frac_pdist_gt_03=frac_gt_03,
        n_pairs_gt_03=n_gt_03,
        mean_jc69=mean_jc,
        median_jc69=med_jc,
        max_jc69=max_jc,
        max_pdist_limit=max_pdist_limit,
        frac_gt_03_limit=frac_gt_03_limit,
        passed=passed,
        reasons=reasons,
    )

    summary_msg = (
        f"[preflight] real_alignment='{fasta_path}' n={n} L={prep.seq_length} "
        f"pdist(median={med_p:.6f}, mean={mean_p:.6f}, max={max_p:.6f}) "
        f"frac_p_gt_0.3={frac_gt_03:.6f} ({n_gt_03}/{n_pairs}) "
        f"jc69(mean={mean_jc:.6f}, median={med_jc:.6f}, max={max_jc:.6f}) "
        f"status={'PASS' if passed else 'REFUSED'}"
    )
    if passed:
        log.info(summary_msg)
    else:
        log.error("%s | reasons: %s", summary_msg, "; ".join(reasons))
        if raise_on_failure:
            raise PreflightError(
                f"REFUSED real alignment '{fasta_path}': {'; '.join(reasons)} "
                f"(logged: max_p={max_p:.6f}, median_p={med_p:.6f}, "
                f"frac_p_gt_0.3={frac_gt_03:.6f}, n_pairs_gt_0.3={n_gt_03}/{n_pairs})"
            )

    return report
