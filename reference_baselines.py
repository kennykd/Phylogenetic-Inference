"""
Reference baselines using scikit-bio (Addendum B3).

Runs `skbio.tree.nj` and `skbio.tree.bme + skbio.tree.nni` in-process on the
same pre-computed distance matrix with the exact same timing boundaries
(tree_compute_sec, tree_serialize_sec) as our own pure Python + NumPy engine.

Per Addendum B1 & B3:
  - scikit-bio tree builders are used ONLY here and in validation tests.
  - Rows logged with mode="reference_baseline" are EXCLUDED from all speedup
    calculations, and are used solely to compute `time_vs_reference_ratio`.
"""

import time
from typing import Dict, List, Tuple

import numpy as np


def run_reference_baseline(
    taxa: List[str],
    dm: np.ndarray,
    algorithm: str = "NJ",
) -> Tuple[str, Dict[str, float]]:
    """
    Runs scikit-bio's Cython NJ or BME+NNI on a pre-computed distance matrix.

    Imports scikit-bio lazily inside this function so `skbio` is never loaded
    in worker processes or timed benchmark paths when reference baselines are
    not requested (Part 1.2).

    Returns (newick_str, timings) with separated `tree_compute_sec` and
    `tree_serialize_sec`.
    """
    from skbio import DistanceMatrix
    from skbio.tree import bme as skbio_bme
    from skbio.tree import nj as skbio_nj
    from skbio.tree import nni as skbio_nni
    n = len(taxa)
    if n == 0:
        raise ValueError("Cannot reconstruct tree from 0 taxa.")

    algo = algorithm.upper()
    if n == 1:
        return f"({taxa[0]}:0.0);", {
            "tree_compute_sec": 0.0,
            "tree_serialize_sec": 0.0,
            "total_sec": 0.0,
        }
    if n == 2:
        half_d = 0.5 * float(dm[0, 1])
        return f"({taxa[0]}:{half_d:.12g},{taxa[1]}:{half_d:.12g});", {
            "tree_compute_sec": 0.0,
            "tree_serialize_sec": 0.0,
            "total_sec": 0.0,
        }

    sk_dm = DistanceMatrix(dm, ids=taxa)

    t0 = time.perf_counter()
    if algo == "NJ":
        tree = skbio_nj(sk_dm, disallow_negative_branch_length=False)
    elif algo == "BME":
        init_tree = skbio_bme(sk_dm, neg_as_zero=False)
        tree = skbio_nni(init_tree, sk_dm, balanced=True, neg_as_zero=False)
    else:
        raise ValueError(f"Unknown algorithm for reference baseline: {algorithm}")
    t1 = time.perf_counter()

    newick_str = str(tree).strip()
    t2 = time.perf_counter()

    timings = {
        "tree_compute_sec": t1 - t0,
        "tree_serialize_sec": t2 - t1,
        "total_sec": t2 - t0,
    }
    return newick_str, timings
