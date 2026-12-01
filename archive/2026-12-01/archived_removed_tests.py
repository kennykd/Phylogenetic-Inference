"""
Archived tests removed during Phase 1 Cleanup Adjustment #4:
  - test_parallel_dm_zmq_matches_serial (parallel DM removed per D5)
  - test_bme_worker_taxon_order_matches_global_order (graft-parametrised legacy coordinator test)
Kept here for provenance only; not collected by pytest.
"""

# --- From tests/test_dm_kernel.py ---
# @pytest.mark.parametrize("k_workers", [1, 2, 4, 8])
# def test_parallel_dm_zmq_matches_serial(k_workers: int):
#     """Part 2.4: parallel DM over ZeroMQ equals serial DM (< 1e-12) for k=1,2,4,8."""
#     ... (archived verbatim in git tag pre-restart: tests/test_dm_kernel.py:130-184)

# --- From tests/test_tree_methods_validation.py ---
# @pytest.mark.parametrize("strategy", ["random", "agglomerative"])
# @pytest.mark.parametrize("merge", ["njmerge", "graft"])
# def test_bme_worker_taxon_order_matches_global_order(strategy: str, merge: str):
#     """Part 5.4: Every worker's local taxon order equals the global taxon order restricted to its subset."""
#     ... (archived verbatim in git tag pre-restart: tests/test_tree_methods_validation.py:520-543)
