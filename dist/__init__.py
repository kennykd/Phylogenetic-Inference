"""
Distributed divide-and-conquer phylogenetic inference layer (Phase 2).

Modules:
  - dist.protocol: MsgPack wire protocol & raw numpy array framing.
  - dist.partition: Random and Agglomerative (average-linkage + min-size merge) partitioning.
  - dist.worker: ZeroMQ DEALER worker subprocess (python -m dist.worker).
  - dist.coordinator: ZeroMQ ROUTER coordinator + serial-subsets control with exact Phase 3 timers.
"""
