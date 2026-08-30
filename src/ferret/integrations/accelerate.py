"""Optional Accelerate/distributed integration stub.

Rank/world-size-aware monitoring (per-rank event tagging, distributed checkpoint
shard verification across processes) is on the roadmap — see docs/limitations.md.
Single-process artifact and shard-index checks (artifacts/shards.py) already work
without Accelerate installed.
"""

from __future__ import annotations

from ferret.errors import UnsupportedOperationError


def current_rank_info() -> None:
    raise UnsupportedOperationError(
        "Distributed rank-aware monitoring is not implemented yet. "
        "`ferret monitor` observes optimizer.step() on whichever process it runs in; "
        "run it per-rank and merge reports manually for now."
    )
