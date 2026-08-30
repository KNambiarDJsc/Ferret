"""Per-batch supervision counting used during the learning smoke test.

Independent of `checks.supervision` (which operates on the framework-agnostic
`Batch` dataclass sampled ahead of time) — this operates on real tensors
flowing through an actual training step.
"""

from __future__ import annotations

import torch


def valid_target_count(labels: torch.Tensor, ignored_label_id: int = -100) -> int:
    return int((labels != ignored_label_id).sum().item())
