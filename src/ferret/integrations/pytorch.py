"""Plain-PyTorch integration: no optional dependencies required.

Provides the glue between an arbitrary `torch.nn.Module` + `torch.optim.Optimizer`
+ raw batches and Ferret's probes/checks.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch

from ferret.checks.base import Batch


def batch_from_tensors(
    input_ids: torch.Tensor,
    labels: torch.Tensor | None = None,
    attention_mask: torch.Tensor | None = None,
) -> Batch:
    return Batch(
        input_ids=input_ids.tolist(),
        labels=labels.tolist() if labels is not None else None,
        attention_mask=attention_mask.tolist() if attention_mask is not None else None,
    )


def make_step_fn(loss_fn: Callable[[torch.nn.Module, Any], torch.Tensor]) -> Callable:
    """Identity wrapper kept for API symmetry / future instrumentation hooks."""
    return loss_fn


def default_cross_entropy_step(
    model: torch.nn.Module, batch: dict[str, torch.Tensor]
) -> torch.Tensor:
    """A ready-made step_fn for models that return logits from `model(input_ids)`
    and use standard next-token / masked cross-entropy with ignore_index=-100."""
    input_ids = batch["input_ids"]
    labels = batch["labels"]
    logits = model(input_ids)
    return torch.nn.functional.cross_entropy(
        logits.view(-1, logits.size(-1)), labels.view(-1), ignore_index=-100
    )
