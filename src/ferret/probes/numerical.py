"""Numerical finiteness helpers for loss values and tensors."""

from __future__ import annotations

import math

import torch


def loss_status(loss: torch.Tensor) -> str:
    """Returns 'nan', 'inf', or 'finite'."""
    value = loss.detach()
    if torch.isnan(value).any():
        return "nan"
    if torch.isinf(value).any():
        return "inf"
    return "finite"


def is_finite_scalar(x: float) -> bool:
    return math.isfinite(x)
