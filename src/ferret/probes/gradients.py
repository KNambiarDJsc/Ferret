"""Gradient existence / finiteness checks after a backward() call."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class GradientReport:
    missing: list[str]
    nonfinite: list[str]
    norms: dict[str, float]


def inspect_gradients(model: torch.nn.Module) -> GradientReport:
    missing: list[str] = []
    nonfinite: list[str] = []
    norms: dict[str, float] = {}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.grad is None:
            missing.append(name)
            continue
        grad = p.grad.detach()
        if not torch.isfinite(grad).all():
            nonfinite.append(name)
        norms[name] = torch.linalg.vector_norm(grad.float()).item()
    return GradientReport(missing=missing, nonfinite=nonfinite, norms=norms)
