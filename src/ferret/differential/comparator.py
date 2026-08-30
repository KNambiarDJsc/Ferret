"""Tensor/behavior comparison: the core of differential testing.

Produces a ComparisonResult with one of four statuses: EXACT,
NUMERICALLY_EQUIVALENT, SEMANTICALLY_DIVERGENT, NOT_COMPARABLE.
"""

from __future__ import annotations

import torch

from ferret.constants import ComparisonStatus
from ferret.differential.tolerances import ToleranceProfile
from ferret.models import ComparisonResult


def compare_tensors(
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    name: str = "comparison",
    tolerance: ToleranceProfile | None = None,
) -> ComparisonResult:
    tolerance = tolerance or ToleranceProfile.default()

    if a.shape != b.shape:
        return ComparisonResult(
            name=name,
            status=ComparisonStatus.NOT_COMPARABLE,
            tolerance_profile=tolerance.name,
            details={
                "reason": "shape_mismatch",
                "shape_a": list(a.shape),
                "shape_b": list(b.shape),
            },
        )

    a_f, b_f = a.detach().float(), b.detach().float()
    if not torch.isfinite(a_f).all() or not torch.isfinite(b_f).all():
        return ComparisonResult(
            name=name,
            status=ComparisonStatus.NOT_COMPARABLE,
            tolerance_profile=tolerance.name,
            details={"reason": "nonfinite_values"},
        )

    abs_diff = (a_f - b_f).abs()
    max_abs_error = abs_diff.max().item() if abs_diff.numel() else 0.0
    denom = b_f.abs().clamp_min(1e-12)
    max_rel_error = (abs_diff / denom).max().item() if abs_diff.numel() else 0.0

    flat_a, flat_b = a_f.flatten(), b_f.flatten()
    if flat_a.numel() and flat_a.norm() > 0 and flat_b.norm() > 0:
        cosine = torch.nn.functional.cosine_similarity(
            flat_a.unsqueeze(0), flat_b.unsqueeze(0)
        ).item()
    else:
        cosine = 1.0 if max_abs_error == 0 else 0.0

    argmax_agreement = None
    if a_f.dim() >= 1 and a_f.shape[-1] > 1:
        argmax_agreement = (a_f.argmax(dim=-1) == b_f.argmax(dim=-1)).float().mean().item()

    if max_abs_error == 0.0:
        status = ComparisonStatus.EXACT
    elif max_abs_error <= tolerance.atol or max_rel_error <= tolerance.rtol:
        if cosine >= tolerance.min_cosine_similarity:
            status = ComparisonStatus.NUMERICALLY_EQUIVALENT
        else:
            status = ComparisonStatus.SEMANTICALLY_DIVERGENT
    else:
        status = ComparisonStatus.SEMANTICALLY_DIVERGENT

    return ComparisonResult(
        name=name,
        status=status,
        max_abs_error=max_abs_error,
        max_rel_error=max_rel_error,
        cosine_similarity=cosine,
        argmax_agreement=argmax_agreement,
        tolerance_profile=tolerance.name,
    )
