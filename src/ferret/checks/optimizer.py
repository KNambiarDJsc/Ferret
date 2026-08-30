"""Optimizer-coverage contract checks: does the optimizer actually see every trainable parameter?"""

from __future__ import annotations

from ferret.checks.base import CheckContext
from ferret.models import Finding


def check_optimizer_coverage(ctx: CheckContext) -> list[Finding]:
    model = ctx.model
    optimizer = ctx.extra.get("optimizer")
    if model is None or optimizer is None:
        return [
            Finding.make(
                "NO_PARAMETER_UPDATE",
                status="unsupported",
                component="optimizer",
                severity="info",
                message="No model+optimizer pair was provided; skipping optimizer coverage check.",
            )
        ]

    optimized_ids = {id(p) for group in optimizer.param_groups for p in group["params"]}
    trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    uncovered = [n for n, p in trainable if id(p) not in optimized_ids]

    if uncovered:
        return [
            Finding.make(
                "NO_PARAMETER_UPDATE",
                status="failed",
                component="optimizer",
                message=(
                    f"{len(uncovered)} trainable parameter(s) are not registered with the "
                    "optimizer and will never be updated."
                ),
                observations={
                    "uncovered_examples": uncovered[:10],
                    "uncovered_count": len(uncovered),
                },
                recommendations=[
                    "Make sure model.parameters() is captured *after* attaching adapters/heads, "
                    "before constructing the optimizer.",
                ],
            )
        ]
    return [
        Finding.make(
            "NO_PARAMETER_UPDATE",
            status="passed",
            component="optimizer",
            severity="info",
            message=f"All {len(trainable)} trainable parameter(s) are covered by the optimizer.",
        )
    ]
