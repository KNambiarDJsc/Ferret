"""Model parameter-contract checks: which parameters are trainable vs frozen."""

from __future__ import annotations

import fnmatch

from ferret.checks.base import CheckContext
from ferret.models import Finding


def _matches_any(name: str, patterns: list[str]) -> bool:
    return any(fnmatch.fnmatch(name, f"*{p}*") for p in patterns)


def check_trainable_parameters(ctx: CheckContext) -> list[Finding]:
    model = ctx.model
    if model is None:
        return [
            Finding.make(
                "ADAPTER_NOT_ATTACHED",
                status="unsupported",
                component="model",
                severity="info",
                message="No model was provided; skipping trainable-parameter checks.",
            )
        ]

    expected_trainable = ctx.config.training.expected_trainable_patterns
    expected_frozen = ctx.config.training.expected_frozen_patterns

    findings: list[Finding] = []
    trainable_names = [n for n, p in model.named_parameters() if p.requires_grad]
    frozen_names = [n for n, p in model.named_parameters() if not p.requires_grad]

    if not trainable_names:
        findings.append(
            Finding.make(
                "NO_GRADIENT",
                status="failed",
                component="model",
                message="No trainable parameters found on the model (requires_grad is False everywhere).",
                recommendations=[
                    "Check that the adapter/head is attached and not accidentally frozen."
                ],
            )
        )
        return findings

    if expected_trainable:
        unexpected = [n for n in trainable_names if not _matches_any(n, expected_trainable)]
        if unexpected:
            findings.append(
                Finding.make(
                    "UNEXPECTED_TRAINABLE_PARAMETER",
                    status="warned",
                    component="model",
                    message=(
                        f"{len(unexpected)} trainable parameter(s) do not match any of the "
                        f"expected patterns {expected_trainable}."
                    ),
                    observations={"unexpected_examples": unexpected[:10]},
                )
            )
        matched = [n for n in trainable_names if _matches_any(n, expected_trainable)]
        if not matched:
            findings.append(
                Finding.make(
                    "ADAPTER_NOT_ATTACHED",
                    status="failed",
                    component="model",
                    message=(
                        f"None of the {len(trainable_names)} trainable parameter(s) match the "
                        f"expected trainable patterns {expected_trainable}. The adapter you intend "
                        "to train may not be attached."
                    ),
                )
            )

    if expected_frozen:
        wrongly_trainable = [n for n in trainable_names if _matches_any(n, expected_frozen)]
        if wrongly_trainable:
            findings.append(
                Finding.make(
                    "UNEXPECTED_TRAINABLE_PARAMETER",
                    status="failed",
                    component="model",
                    message=(
                        f"{len(wrongly_trainable)} parameter(s) matching expected-frozen patterns "
                        f"{expected_frozen} are trainable (requires_grad=True)."
                    ),
                    observations={"examples": wrongly_trainable[:10]},
                )
            )

    if not findings:
        findings.append(
            Finding.make(
                "ADAPTER_NOT_ATTACHED",
                status="passed",
                component="model",
                severity="info",
                message=(
                    f"{len(trainable_names)} trainable / {len(frozen_names)} frozen parameter(s); "
                    "trainable set matches configured expectations."
                ),
                observations={
                    "trainable_count": len(trainable_names),
                    "frozen_count": len(frozen_names),
                },
            )
        )
    return findings
