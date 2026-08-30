"""Environment sanity checks (versions, CUDA availability) — informational, non-blocking."""

from __future__ import annotations

from ferret.checks.base import CheckContext
from ferret.models import EnvironmentSnapshot, Finding


def check_environment(ctx: CheckContext) -> list[Finding]:
    snap = EnvironmentSnapshot.capture()
    findings: list[Finding] = []
    if snap.torch_version is None:
        findings.append(
            Finding.make(
                "UNSUPPORTED_OPERATION",
                status="unsupported",
                component="environment",
                severity="info",
                message="PyTorch is not importable; model/gradient checks will be skipped.",
            )
        )
    else:
        findings.append(
            Finding.make(
                "UNSUPPORTED_OPERATION",
                status="passed",
                component="environment",
                severity="info",
                message=f"torch {snap.torch_version} available (cuda={snap.cuda_available}).",
                observations={
                    "torch_version": snap.torch_version,
                    "cuda_available": snap.cuda_available,
                },
            )
        )
    return findings
