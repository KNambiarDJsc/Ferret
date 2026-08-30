"""Runs a candidate implementation against a reference implementation across fixture cases."""

from __future__ import annotations

from ferret.differential.comparator import compare_tensors
from ferret.differential.fixtures import (
    CANDIDATE_IMPLEMENTATIONS,
    REFERENCE_IMPLEMENTATIONS,
    masked_lm_loss_cases,
)
from ferret.differential.tolerances import ToleranceProfile
from ferret.errors import UnsupportedOperationError
from ferret.models import ComparisonResult, Finding


def run_differential(
    candidate: str, reference: str, tolerance: ToleranceProfile | None = None
) -> list[ComparisonResult]:
    if candidate not in CANDIDATE_IMPLEMENTATIONS:
        raise UnsupportedOperationError(
            f"Unknown candidate implementation '{candidate}'. "
            f"Available: {sorted(CANDIDATE_IMPLEMENTATIONS)}"
        )
    if reference not in REFERENCE_IMPLEMENTATIONS:
        raise UnsupportedOperationError(
            f"Unknown reference implementation '{reference}'. "
            f"Available: {sorted(REFERENCE_IMPLEMENTATIONS)}"
        )

    candidate_fn = CANDIDATE_IMPLEMENTATIONS[candidate]
    reference_fn = REFERENCE_IMPLEMENTATIONS[reference]
    tolerance = tolerance or ToleranceProfile.default()

    results: list[ComparisonResult] = []
    for case in masked_lm_loss_cases():
        ref_out = reference_fn(case)
        cand_out = candidate_fn(case)
        cmp = compare_tensors(
            ref_out.reshape(1),
            cand_out.reshape(1),
            name=f"masked_lm_loss::{case.name}",
            tolerance=tolerance,
        )
        if cmp.status == "SEMANTICALLY_DIVERGENT":
            cmp.findings.append(
                Finding.make(
                    "REFERENCE_KERNEL_DIVERGENCE",
                    status="failed",
                    component="differential",
                    message=(
                        f"Candidate '{candidate}' diverges from reference '{reference}' on case "
                        f"'{case.name}' (max_abs_error={cmp.max_abs_error})."
                    ),
                )
            )
        results.append(cmp)
    return results
