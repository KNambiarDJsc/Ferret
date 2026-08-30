"""Predicate builders: turn a Ferret check into a `still_fails(subset) -> bool` function."""

from __future__ import annotations

from collections.abc import Callable

from ferret.checks.base import Batch, CheckContext
from ferret.checks.supervision import check_zero_supervision
from ferret.config import FerretConfig


def zero_supervision_predicate(config: FerretConfig | None = None) -> Callable[[list[Batch]], bool]:
    config = config or FerretConfig.default()

    def predicate(batches: list[Batch]) -> bool:
        if not batches:
            return False
        ctx = CheckContext(config=config, batches=batches)
        findings = check_zero_supervision(ctx)
        return any(
            f.code == "ZERO_EFFECTIVE_SUPERVISION" and f.status == "failed" for f in findings
        )

    return predicate
