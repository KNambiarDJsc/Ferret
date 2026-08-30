"""Lightweight per-step sentinel logic shared by the runtime monitor.

Pure functions over already-gathered per-step data (no torch calls here) so
they're trivially unit-testable.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class StepObservation:
    step: int
    optimizer_id: int
    grad_missing: int
    grad_nonfinite: int
    grad_norm_mean: float
    update_norm_mean: float
    changed_frozen_count: int
    trainable_total: int = 0
    loss: float | None = None


def classify_step(obs: StepObservation) -> list[str]:
    """Returns a list of sentinel codes triggered by this single step's observation."""
    codes: list[str] = []
    if obs.grad_nonfinite > 0:
        codes.append("NONFINITE_GRADIENT")
    if obs.grad_missing > 0:
        codes.append("NO_GRADIENT")
    if obs.update_norm_mean == 0.0:
        codes.append("SKIPPED_OPTIMIZER_STEP")
    if obs.changed_frozen_count > 0:
        codes.append("FROZEN_PARAMETER_CHANGED")
    if obs.loss is not None:
        if obs.loss != obs.loss:  # NaN
            codes.append("NAN_LOSS")
        elif obs.loss in (float("inf"), float("-inf")):
            codes.append("INF_LOSS")
    return codes
