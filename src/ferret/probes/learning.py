"""The learning smoke test: run N real optimizer steps and verify the engineering
invariants that must hold for *any* learning to be happening at all.

This is the engine behind `ferret smoke` and `ferret.probes.learning.run_smoke()`.
It does not judge whether the model is learning something *useful* — only whether
gradients flow, updates land on the right parameters, frozen parameters stay
frozen, and numbers stay finite. Loss improvement is reported as a weak,
non-blocking signal (`LOSS_NOT_IMPROVING`), never as proof of correctness.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import torch

from ferret.constants import DEFAULT_IGNORED_LABEL_ID
from ferret.models import CheckResult, Finding
from ferret.probes.batch import valid_target_count
from ferret.probes.gradients import inspect_gradients
from ferret.probes.numerical import loss_status
from ferret.probes.parameters import ParamSnapshot, diff_parameters, snapshot_parameters

StepFn = Callable[[torch.nn.Module, Any], torch.Tensor]


@dataclass
class StepRecord:
    step: int
    loss: float
    loss_status: str
    grad_norm_mean: float
    valid_targets: int | None = None


@dataclass
class SmokeResult:
    steps_run: int
    step_records: list[StepRecord] = field(default_factory=list)
    findings: list[Finding] = field(default_factory=list)
    param_before: ParamSnapshot | None = None


def _labels_from_batch(batch: Any) -> torch.Tensor | None:
    if isinstance(batch, dict):
        return batch.get("labels")
    return getattr(batch, "labels", None)


def run_smoke(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    batches: list[Any],
    step_fn: StepFn,
    *,
    ignored_label_id: int = DEFAULT_IGNORED_LABEL_ID,
    zero_supervision_ok: bool = False,
) -> SmokeResult:
    if not batches:
        return SmokeResult(
            steps_run=0,
            findings=[
                Finding.make(
                    "UNSUPPORTED_OPERATION",
                    status="unsupported",
                    component="learning",
                    severity="info",
                    message="No batches were provided to the learning smoke test.",
                )
            ],
        )

    before = snapshot_parameters(model)
    result = SmokeResult(steps_run=0, param_before=before)
    findings: list[Finding] = []

    saw_no_grad_step = False
    saw_nonfinite_grad_step = False
    saw_nan_loss = False
    saw_inf_loss = False
    saw_zero_supervision_step = False
    missing_grad_names: set[str] = set()
    nonfinite_grad_names: set[str] = set()

    for i, batch in enumerate(batches):
        optimizer.zero_grad(set_to_none=True)
        loss = step_fn(model, batch)
        status = loss_status(loss)
        if status == "nan":
            saw_nan_loss = True
        elif status == "inf":
            saw_inf_loss = True
        else:
            loss.backward()

        grads = inspect_gradients(model)
        if status == "finite":
            if grads.missing:
                saw_no_grad_step = True
                missing_grad_names.update(grads.missing)
            if grads.nonfinite:
                saw_nonfinite_grad_step = True
                nonfinite_grad_names.update(grads.nonfinite)
            optimizer.step()

        labels = _labels_from_batch(batch)
        valid_targets = None
        if labels is not None:
            valid_targets = valid_target_count(labels, ignored_label_id)
            if valid_targets == 0:
                saw_zero_supervision_step = True

        mean_norm = (sum(grads.norms.values()) / len(grads.norms)) if grads.norms else 0.0
        result.step_records.append(
            StepRecord(
                step=i,
                loss=float(loss.detach().item()) if status == "finite" else float("nan"),
                loss_status=status,
                grad_norm_mean=mean_norm,
                valid_targets=valid_targets,
            )
        )
        result.steps_run += 1

    if saw_nan_loss:
        findings.append(
            Finding.make(
                "NAN_LOSS",
                status="failed",
                component="learning",
                message="Loss was NaN on at least one smoke-test step.",
            )
        )
    if saw_inf_loss:
        findings.append(
            Finding.make(
                "INF_LOSS",
                status="failed",
                component="learning",
                message="Loss was infinite on at least one smoke-test step.",
            )
        )
    if saw_no_grad_step:
        findings.append(
            Finding.make(
                "NO_GRADIENT",
                status="failed",
                component="learning",
                message=(
                    f"{len(missing_grad_names)} trainable parameter(s) received no gradient on "
                    "at least one smoke-test step."
                ),
                observations={"missing_examples": sorted(missing_grad_names)[:10]},
                recommendations=[
                    "Check that the loss actually depends on the trainable parameters "
                    "(no detach()/no_grad() in the forward path, no stop-gradient bug).",
                ],
            )
        )
    if saw_nonfinite_grad_step:
        findings.append(
            Finding.make(
                "NONFINITE_GRADIENT",
                status="failed",
                component="learning",
                observations={"nonfinite_examples": sorted(nonfinite_grad_names)[:10]},
                message="At least one step produced NaN/Inf gradients on a trainable parameter.",
            )
        )
    if saw_zero_supervision_step and not zero_supervision_ok:
        findings.append(
            Finding.make(
                "ZERO_EFFECTIVE_SUPERVISION",
                status="failed",
                component="learning",
                message="At least one smoke-test batch had zero valid target tokens.",
            )
        )

    diff = diff_parameters(before, model)
    if diff.unchanged_trainable:
        findings.append(
            Finding.make(
                "NO_PARAMETER_UPDATE",
                status="failed",
                component="learning",
                message=(
                    f"{len(diff.unchanged_trainable)} trainable parameter(s) did not change "
                    f"after {result.steps_run} step(s) despite requires_grad=True."
                ),
                observations={"unchanged_examples": diff.unchanged_trainable[:10]},
                recommendations=[
                    "Confirm these parameters are in the optimizer's param_groups.",
                    "Confirm the learning rate for their param group is not 0.",
                ],
            )
        )
    if diff.changed_frozen:
        findings.append(
            Finding.make(
                "FROZEN_PARAMETER_CHANGED",
                status="failed",
                component="learning",
                message=(
                    f"{len(diff.changed_frozen)} parameter(s) with requires_grad=False changed "
                    "value during the smoke test (e.g. in-place buffer mutation, or an optimizer "
                    "that was constructed before freezing)."
                ),
                observations={"changed_examples": diff.changed_frozen[:10]},
            )
        )

    finite_losses = [r.loss for r in result.step_records if r.loss_status == "finite"]
    if len(finite_losses) >= 4:
        first_half = finite_losses[: len(finite_losses) // 2]
        second_half = finite_losses[len(finite_losses) // 2 :]
        if sum(second_half) / len(second_half) >= sum(first_half) / len(first_half):
            findings.append(
                Finding.make(
                    "LOSS_NOT_IMPROVING",
                    status="warned",
                    component="learning",
                    message=(
                        "Loss did not decrease from the first half to the second half of the "
                        "smoke test. This is a weak signal (short runs are noisy) - it does not "
                        "by itself indicate a bug."
                    ),
                    observations={
                        "first_half_mean": sum(first_half) / len(first_half),
                        "second_half_mean": sum(second_half) / len(second_half),
                    },
                )
            )

    if not findings:
        findings.append(
            Finding.make(
                "NO_GRADIENT",
                status="passed",
                component="learning",
                severity="info",
                message=(
                    f"Completed {result.steps_run} smoke-test step(s): gradients flowed, "
                    "trainable parameters updated, frozen parameters were untouched, and "
                    "loss stayed finite."
                ),
            )
        )

    result.findings = findings
    return result


def smoke_check_results(result: SmokeResult) -> list[CheckResult]:
    status = (
        "failed"
        if any(f.status == "failed" for f in result.findings)
        else ("warned" if any(f.status == "warned" for f in result.findings) else "passed")
    )
    return [
        CheckResult(
            name="learning_smoke",
            component="learning",
            status=status,
            duration_ms=0.0,
            findings=result.findings,
        )
    ]
