"""The offline, CPU-only, dependency-free `ferret demo`.

Builds four tiny synthetic PyTorch scenarios entirely in-memory (no network, no
model download, no GPU) and runs real Ferret checks/probes against each one:
one passing training run, and three of the most common silent failures.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from ferret.checks.base import Batch, CheckContext
from ferret.checks.supervision import check_zero_supervision
from ferret.config import FerretConfig
from ferret.differential.comparator import compare_tensors
from ferret.differential.tolerances import ToleranceProfile
from ferret.models import CheckResult, Finding
from ferret.probes.learning import run_smoke


class TinyModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.body = nn.Linear(8, 16)
        self.head = nn.Linear(16, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(torch.relu(self.body(x)))


def _step_fn(model: nn.Module, batch: dict) -> torch.Tensor:
    logits = model(batch["x"])
    return nn.functional.cross_entropy(logits, batch["y"])


def scenario_valid_training() -> CheckResult:
    torch.manual_seed(0)
    model = TinyModel()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.3)
    # A fixed, repeated (memorization) batch keeps the loss trajectory clean for the demo -
    # LOSS_NOT_IMPROVING is a real, useful signal, but it's noisy over a handful of freshly
    # resampled batches, which isn't what this "everything is fine" scenario is meant to show.
    fixed_x, fixed_y = torch.randn(4, 8), torch.randint(0, 4, (4,))
    batches = [{"x": fixed_x, "y": fixed_y} for _ in range(30)]
    result = run_smoke(model, optimizer, batches, _step_fn)
    status = "failed" if any(f.status == "failed" for f in result.findings) else "passed"
    return CheckResult(
        name="demo_valid_training", component="learning", status=status, findings=result.findings
    )


def scenario_zero_supervision() -> CheckResult:
    batches = [Batch(input_ids=list(range(16)), labels=[-100] * 16) for _ in range(4)]
    ctx = CheckContext(config=FerretConfig.default(), batches=batches)
    findings = check_zero_supervision(ctx)
    status = "failed" if any(f.status == "failed" for f in findings) else "passed"
    return CheckResult(
        name="demo_zero_supervision", component="supervision", status=status, findings=findings
    )


def scenario_no_parameter_update() -> CheckResult:
    torch.manual_seed(1)
    model = TinyModel()
    # Bug: optimizer only registers `head`, so `body` never updates despite requires_grad=True.
    optimizer = torch.optim.SGD(model.head.parameters(), lr=0.1)
    batches = [{"x": torch.randn(4, 8), "y": torch.randint(0, 4, (4,))} for _ in range(5)]
    result = run_smoke(model, optimizer, batches, _step_fn)
    status = "failed" if any(f.status == "failed" for f in result.findings) else "passed"
    return CheckResult(
        name="demo_no_parameter_update",
        component="learning",
        status=status,
        findings=result.findings,
    )


def scenario_checkpoint_roundtrip() -> CheckResult:
    torch.manual_seed(2)
    model = TinyModel()
    model.eval()
    example = torch.randn(2, 8)
    with torch.no_grad():
        before = model(example)

    state = model.state_dict()
    reloaded = TinyModel()
    reloaded.load_state_dict(state)
    reloaded.eval()
    with torch.no_grad():
        after = reloaded(example)

    cmp = compare_tensors(
        before, after, name="demo_checkpoint_roundtrip", tolerance=ToleranceProfile.strict()
    )
    status = "passed" if cmp.status in ("EXACT", "NUMERICALLY_EQUIVALENT") else "failed"
    findings = list(cmp.findings) or [
        Finding.make(
            "CHECKPOINT_RELOAD_DIVERGENCE",
            status="passed" if status == "passed" else "failed",
            component="artifacts",
            severity="info",
            message=f"Reloaded checkpoint output matches original (status={cmp.status}).",
        )
    ]
    return CheckResult(
        name="demo_checkpoint_roundtrip", component="artifacts", status=status, findings=findings
    )


def run_demo() -> list[CheckResult]:
    return [
        scenario_valid_training(),
        scenario_zero_supervision(),
        scenario_no_parameter_update(),
        scenario_checkpoint_roundtrip(),
    ]


__all__ = ["run_demo"]
