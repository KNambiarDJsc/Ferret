"""Base abstractions shared by all contract checks."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Protocol

from ferret.config import FerretConfig
from ferret.models import CheckResult, Finding


@dataclass
class Batch:
    """A single sampled training example, framework-agnostic.

    `input_ids` / `labels` / `attention_mask` are plain nested lists so checks
    work without torch or transformers installed. Integration adapters
    (integrations/*.py) are responsible for converting real batches into this
    shape.
    """

    input_ids: list[int]
    labels: list[int] | None = None
    attention_mask: list[int] | None = None
    text: str | None = None
    source_index: int | None = None


@dataclass
class CheckContext:
    """Everything a check needs, gathered once per run and shared across checks."""

    config: FerretConfig
    batches: list[Batch] = field(default_factory=list)
    tokenizer: Any = None
    model: Any = None
    extra: dict[str, Any] = field(default_factory=dict)


class Check(Protocol):
    name: str
    component: str

    def run(self, ctx: CheckContext) -> CheckResult: ...


def run_check(name: str, component: str, fn, ctx: CheckContext) -> CheckResult:
    """Execute a check function, timing it and normalizing errors into an 'errored' result."""
    start = time.perf_counter()
    try:
        findings: list[Finding] = fn(ctx) or []
    except Exception as e:  # noqa: BLE001 - checks must never crash a whole run
        duration = (time.perf_counter() - start) * 1000
        return CheckResult(
            name=name,
            component=component,
            status="errored",
            duration_ms=duration,
            findings=[
                Finding.make(
                    "UNSUPPORTED_OPERATION",
                    status="errored",
                    component=component,
                    severity="info",
                    message=f"Check '{name}' raised an unexpected error: {e}",
                )
            ],
        )
    duration = (time.perf_counter() - start) * 1000
    if any(f.status == "failed" for f in findings):
        status = "failed"
    elif any(f.status == "warned" for f in findings):
        status = "warned"
    elif any(f.status == "unsupported" for f in findings):
        status = "unsupported"
    else:
        status = "passed"
    return CheckResult(
        name=name, component=component, status=status, duration_ms=duration, findings=findings
    )
