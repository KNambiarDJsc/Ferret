"""`ferret.monitor()` — wrap a real training loop and get a report at the end.

    from ferret import monitor

    with monitor(output_dir=".ferret/runs/run-001") as run:
        train()
        run.log_loss(loss.item())  # optional, enriches events with loss values

No changes to the training loop are required beyond the `with` block: Ferret
observes every `torch.optim.Optimizer.step()` call transparently. Calling
`run.log_loss(...)` is optional and only adds loss values to the most recent
event for correlation — it does not change what's checked.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import TracebackType

from ferret.models import CheckResult, Finding
from ferret.runtime.hooks import OptimizerStepInterceptor, StepLimitReached
from ferret.runtime.recorder import Recorder


class MonitorRun:
    def __init__(
        self, output_dir: str | Path, sample_rate: float = 1.0, max_steps: int | None = None
    ) -> None:
        self.output_dir = Path(output_dir)
        self.recorder = Recorder(self.output_dir)
        self._interceptor = OptimizerStepInterceptor(
            self.recorder, sample_rate=sample_rate, max_steps=max_steps
        )
        self.step_limit_reached = False

    def log_loss(self, value: float) -> None:
        self.recorder.emit("loss", value=value)

    def __enter__(self) -> MonitorRun:
        self._interceptor.__enter__()
        self.recorder.emit("monitor_started")
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> bool:
        self._interceptor.__exit__(exc_type, exc, tb)
        suppress = isinstance(exc, StepLimitReached)
        if suppress:
            self.step_limit_reached = True
        self.recorder.emit(
            "monitor_finished", error=None if suppress else (str(exc) if exc else None)
        )
        self._write_report()
        self.recorder.close()
        return suppress

    def _write_report(self) -> None:
        findings: list[Finding] = []
        step_events = [e for e in self.recorder.events if e["type"] == "optimizer_step"]
        triggered: dict[str, int] = {}
        for e in step_events:
            for code in e.get("sentinel_codes", []):
                triggered[code] = triggered.get(code, 0) + 1

        for code, count in triggered.items():
            findings.append(
                Finding.make(
                    code,
                    status="failed" if code != "SKIPPED_OPTIMIZER_STEP" else "warned",
                    component="runtime",
                    message=f"Sentinel '{code}' triggered on {count}/{len(step_events)} observed step(s).",
                    observations={"trigger_count": count, "observed_steps": len(step_events)},
                )
            )
        uncovered = self._interceptor.uncovered_trainable_count
        if uncovered:
            findings.append(
                Finding.make(
                    "NO_PARAMETER_UPDATE",
                    status="failed",
                    component="runtime",
                    message=(
                        f"{uncovered} trainable parameter(s) (requires_grad=True) were never "
                        "seen in any observed optimizer's param_groups (best-effort detection "
                        "based on the call stack at the first optimizer step; see docs/limitations.md)."
                    ),
                    observations={
                        "uncovered_shapes": self._interceptor.uncovered_trainable_shapes[:10]
                    },
                    recommendations=[
                        "Confirm every trainable submodule's parameters were passed to the "
                        "optimizer that was actually constructed for training.",
                    ],
                )
            )

        if not findings and step_events:
            findings.append(
                Finding.make(
                    "NO_GRADIENT",
                    status="passed",
                    component="runtime",
                    severity="info",
                    message=f"Observed {len(step_events)} optimizer step(s); no sentinels triggered.",
                )
            )

        status = (
            "failed"
            if any(f.status == "failed" for f in findings)
            else ("warned" if any(f.status == "warned" for f in findings) else "passed")
        )
        result = CheckResult(
            name="runtime_monitor", component="runtime", status=status, findings=findings
        )
        report_path = self.output_dir / "report.json"
        report_path.write_text(
            json.dumps({"check_results": [result.model_dump()]}, indent=2, default=str),
            encoding="utf-8",
        )
        latest = self.output_dir.parent / "latest"
        try:
            if latest.exists() or latest.is_symlink():
                latest.unlink()
            latest.symlink_to(self.output_dir.name, target_is_directory=True)
        except OSError:
            pass  # Symlinks may be unavailable (e.g. unprivileged Windows); non-fatal.


def monitor(
    output_dir: str | Path = ".ferret/runs/run",
    sample_rate: float = 1.0,
    max_steps: int | None = None,
) -> MonitorRun:
    return MonitorRun(output_dir, sample_rate=sample_rate, max_steps=max_steps)
