"""The default explanation provider: deterministic templates, no LLM, no network."""

from __future__ import annotations

from typing import Any

from ferret.explain.templates import explain_finding
from ferret.models import Report


class DisabledExplanationProvider:
    """`explain.provider: off` (the default)."""

    def explain(self, report: dict[str, Any]) -> dict[str, Any]:
        parsed = Report.model_validate(report) if not isinstance(report, Report) else report
        return {
            "summary": f"{len(parsed.findings)} finding(s) evaluated deterministically.",
            "findings": [
                explain_finding(f) for f in parsed.findings if f.status in ("failed", "warned")
            ],
            "authoritative": False,
        }
