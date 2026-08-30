"""JSON report serialization."""

from __future__ import annotations

from ferret.models import Report


def to_json(report: Report, indent: int = 2) -> str:
    return report.model_dump_json(indent=indent)
