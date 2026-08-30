"""Report-facing re-exports. The domain models live in `ferret.models`; this module exists
so renderers (`terminal.py`, `sarif.py`, `html.py`) have a single, stable import surface."""

from __future__ import annotations

from ferret.models import CheckResult, ComparisonResult, Finding, Report

__all__ = ["Report", "Finding", "CheckResult", "ComparisonResult"]
