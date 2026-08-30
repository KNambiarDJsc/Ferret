"""`explain.provider: local` — roadmap.

Intended to run a small local model (no network) over the redacted, structured
report to produce prose explanations, validated so any claim not traceable to
the deterministic report is rejected before being shown. Not implemented in
v0.1; raises UnsupportedOperationError rather than silently falling back so
callers don't mistake template output for a local-model explanation.
"""

from __future__ import annotations

from typing import Any

from ferret.errors import UnsupportedOperationError


class LocalExplanationProvider:
    def explain(self, report: dict[str, Any]) -> dict[str, Any]:
        raise UnsupportedOperationError(
            "explain.provider='local' is not implemented in this release. "
            "Use 'off' (default, deterministic templates) or see docs/limitations.md."
        )
