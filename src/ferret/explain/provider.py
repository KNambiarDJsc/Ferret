"""Provider-neutral explanation interface.

An ExplanationProvider receives a redacted, structured report and returns a
structured explanation. It can never change severity, PASS/FAIL status, or
execute patches — `authoritative` in its output is always False, and Ferret's
report renderers never read explanation output when deciding exit codes.
"""

from __future__ import annotations

from typing import Any, Protocol


class ExplanationProvider(Protocol):
    def explain(self, report: dict[str, Any]) -> dict[str, Any]: ...
