"""`explain.provider: remote` — roadmap.

Intended to call a user-selected, explicitly-configured remote LLM API with a
redacted, structured payload (finding codes, observed/expected/actual values —
never raw dataset content unless `privacy.capture_raw_examples` is set) and
validate the response against the deterministic report before display. Requires
`privacy.allow_network: true`. Not implemented in v0.1.
"""

from __future__ import annotations

from typing import Any

from ferret.errors import UnsupportedOperationError


class RemoteExplanationProvider:
    def __init__(self, api_base: str | None = None, api_key: str | None = None) -> None:
        self.api_base = api_base
        self.api_key = api_key

    def explain(self, report: dict[str, Any]) -> dict[str, Any]:
        raise UnsupportedOperationError(
            "explain.provider='remote' is not implemented in this release. "
            "Use 'off' (default, deterministic templates) or see docs/limitations.md."
        )
