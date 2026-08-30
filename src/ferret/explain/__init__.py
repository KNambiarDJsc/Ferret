"""Optional, non-authoritative explanation layer. Deterministic templates ('off') by default."""

from __future__ import annotations

from ferret.explain.disabled import DisabledExplanationProvider
from ferret.explain.local import LocalExplanationProvider
from ferret.explain.remote import RemoteExplanationProvider


def get_provider(name: str):
    return {
        "off": DisabledExplanationProvider,
        "local": LocalExplanationProvider,
        "remote": RemoteExplanationProvider,
    }[name]()
