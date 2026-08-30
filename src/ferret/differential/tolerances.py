"""Declared tolerance policies for numerical comparisons.

A comparison is never judged against a hardcoded magic number — every
ComparisonResult records which named tolerance profile it was judged under.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ToleranceProfile:
    name: str
    atol: float
    rtol: float
    min_cosine_similarity: float

    @classmethod
    def default(cls) -> ToleranceProfile:
        return cls(name="default", atol=1e-4, rtol=1e-3, min_cosine_similarity=0.999)

    @classmethod
    def strict(cls) -> ToleranceProfile:
        return cls(name="strict", atol=1e-6, rtol=1e-5, min_cosine_similarity=0.99999)

    @classmethod
    def quantization(cls) -> ToleranceProfile:
        return cls(name="quantization", atol=5e-2, rtol=5e-2, min_cosine_similarity=0.98)


PROFILES = {
    "default": ToleranceProfile.default(),
    "strict": ToleranceProfile.strict(),
    "quantization": ToleranceProfile.quantization(),
}
