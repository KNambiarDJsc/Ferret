"""Delta-debugging (ddmin-style) reduction of a failing list to a minimal failing subset.

Used to shrink a failing dataset/batch list down to the smallest example set that
still reproduces a finding, and to shrink a single example's sequence length.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TypeVar

T = TypeVar("T")
Predicate = Callable[[list[T]], bool]


def ddmin(items: Sequence[T], still_fails: Predicate) -> list[T]:
    """Classic delta-debugging minimization.

    `still_fails(subset)` must return True iff the subset reproduces the failure.
    Assumes `still_fails(list(items))` is already True.
    """
    current = list(items)
    n = 2
    while len(current) >= 2:
        chunk_size = max(1, len(current) // n)
        chunks = [current[i : i + chunk_size] for i in range(0, len(current), chunk_size)]

        reduced = False
        for chunk in chunks:
            complement = _complement(current, chunk)
            if len(complement) < len(current) and still_fails(complement):
                current = complement
                n = max(n - 1, 2)
                reduced = True
                break
        if reduced:
            continue

        if n >= len(current):
            break
        n = min(n * 2, len(current))

    return current


def _complement(current: list[T], chunk: list[T]) -> list[T]:
    chunk_ids = {id(x) for x in chunk}
    return [x for x in current if id(x) not in chunk_ids]


def minimize_sequence_length(
    tokens: Sequence[int], still_fails: Callable[[list[int]], bool], min_length: int = 1
) -> list[int]:
    """Binary-search style shrink of a token sequence's length from the end,
    keeping the prefix that still reproduces the failure."""
    current = list(tokens)
    lo, hi = min_length, len(current)
    best = current
    while lo < hi:
        mid = (lo + hi) // 2
        candidate = current[:mid]
        if still_fails(candidate):
            best = candidate
            hi = mid
        else:
            lo = mid + 1
    return best
