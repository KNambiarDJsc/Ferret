"""Plain torch state_dict comparison helpers (used by roundtrip/compare checks)."""

from __future__ import annotations

from dataclasses import dataclass, field

import torch


@dataclass
class StateDictDiff:
    only_in_a: list[str] = field(default_factory=list)
    only_in_b: list[str] = field(default_factory=list)
    shape_mismatch: list[str] = field(default_factory=list)
    value_mismatch: list[str] = field(default_factory=list)
    max_abs_error: float = 0.0


def compare_state_dicts(
    a: dict[str, torch.Tensor], b: dict[str, torch.Tensor], atol: float = 1e-6
) -> StateDictDiff:
    diff = StateDictDiff()
    keys_a, keys_b = set(a), set(b)
    diff.only_in_a = sorted(keys_a - keys_b)
    diff.only_in_b = sorted(keys_b - keys_a)

    max_err = 0.0
    for key in sorted(keys_a & keys_b):
        ta, tb = a[key], b[key]
        if tuple(ta.shape) != tuple(tb.shape):
            diff.shape_mismatch.append(key)
            continue
        err = (ta.float() - tb.float()).abs().max().item() if ta.numel() else 0.0
        max_err = max(max_err, err)
        if err > atol:
            diff.value_mismatch.append(key)
    diff.max_abs_error = max_err
    return diff
