"""Optional TRL integration stub.

TRL's `SFTTrainer` ultimately builds on the same HF `Trainer` + `torch.optim.Optimizer`
primitives that `ferret.monitor()` already observes transparently, so no TRL-specific
runtime hook is required. This module exists as the documented extension point for
TRL-specific dataset-format checks (e.g. `dataset_text_field`, packing) — not yet
implemented. Calling it returns UNSUPPORTED_OPERATION rather than guessing.
"""

from __future__ import annotations

from ferret.errors import UnsupportedOperationError


def check_trl_dataset_format(*_args, **_kwargs) -> None:
    raise UnsupportedOperationError(
        "TRL-specific dataset format checks are not implemented yet. "
        "Use `ferret check` / `ferret monitor` directly against the underlying "
        "tokenizer and optimizer, which work with TRL's Trainer unchanged."
    )
