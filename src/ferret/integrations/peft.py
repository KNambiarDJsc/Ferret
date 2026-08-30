"""Optional PEFT integration. Model-level adapter checks (checks/adapter.py) duck-type against
`peft_config` and work without importing `peft` at all — this module is only needed for the
handful of operations that require the real library (merging, loading)."""

from __future__ import annotations

from typing import Any

from ferret.errors import UnsupportedOperationError


def _require_peft():
    try:
        import peft

        return peft
    except ImportError as e:
        raise UnsupportedOperationError(
            "The `peft` package is not installed. Install with `pip install ferret-verify[peft]` "
            "to merge/load LoRA adapters. Static adapter_config.json checks work without it."
        ) from e


def load_adapter(base_model: Any, adapter_path: str) -> Any:
    peft = _require_peft()
    return peft.PeftModel.from_pretrained(base_model, adapter_path)


def merge_adapter(peft_model: Any) -> Any:
    _require_peft()
    return peft_model.merge_and_unload()
