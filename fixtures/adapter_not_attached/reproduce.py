"""Reproduction: ADAPTER_NOT_ATTACHED.

The adapter's declared target_modules don't match any module name in the base
model, so `peft_config` exists but the adapter has zero effect on the forward
pass — a classic silent no-op fine-tune.
"""

import sys
from types import SimpleNamespace

import torch.nn as nn

from ferret.checks.adapter import check_adapter_targets
from ferret.checks.base import CheckContext
from ferret.config import FerretConfig


class FakePeftModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.q_proj = nn.Linear(8, 8)
        self.v_proj = nn.Linear(8, 8)
        # Bug: config asks for "query"/"value", but modules are named "q_proj"/"v_proj".
        self.peft_config = {
            "default": SimpleNamespace(target_modules={"query", "value"}),
        }


ctx = CheckContext(config=FerretConfig.default(), model=FakePeftModel())
findings = check_adapter_targets(ctx)

failed = [f for f in findings if f.status == "failed"]
for f in findings:
    print(f"[{f.status.upper()}] [{f.code}] {f.message}")

sys.exit(1 if failed else 0)
