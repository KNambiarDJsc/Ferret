"""Reproduction: CHECKPOINT_RELOAD_DIVERGENCE.

The checkpoint is saved with `strict` key filtering that drops a buffer
(`running_offset`) the forward pass depends on. The file loads without any
I/O error — the bug only shows up when you compare *behavior* before and
after reload, which is exactly what this checks.
"""

import sys

import torch
import torch.nn as nn

from ferret.differential.comparator import compare_tensors
from ferret.differential.tolerances import ToleranceProfile


class ModelWithBuffer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.linear = nn.Linear(8, 4)
        self.register_buffer("running_offset", torch.randn(4))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x) + self.running_offset


torch.manual_seed(0)
model = ModelWithBuffer()
model.eval()
example = torch.randn(2, 8)
with torch.no_grad():
    before = model(example)

# Bug: only `state_dict()` filtered to parameters (buffers dropped) gets saved.
param_only_state = {k: v for k, v in model.state_dict().items() if "running_offset" not in k}

reloaded = ModelWithBuffer()
reloaded.running_offset.zero_()  # fresh module's default buffer, never overwritten
reloaded.load_state_dict(param_only_state, strict=False)
reloaded.eval()
with torch.no_grad():
    after = reloaded(example)

cmp = compare_tensors(before, after, name="checkpoint_reload", tolerance=ToleranceProfile.strict())
print(f"[{cmp.status}] max_abs_error={cmp.max_abs_error}")

sys.exit(0 if cmp.status in ("EXACT", "NUMERICALLY_EQUIVALENT") else 1)
