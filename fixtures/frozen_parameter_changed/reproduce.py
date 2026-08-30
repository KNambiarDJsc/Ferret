"""Reproduction: FROZEN_PARAMETER_CHANGED.

`body` is explicitly frozen (`requires_grad=False`), but a buggy manual
weight-averaging line mutates every parameter's `.data` in-place regardless of
`requires_grad`, so the "frozen" parameter moves anyway.
"""

import sys

import torch
import torch.nn as nn

from ferret.probes.learning import run_smoke


class TinyModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.body = nn.Linear(8, 16)
        self.head = nn.Linear(16, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(torch.relu(self.body(x)))


def step_fn(model: nn.Module, batch: dict) -> torch.Tensor:
    logits = model(batch["x"])
    loss = nn.functional.cross_entropy(logits, batch["y"])
    # Bug: an EMA/weight-averaging line that ignores requires_grad entirely.
    with torch.no_grad():
        for p in model.parameters():
            p.data.add_(torch.randn_like(p) * 1e-3)
    return loss


torch.manual_seed(0)
model = TinyModel()
for p in model.body.parameters():
    p.requires_grad_(False)
optimizer = torch.optim.SGD(model.head.parameters(), lr=0.1)
batches = [{"x": torch.randn(4, 8), "y": torch.randint(0, 4, (4,))} for _ in range(5)]

result = run_smoke(model, optimizer, batches, step_fn)
failed = [
    f for f in result.findings if f.status == "failed" and f.code == "FROZEN_PARAMETER_CHANGED"
]
for f in result.findings:
    print(f"[{f.status.upper()}] [{f.code}] {f.message}")

sys.exit(1 if failed else 0)
