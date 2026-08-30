"""Reproduction: NONFINITE_GRADIENT.

A division by a near-zero denominator produces an exploding gradient that
overflows to Inf/NaN on the backward pass, even though the forward loss value
itself still looks like a normal, finite number.
"""

import sys

import torch
import torch.nn as nn

from ferret.probes.learning import run_smoke


class UnstableModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(1e-30))
        self.linear = nn.Linear(8, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Bug: dividing by a learnable near-zero scale explodes the gradient.
        return self.linear(x) / self.scale


def step_fn(model: nn.Module, batch: dict) -> torch.Tensor:
    logits = model(batch["x"])
    return nn.functional.cross_entropy(logits, batch["y"])


torch.manual_seed(0)
model = UnstableModel()
optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
batches = [{"x": torch.randn(4, 8), "y": torch.randint(0, 4, (4,))} for _ in range(3)]

result = run_smoke(model, optimizer, batches, step_fn)
failed = [f for f in result.findings if f.status == "failed" and f.code == "NONFINITE_GRADIENT"]
for f in result.findings:
    print(f"[{f.status.upper()}] [{f.code}] {f.message}")

sys.exit(1 if failed else 0)
