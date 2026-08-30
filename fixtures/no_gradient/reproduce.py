"""Reproduction: NO_GRADIENT.

A `.detach()` sits between the trainable parameters and the loss, so
`requires_grad=True` is true but no gradient ever reaches the parameters.
"""

import sys

import torch
import torch.nn as nn

from ferret.probes.learning import run_smoke


class BuggyModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.body = nn.Linear(8, 16)
        self.head = nn.Linear(16, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        hidden = self.body(x).detach()  # bug: severs the graph
        return self.head(hidden)


def step_fn(model: nn.Module, batch: dict) -> torch.Tensor:
    logits = model(batch["x"])
    return nn.functional.cross_entropy(logits, batch["y"])


torch.manual_seed(0)
model = BuggyModel()
optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
batches = [{"x": torch.randn(4, 8), "y": torch.randint(0, 4, (4,))} for _ in range(5)]

result = run_smoke(model, optimizer, batches, step_fn)
failed = [f for f in result.findings if f.status == "failed" and f.code == "NO_GRADIENT"]
for f in result.findings:
    print(f"[{f.status.upper()}] [{f.code}] {f.message}")

sys.exit(1 if failed else 0)
