"""Reproduction: NAN_LOSS.

`torch.nn.functional.cross_entropy` with `ignore_index` returns NaN when every
target in the batch is the ignored index — the same underlying data bug as
`zero_supervision`, but caught by the learning smoke test instead of the
static supervision check (useful when the model is not tokenizer-aware).
"""

import sys

import torch
import torch.nn as nn

from ferret.probes.learning import run_smoke


class TinyModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.linear = nn.Linear(8, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)


def step_fn(model: nn.Module, batch: dict) -> torch.Tensor:
    logits = model(batch["x"])
    return nn.functional.cross_entropy(logits, batch["y"], ignore_index=-100)


torch.manual_seed(0)
model = TinyModel()
optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
batches = [
    {"x": torch.randn(4, 8), "y": torch.full((4,), -100, dtype=torch.long)} for _ in range(3)
]

result = run_smoke(model, optimizer, batches, step_fn)
failed = [f for f in result.findings if f.status == "failed" and f.code == "NAN_LOSS"]
for f in result.findings:
    print(f"[{f.status.upper()}] [{f.code}] {f.message}")

sys.exit(1 if failed else 0)
