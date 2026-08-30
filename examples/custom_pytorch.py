"""A minimal, correct PyTorch training loop, used as the `ferret smoke` example target.

Run it directly:

    python examples/custom_pytorch.py

Or run it under Ferret's smoke test (bounds it to N optimizer.step() calls and
verifies gradients flow, trainable parameters move, and nothing goes non-finite):

    ferret smoke examples/custom_pytorch.py --steps 20

No Ferret imports are required in this file — that's the point. `ferret smoke`
observes any script that trains with a standard `torch.optim.Optimizer`.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class TinyMLP(nn.Module):
    def __init__(self, in_features: int = 16, hidden: int = 32, out_features: int = 4) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, hidden),
            nn.ReLU(),
            nn.Linear(hidden, out_features),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def main() -> None:
    torch.manual_seed(0)
    model = TinyMLP()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
    loss_fn = nn.CrossEntropyLoss()

    for step in range(1000):
        x = torch.randn(8, 16)
        y = torch.randint(0, 4, (8,))

        optimizer.zero_grad()
        logits = model(x)
        loss = loss_fn(logits, y)
        loss.backward()
        optimizer.step()

        if step % 100 == 0:
            print(f"step={step} loss={loss.item():.4f}")


if __name__ == "__main__":
    main()
