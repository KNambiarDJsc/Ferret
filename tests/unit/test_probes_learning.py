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


def _step_fn(model, batch):
    logits = model(batch["x"])
    return nn.functional.cross_entropy(logits, batch["y"])


def _batches(n=5):
    torch.manual_seed(0)
    return [{"x": torch.randn(4, 8), "y": torch.randint(0, 4, (4,))} for _ in range(n)]


def test_valid_training_has_no_failed_findings():
    model = TinyModel()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    result = run_smoke(model, optimizer, _batches(), _step_fn)
    assert not any(f.status == "failed" for f in result.findings)


def test_detached_forward_triggers_no_gradient():
    class Buggy(nn.Module):
        def __init__(self):
            super().__init__()
            self.body = nn.Linear(8, 16)
            self.head = nn.Linear(16, 4)

        def forward(self, x):
            return self.head(self.body(x).detach())

    model = Buggy()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    result = run_smoke(model, optimizer, _batches(), _step_fn)
    codes = {f.code for f in result.findings if f.status == "failed"}
    assert "NO_GRADIENT" in codes


def test_optimizer_missing_subset_triggers_no_parameter_update():
    model = TinyModel()
    optimizer = torch.optim.SGD(model.head.parameters(), lr=0.1)
    result = run_smoke(model, optimizer, _batches(), _step_fn)
    codes = {f.code for f in result.findings if f.status == "failed"}
    assert "NO_PARAMETER_UPDATE" in codes


def test_external_mutation_triggers_frozen_parameter_changed():
    model = TinyModel()
    for p in model.body.parameters():
        p.requires_grad_(False)
    optimizer = torch.optim.SGD(model.head.parameters(), lr=0.1)

    def step_fn(model, batch):
        loss = _step_fn(model, batch)
        with torch.no_grad():
            for p in model.parameters():
                p.data.add_(0.01)
        return loss

    result = run_smoke(model, optimizer, _batches(), step_fn)
    codes = {f.code for f in result.findings if f.status == "failed"}
    assert "FROZEN_PARAMETER_CHANGED" in codes


def test_nan_loss_detected():
    model = nn.Linear(8, 4)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

    def step_fn(model, batch):
        logits = model(batch["x"])
        return nn.functional.cross_entropy(logits, batch["y"], ignore_index=-100)

    batches = [{"x": torch.randn(4, 8), "y": torch.full((4,), -100, dtype=torch.long)}]
    result = run_smoke(model, optimizer, batches, step_fn)
    codes = {f.code for f in result.findings if f.status == "failed"}
    assert "NAN_LOSS" in codes


def test_empty_batches_is_unsupported():
    model = TinyModel()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    result = run_smoke(model, optimizer, [], _step_fn)
    assert result.steps_run == 0
    assert all(f.status != "failed" for f in result.findings)
