"""Mutation guards: for each critical check, prove that *disabling* it changes the observable
outcome on a known-bad fixture. If one of these tests can't tell the difference between the
real check and a neutered no-op, the check is dead weight — these tests exist to prevent that
regression (see CONTRIBUTING.md's "every fixed bug gets a regression fixture" policy applied
to the checks themselves, not just their targets)."""

from __future__ import annotations

import json

import torch
import torch.nn as nn
from safetensors.torch import save_file

from ferret.artifacts import checkpoint as checkpoint_module
from ferret.checks import adapter as adapter_module
from ferret.checks import registry as registry_module
from ferret.checks.adapter import check_adapter_targets
from ferret.checks.base import Batch, CheckContext
from ferret.config import FerretConfig
from ferret.models import Report, RunManifest
from ferret.probes import learning as learning_module
from ferret.probes.learning import run_smoke


def test_zero_supervision_guard(monkeypatch):
    """If the zero-supervision check were silently disabled, `ferret check` would exit 0
    (pass) on a dataset with zero valid labels instead of 2 (blocking failure) -- the stake
    this check exists to prevent."""
    batches = [Batch(input_ids=list(range(8)), labels=[-100] * 8) for _ in range(3)]
    ctx = CheckContext(config=FerretConfig.default(), batches=batches)

    real_results = registry_module.run_all_checks(ctx)
    real_report = Report(run=RunManifest(command="check"), check_results=real_results)
    assert real_report.exit_code() == 2, "sanity: fixture must actually block"

    neutered_checks = [
        (name, component, fn)
        for name, component, fn in registry_module.CONTRACT_CHECKS
        if name != "zero_supervision"
    ]
    monkeypatch.setattr(registry_module, "CONTRACT_CHECKS", neutered_checks)
    neutered_results = registry_module.run_all_checks(ctx)
    neutered_report = Report(run=RunManifest(command="check"), check_results=neutered_results)
    assert neutered_report.exit_code() == 0, (
        "with the zero-supervision check removed, this known-bad dataset must slip through -- "
        "proving the check (not some other check) is what catches this bug"
    )


def test_no_gradient_guard(monkeypatch):
    class Buggy(nn.Module):
        def __init__(self):
            super().__init__()
            self.body = nn.Linear(4, 4)
            self.head = nn.Linear(4, 2)

        def forward(self, x):
            return self.head(self.body(x).detach())

    def step_fn(model, batch):
        return nn.functional.cross_entropy(model(batch["x"]), batch["y"])

    model = Buggy()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    batches = [{"x": torch.randn(2, 4), "y": torch.randint(0, 2, (2,))} for _ in range(3)]

    real_result = run_smoke(model, optimizer, batches, step_fn)
    assert any(f.code == "NO_GRADIENT" and f.status == "failed" for f in real_result.findings)

    from ferret.probes import gradients as gradients_module

    class AlwaysCleanReport:
        missing = []
        nonfinite = []
        norms = {}

    monkeypatch.setattr(gradients_module, "inspect_gradients", lambda model: AlwaysCleanReport())
    monkeypatch.setattr(learning_module, "inspect_gradients", lambda model: AlwaysCleanReport())

    model2 = Buggy()
    optimizer2 = torch.optim.SGD(model2.parameters(), lr=0.1)
    neutered_result = run_smoke(model2, optimizer2, batches, step_fn)
    assert not any(
        f.code == "NO_GRADIENT" and f.status == "failed" for f in neutered_result.findings
    ), (
        "with gradient inspection neutered, the NO_GRADIENT bug must go undetected -- proving "
        "the real inspect_gradients() call is load-bearing, not dead code"
    )


def test_no_parameter_update_guard(monkeypatch):
    class TinyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.body = nn.Linear(4, 4)
            self.head = nn.Linear(4, 2)

        def forward(self, x):
            return self.head(torch.relu(self.body(x)))

    def step_fn(model, batch):
        return nn.functional.cross_entropy(model(batch["x"]), batch["y"])

    model = TinyModel()
    optimizer = torch.optim.SGD(model.head.parameters(), lr=0.1)  # body omitted: real bug
    batches = [{"x": torch.randn(2, 4), "y": torch.randint(0, 2, (2,))} for _ in range(3)]

    real_result = run_smoke(model, optimizer, batches, step_fn)
    assert any(
        f.code == "NO_PARAMETER_UPDATE" and f.status == "failed" for f in real_result.findings
    )

    class AlwaysNoDiff:
        unchanged_trainable = []
        changed_frozen = []
        max_update_norm = {}

    monkeypatch.setattr(
        learning_module, "diff_parameters", lambda before, model, atol=1e-8: AlwaysNoDiff()
    )

    model2 = TinyModel()
    optimizer2 = torch.optim.SGD(model2.head.parameters(), lr=0.1)
    neutered_result = run_smoke(model2, optimizer2, batches, step_fn)
    assert not any(
        f.code == "NO_PARAMETER_UPDATE" and f.status == "failed" for f in neutered_result.findings
    )


def test_missing_shard_guard(monkeypatch, tmp_path):
    save_file({"a": torch.randn(2, 2)}, str(tmp_path / "model-00001-of-00002.safetensors"))
    index = {
        "weight_map": {
            "a": "model-00001-of-00002.safetensors",
            "b": "model-00002-of-00002.safetensors",
        }
    }
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps(index))

    real_findings = checkpoint_module.inspect_checkpoint(tmp_path)
    assert any(f.code == "MISSING_SHARD" and f.status == "failed" for f in real_findings)

    class AlwaysComplete:
        index_path = ""
        declared_shards = set()
        present_shards = set()
        missing_shards = set()
        duplicate_keys = []
        total_size = None

    monkeypatch.setattr(checkpoint_module, "validate_index", lambda path: AlwaysComplete())
    neutered_findings = checkpoint_module.inspect_checkpoint(tmp_path)
    assert not any(f.code == "MISSING_SHARD" and f.status == "failed" for f in neutered_findings)


def test_adapter_not_attached_guard(monkeypatch):
    from types import SimpleNamespace

    class FakePeftModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.q_proj = nn.Linear(4, 4)
            self.peft_config = {"default": SimpleNamespace(target_modules={"query"})}

    ctx = CheckContext(config=FerretConfig.default(), model=FakePeftModel())
    real_findings = check_adapter_targets(ctx)
    assert any(f.status == "failed" for f in real_findings)

    monkeypatch.setattr(adapter_module, "_is_peft_model", lambda model: False)
    neutered_findings = check_adapter_targets(
        CheckContext(config=FerretConfig.default(), model=FakePeftModel())
    )
    assert all(f.status == "unsupported" for f in neutered_findings), (
        "neutering peft-model detection must fall back to 'unsupported', not silently drop "
        "the real failure while still claiming success"
    )
