import torch
import torch.nn as nn

from ferret.artifacts.roundtrip import checkpoint_reload_roundtrip
from ferret.artifacts.state_dict import compare_state_dicts
from ferret.constants import ComparisonStatus


class TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(4, 2)

    def forward(self, x):
        return self.linear(x)


def test_checkpoint_reload_roundtrip_matches_for_clean_save(tmp_path):
    torch.manual_seed(0)
    model = TinyModel()
    ckpt_path = tmp_path / "model.pt"
    torch.save(model.state_dict(), ckpt_path)

    example = torch.randn(2, 4)
    result = checkpoint_reload_roundtrip(model, TinyModel, ckpt_path, example)
    assert result.status in (ComparisonStatus.EXACT, ComparisonStatus.NUMERICALLY_EQUIVALENT)
    assert not any(f.status == "failed" for f in result.findings)


def test_checkpoint_reload_roundtrip_detects_real_divergence(tmp_path):
    """A model whose checkpoint does NOT reflect its current weights (e.g. loaded a stale/
    wrong checkpoint) must be flagged as divergent -- proving the comparison is real, not a
    tautology."""
    torch.manual_seed(0)
    model = TinyModel()
    torch.manual_seed(99)
    other_model = TinyModel()  # different random weights
    ckpt_path = tmp_path / "model.pt"
    torch.save(other_model.state_dict(), ckpt_path)

    example = torch.randn(2, 4)
    result = checkpoint_reload_roundtrip(model, TinyModel, ckpt_path, example)
    assert result.status == ComparisonStatus.SEMANTICALLY_DIVERGENT
    assert any(
        f.code == "CHECKPOINT_RELOAD_DIVERGENCE" and f.status == "failed" for f in result.findings
    )


def test_checkpoint_reload_roundtrip_flags_missing_keys(tmp_path):
    torch.manual_seed(0)
    model = TinyModel()
    state = model.state_dict()
    del state["linear.bias"]  # simulate a partial/corrupted save
    ckpt_path = tmp_path / "model.pt"
    torch.save(state, ckpt_path)

    example = torch.randn(2, 4)
    result = checkpoint_reload_roundtrip(model, TinyModel, ckpt_path, example)
    assert any(f.code == "CHECKPOINT_RELOAD_DIVERGENCE" for f in result.findings)


def test_compare_state_dicts_identical():
    model = TinyModel()
    sd = model.state_dict()
    diff = compare_state_dicts(sd, sd)
    assert diff.max_abs_error == 0.0
    assert not diff.value_mismatch
    assert not diff.shape_mismatch


def test_compare_state_dicts_detects_key_and_shape_differences():
    a = {"w": torch.randn(2, 2), "only_a": torch.randn(1)}
    b = {"w": torch.randn(3, 3), "only_b": torch.randn(1)}
    diff = compare_state_dicts(a, b)
    assert diff.only_in_a == ["only_a"]
    assert diff.only_in_b == ["only_b"]
    assert diff.shape_mismatch == ["w"]


def test_compare_state_dicts_detects_value_mismatch():
    base = torch.randn(2, 2)
    a = {"w": base}
    b = {"w": base + 1.0}
    diff = compare_state_dicts(a, b, atol=1e-6)
    assert diff.value_mismatch == ["w"]
    assert diff.max_abs_error > 0.9
