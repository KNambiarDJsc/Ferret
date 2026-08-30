import pytest
import torch

from ferret.constants import ComparisonStatus
from ferret.differential.comparator import compare_tensors
from ferret.differential.runner import run_differential
from ferret.differential.tolerances import ToleranceProfile
from ferret.errors import UnsupportedOperationError


def test_identical_tensors_are_exact():
    a = torch.randn(4, 4)
    result = compare_tensors(a, a.clone())
    assert result.status == ComparisonStatus.EXACT
    assert result.max_abs_error == 0.0


def test_shape_mismatch_is_not_comparable():
    a = torch.randn(4, 4)
    b = torch.randn(3, 3)
    result = compare_tensors(a, b)
    assert result.status == ComparisonStatus.NOT_COMPARABLE


def test_nan_is_not_comparable():
    a = torch.tensor([float("nan")])
    b = torch.tensor([1.0])
    result = compare_tensors(a, b)
    assert result.status == ComparisonStatus.NOT_COMPARABLE


def test_small_perturbation_within_tolerance_is_equivalent():
    a = torch.randn(4, 4)
    b = a + 1e-6
    result = compare_tensors(a, b, tolerance=ToleranceProfile.default())
    assert result.status == ComparisonStatus.NUMERICALLY_EQUIVALENT


def test_large_perturbation_is_divergent():
    a = torch.randn(4, 4)
    b = a + 10.0
    result = compare_tensors(a, b, tolerance=ToleranceProfile.default())
    assert result.status == ComparisonStatus.SEMANTICALLY_DIVERGENT


def test_run_differential_torch_vs_torch_is_exact_everywhere():
    results = run_differential("torch", "torch")
    for r in results:
        assert r.status in (ComparisonStatus.EXACT, ComparisonStatus.NOT_COMPARABLE)


def test_run_differential_unknown_candidate_raises():
    with pytest.raises(UnsupportedOperationError):
        run_differential("does-not-exist", "torch")


def test_fused_loss_matches_reference_on_finite_cases():
    results = run_differential("fused_loss", "torch")
    comparable = [r for r in results if r.status != ComparisonStatus.NOT_COMPARABLE]
    assert comparable, "expected at least one comparable case"
    assert all(
        r.status in (ComparisonStatus.EXACT, ComparisonStatus.NUMERICALLY_EQUIVALENT)
        for r in comparable
    )
