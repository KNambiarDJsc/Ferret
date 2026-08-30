"""Dedicated coverage for the flagship differential fixture (masked LM loss), verifying each
named edge case behaves as documented in docs/differential-testing.md."""

from ferret.differential.fixtures import masked_lm_loss_cases


def test_all_expected_case_names_present():
    names = {c.name for c in masked_lm_loss_cases()}
    assert names == {
        "all_ignored",
        "single_valid_target",
        "sparse_labels",
        "truncated_short_sequence",
        "dtype_float16",
        "dtype_bfloat16",
    }


def test_all_ignored_case_has_no_valid_targets():
    case = next(c for c in masked_lm_loss_cases() if c.name == "all_ignored")
    assert (case.labels == case.ignored_label_id).all()


def test_single_valid_target_case_has_exactly_one():
    case = next(c for c in masked_lm_loss_cases() if c.name == "single_valid_target")
    assert (case.labels != case.ignored_label_id).sum().item() == 1


def test_dtype_cases_use_reduced_precision():
    import torch

    fp16 = next(c for c in masked_lm_loss_cases() if c.name == "dtype_float16")
    bf16 = next(c for c in masked_lm_loss_cases() if c.name == "dtype_bfloat16")
    assert fp16.logits.dtype == torch.float16
    assert bf16.logits.dtype == torch.bfloat16
