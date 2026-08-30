"""Registry wiring check functions to names/components and running them all for `ferret check`."""

from __future__ import annotations

from ferret.checks import adapter, dataset, model, optimizer, supervision, tokenizer
from ferret.checks.base import CheckContext, run_check
from ferret.models import CheckResult

# (name, component, fn)
CONTRACT_CHECKS: list[tuple[str, str, object]] = [
    ("dataset_schema", "dataset", dataset.check_dataset_schema),
    ("sequence_length", "dataset", dataset.check_sequence_length),
    ("zero_supervision", "supervision", supervision.check_zero_supervision),
    ("input_label_shape", "supervision", supervision.check_input_label_shape),
    ("special_tokens", "tokenizer", tokenizer.check_special_tokens),
    ("chat_template", "tokenizer", tokenizer.check_chat_template),
    ("tokenizer_model_mismatch", "tokenizer", tokenizer.check_tokenizer_model_mismatch),
    ("trainable_parameters", "model", model.check_trainable_parameters),
    ("adapter_targets", "adapter", adapter.check_adapter_targets),
    ("optimizer_coverage", "optimizer", optimizer.check_optimizer_coverage),
]


def run_all_checks(ctx: CheckContext) -> list[CheckResult]:
    return [run_check(name, component, fn, ctx) for name, component, fn in CONTRACT_CHECKS]
