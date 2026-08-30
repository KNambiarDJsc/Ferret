"""Dataset-level schema and sampling checks."""

from __future__ import annotations

from ferret.checks.base import CheckContext
from ferret.models import Finding


def check_dataset_schema(ctx: CheckContext) -> list[Finding]:
    if not ctx.batches:
        return [
            Finding.make(
                "MALFORMED_ARTIFACT",
                status="unsupported",
                component="dataset",
                severity="info",
                message="No examples were sampled from the dataset.",
            )
        ]

    empty = [i for i, b in enumerate(ctx.batches) if len(b.input_ids) == 0]
    if empty:
        return [
            Finding.make(
                "MALFORMED_ARTIFACT",
                status="failed",
                component="dataset",
                message=f"{len(empty)} sampled example(s) produced zero input tokens after tokenization.",
                observations={"empty_example_indices": empty[:10]},
                recommendations=["Check the text/message field mapping in dataset config."],
            )
        ]
    return [
        Finding.make(
            "MALFORMED_ARTIFACT",
            status="passed",
            component="dataset",
            severity="info",
            message=f"All {len(ctx.batches)} sampled examples tokenized to a non-empty sequence.",
        )
    ]


def check_sequence_length(ctx: CheckContext) -> list[Finding]:
    max_len = ctx.config.training.max_seq_length
    over = [
        (b.source_index if b.source_index is not None else i, len(b.input_ids))
        for i, b in enumerate(ctx.batches)
        if len(b.input_ids) > max_len
    ]
    if over:
        return [
            Finding.make(
                "TRUNCATION_RISK",
                status="warned",
                component="dataset",
                message=(
                    f"{len(over)} sampled example(s) exceed configured max_seq_length "
                    f"({max_len}) and will be truncated, which can silently drop supervised spans."
                ),
                observations={"examples_over_limit": over[:10]},
            )
        ]
    return [
        Finding.make(
            "TRUNCATION_RISK",
            status="passed",
            component="dataset",
            severity="info",
            message="No sampled examples exceed max_seq_length.",
        )
    ]
