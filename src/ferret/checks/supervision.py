"""Checks that verify sampled examples actually produce valid supervision signal.

This is the single most common silent-failure class Ferret exists to catch:
a label mask that ends up all-ignored (masking bug, truncation, wrong field
name) produces a loss that trains on nothing while `loss` still looks numeric.
"""

from __future__ import annotations

from ferret.checks.base import CheckContext
from ferret.models import Finding

SUSPICIOUS_RATIO_THRESHOLD = 0.02


def check_zero_supervision(ctx: CheckContext) -> list[Finding]:
    ignored_id = ctx.config.training.ignored_label_id
    findings: list[Finding] = []

    if not ctx.batches:
        findings.append(
            Finding.make(
                "ZERO_EFFECTIVE_SUPERVISION",
                status="unsupported",
                component="supervision",
                severity="info",
                message="No sampled batches were available to check supervision.",
            )
        )
        return findings

    batches_with_labels = [b for b in ctx.batches if b.labels is not None]
    if not batches_with_labels:
        findings.append(
            Finding.make(
                "ZERO_EFFECTIVE_SUPERVISION",
                status="unsupported",
                component="supervision",
                severity="info",
                message="Sampled batches have no 'labels' field; cannot evaluate supervision.",
            )
        )
        return findings

    total_tokens = 0
    total_valid = 0
    per_example_valid: list[int] = []
    for b in batches_with_labels:
        valid = sum(1 for t in b.labels if t != ignored_id)
        per_example_valid.append(valid)
        total_tokens += len(b.labels)
        total_valid += valid

    ratio = (total_valid / total_tokens) if total_tokens else 0.0
    zero_examples = sum(1 for v in per_example_valid if v == 0)

    if total_valid == 0:
        findings.append(
            Finding.make(
                "ZERO_EFFECTIVE_SUPERVISION",
                status="failed",
                component="supervision",
                message=(
                    f"No valid target tokens found in {len(batches_with_labels)} sampled "
                    f"batch(es). Every label position equals the ignored id "
                    f"({ignored_id}). Training would compute a loss of 0 / near-zero "
                    "gradient signal from this data."
                ),
                observations={
                    "sampled_batches": len(batches_with_labels),
                    "ignored_label_id": ignored_id,
                    "total_label_tokens": total_tokens,
                },
                expected={"min_valid_label_tokens": 1},
                actual={"valid_label_tokens": 0},
                recommendations=[
                    "Check the label-masking logic (assistant-only masking, chat template "
                    "boundaries) that produced these batches.",
                    "Verify max_seq_length / truncation is not cutting off the supervised span.",
                    "Confirm the dataset field mapped to labels is actually populated.",
                ],
            )
        )
        return findings

    if ratio < SUSPICIOUS_RATIO_THRESHOLD or zero_examples > 0:
        findings.append(
            Finding.make(
                "SUSPICIOUS_SUPERVISION_RATIO",
                status="warned",
                component="supervision",
                message=(
                    f"Only {ratio:.2%} of label tokens are valid supervision "
                    f"({total_valid}/{total_tokens}); {zero_examples}/{len(batches_with_labels)} "
                    "sampled examples have zero valid labels."
                ),
                observations={
                    "supervision_ratio": ratio,
                    "zero_label_examples": zero_examples,
                    "sampled_examples": len(batches_with_labels),
                },
                expected={"min_supervision_ratio": SUSPICIOUS_RATIO_THRESHOLD},
                actual={"supervision_ratio": ratio},
                recommendations=[
                    "This may be intentional for very long prompts with short completions, "
                    "but is a common symptom of over-aggressive masking or truncation.",
                ],
            )
        )
    else:
        findings.append(
            Finding.make(
                "ZERO_EFFECTIVE_SUPERVISION",
                status="passed",
                component="supervision",
                severity="info",
                message=(
                    f"{ratio:.2%} of label tokens are valid supervision across "
                    f"{len(batches_with_labels)} sampled batch(es)."
                ),
                observations={"supervision_ratio": ratio},
            )
        )
    return findings


def check_input_label_shape(ctx: CheckContext) -> list[Finding]:
    findings: list[Finding] = []
    for i, b in enumerate(ctx.batches):
        if b.labels is None:
            continue
        if len(b.input_ids) != len(b.labels):
            findings.append(
                Finding.make(
                    "INPUT_LABEL_SHAPE_MISMATCH",
                    status="failed",
                    component="supervision",
                    message=(
                        f"Sampled example #{b.source_index if b.source_index is not None else i} "
                        f"has input_ids length {len(b.input_ids)} but labels length {len(b.labels)}."
                    ),
                    observations={
                        "example_index": b.source_index if b.source_index is not None else i
                    },
                    expected={"input_len": len(b.input_ids)},
                    actual={"label_len": len(b.labels)},
                    recommendations=[
                        "Labels must be aligned 1:1 with input_ids (shift handled by the loss, "
                        "not by pre-shifting the label list, unless your trainer expects that)."
                    ],
                )
            )
    if not findings:
        findings.append(
            Finding.make(
                "INPUT_LABEL_SHAPE_MISMATCH",
                status="passed",
                component="supervision",
                severity="info",
                message="input_ids and labels lengths match across all sampled examples.",
            )
        )
    return findings
