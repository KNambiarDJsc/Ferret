"""Deterministic, LLM-free explanation templates — one per finding code.

This is the default and always-available explanation path (`explain.provider: off`).
Every finding code in `ferret.constants.FindingCode` should have an entry here.
"""

from __future__ import annotations

from ferret.models import Finding

TEMPLATES: dict[str, dict[str, list[str] | str]] = {
    "ZERO_EFFECTIVE_SUPERVISION": {
        "likely_causes": [
            "Label masking logic masks every token (off-by-one on role boundaries).",
            "Truncation cuts the sequence before the supervised span.",
            "The wrong field was mapped to labels.",
        ],
        "suggested_actions": [
            "Inspect a raw rendered example with `ferret inspect-batch` and check where labels != -100.",
            "Verify chat-template role boundaries match your masking code's assumptions.",
        ],
    },
    "TRUNCATION_RISK": {
        "likely_causes": [
            "max_seq_length is set too low for this dataset's typical example length.",
            "The supervised (assistant) span sits near the end of a long sequence and gets cut off.",
        ],
        "suggested_actions": [
            "Check where the supervised span falls relative to max_seq_length for the affected examples.",
            "Consider raising max_seq_length or truncating from the left instead of the right.",
        ],
    },
    "NO_GRADIENT": {
        "likely_causes": [
            "A `torch.no_grad()` / `.detach()` sits between the trainable parameters and the loss.",
            "The optimizer was constructed before the parameters were made trainable.",
        ],
        "suggested_actions": [
            "Confirm the forward pass touches the parameter (grad_fn should be set on the loss).",
            "Print `next(model.parameters()).requires_grad` right before the backward call.",
        ],
    },
    "NO_PARAMETER_UPDATE": {
        "likely_causes": [
            "The optimizer's `param_groups` were captured before the parameter existed.",
            "Learning rate for that parameter's group is 0.",
        ],
        "suggested_actions": [
            "Check `[id(p) for g in optimizer.param_groups for p in g['params']]` includes the parameter.",
        ],
    },
    "FROZEN_PARAMETER_CHANGED": {
        "likely_causes": [
            "The optimizer was built with `model.parameters()` before freezing, so it still updates them.",
            "An in-place buffer op (e.g. BatchNorm running stats) is being miscounted as a weight change.",
        ],
        "suggested_actions": [
            "Rebuild the optimizer after setting requires_grad=False on frozen params."
        ],
    },
    "NAN_LOSS": {
        "likely_causes": [
            "Exploding activations, a divide-by-zero, or an unstable mixed-precision cast."
        ],
        "suggested_actions": [
            "Lower the learning rate; check for log(0) or division by a zero denominator."
        ],
    },
    "ADAPTER_NOT_ATTACHED": {
        "likely_causes": [
            "`target_modules` in the adapter config don't match any module name in this model."
        ],
        "suggested_actions": [
            "Compare target_modules against `[n for n, _ in model.named_modules()]`."
        ],
    },
    "CHECKPOINT_RELOAD_DIVERGENCE": {
        "likely_causes": [
            "A buffer (e.g. RNG state, running stats) wasn't saved, or dtype changed on save."
        ],
        "suggested_actions": [
            "Diff `state_dict()` keys between the live model and the loaded checkpoint."
        ],
    },
    "MISSING_SHARD": {
        "likely_causes": ["An interrupted upload/copy, or a shard file was deleted."],
        "suggested_actions": [
            "Re-download/re-save the checkpoint; verify shard filenames against the index."
        ],
    },
}

DEFAULT_TEMPLATE = {
    "likely_causes": ["See the finding's `observations`/`expected`/`actual` fields for specifics."],
    "suggested_actions": ["See the finding's `recommendations` field."],
}


def explain_finding(finding: Finding) -> dict:
    template = TEMPLATES.get(finding.code, DEFAULT_TEMPLATE)
    return {
        "summary": finding.message,
        "likely_causes": template["likely_causes"],
        "supporting_evidence": [e.summary or e.ref for e in finding.evidence_refs],
        "suggested_actions": template["suggested_actions"] + finding.recommendations,
        "related_regressions": [],
        "confidence": "n/a (deterministic)",
        "authoritative": False,
    }
