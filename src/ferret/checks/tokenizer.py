"""Tokenizer / chat-template contract checks.

Works with any object exposing the HF tokenizer-like interface (duck-typed so
we don't hard-require `transformers`): `.special_tokens_map`, `.vocab_size`,
`.chat_template`, `.apply_chat_template(...)`.
"""

from __future__ import annotations

from ferret.checks.base import CheckContext
from ferret.models import Finding


def check_special_tokens(ctx: CheckContext) -> list[Finding]:
    tok = ctx.tokenizer
    if tok is None:
        return [
            Finding.make(
                "SPECIAL_TOKEN_MISMATCH",
                status="unsupported",
                component="tokenizer",
                severity="info",
                message="No tokenizer was provided; skipping special-token checks.",
            )
        ]

    findings: list[Finding] = []
    special_map = getattr(tok, "special_tokens_map", None) or {}
    missing_pad = "pad_token" not in special_map and getattr(tok, "pad_token", None) is None
    if missing_pad:
        findings.append(
            Finding.make(
                "SPECIAL_TOKEN_MISMATCH",
                status="warned",
                component="tokenizer",
                message="Tokenizer has no pad_token set. Padding will silently fail or reuse eos.",
                recommendations=[
                    "Set tokenizer.pad_token explicitly (often tokenizer.eos_token) before batching.",
                ],
            )
        )

    eos = getattr(tok, "eos_token_id", None)
    if eos is None:
        findings.append(
            Finding.make(
                "SPECIAL_TOKEN_MISMATCH",
                status="warned",
                component="tokenizer",
                message="Tokenizer has no eos_token_id set; generation/loss boundaries may be undefined.",
            )
        )

    if not findings:
        findings.append(
            Finding.make(
                "SPECIAL_TOKEN_MISMATCH",
                status="passed",
                component="tokenizer",
                severity="info",
                message="Required special tokens (pad, eos) are present.",
            )
        )
    return findings


def check_chat_template(ctx: CheckContext) -> list[Finding]:
    tok = ctx.tokenizer
    if tok is None:
        return [
            Finding.make(
                "CHAT_TEMPLATE_MISMATCH",
                status="unsupported",
                component="tokenizer",
                severity="info",
                message="No tokenizer was provided; skipping chat-template checks.",
            )
        ]

    if ctx.config.dataset.format != "messages":
        return []

    template = getattr(tok, "chat_template", None)
    if not template:
        return [
            Finding.make(
                "CHAT_TEMPLATE_MISMATCH",
                status="warned",
                component="tokenizer",
                message=(
                    "Dataset format is 'messages' but the tokenizer has no chat_template "
                    "configured. Message-formatted examples cannot be rendered consistently."
                ),
                recommendations=[
                    "Set tokenizer.chat_template, or switch dataset.format to 'text' if you "
                    "are rendering the template yourself upstream.",
                ],
            )
        ]
    return [
        Finding.make(
            "CHAT_TEMPLATE_MISMATCH",
            status="passed",
            component="tokenizer",
            severity="info",
            message="Tokenizer has a chat_template configured.",
        )
    ]


def check_tokenizer_model_mismatch(ctx: CheckContext) -> list[Finding]:
    """Compares vocab_size between tokenizer and model embedding table, when both are known."""
    tok = ctx.tokenizer
    model = ctx.model
    tok_vocab = getattr(tok, "vocab_size", None) if tok is not None else None
    embed_size = None
    if model is not None:
        try:
            embed_size = model.get_input_embeddings().weight.shape[0]
        except Exception:  # noqa: BLE001
            embed_size = None

    if tok_vocab is None or embed_size is None:
        return [
            Finding.make(
                "TOKENIZER_MODEL_MISMATCH",
                status="unsupported",
                component="tokenizer",
                severity="info",
                message="Could not determine both tokenizer vocab_size and model embedding size.",
            )
        ]

    if tok_vocab > embed_size:
        return [
            Finding.make(
                "TOKENIZER_MODEL_MISMATCH",
                status="failed",
                component="tokenizer",
                message=(
                    f"Tokenizer vocab_size ({tok_vocab}) exceeds the model's input embedding "
                    f"table ({embed_size}). Some token ids are unembeddable and will index out "
                    "of range or silently alias."
                ),
                expected={"embedding_rows_gte": tok_vocab},
                actual={"embedding_rows": embed_size},
                recommendations=[
                    "Call model.resize_token_embeddings(len(tokenizer)) after adding tokens."
                ],
            )
        ]
    return [
        Finding.make(
            "TOKENIZER_MODEL_MISMATCH",
            status="passed",
            component="tokenizer",
            severity="info",
            message="Tokenizer vocab_size fits within the model's embedding table.",
        )
    ]
