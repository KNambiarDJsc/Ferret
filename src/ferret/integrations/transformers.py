"""Optional Hugging Face Transformers integration. Guarded: raises UnsupportedOperationError
with a clear message if `transformers` is not installed, instead of guessing or crashing."""

from __future__ import annotations

from typing import Any

from ferret.checks.base import Batch
from ferret.errors import UnsupportedOperationError


def _require_transformers():
    try:
        import transformers

        return transformers
    except ImportError as e:
        raise UnsupportedOperationError(
            "The `transformers` package is not installed. Install with "
            "`pip install ferret-verify[transformers]` to check real tokenizer/model checkpoints. "
            "Core checks (supervision, gradients, artifacts) work without it."
        ) from e


def load_tokenizer(path: str) -> Any:
    transformers = _require_transformers()
    return transformers.AutoTokenizer.from_pretrained(path)


def load_model(path: str, task: str = "causal-lm") -> Any:
    transformers = _require_transformers()
    if task == "causal-lm":
        return transformers.AutoModelForCausalLM.from_pretrained(path)
    return transformers.AutoModel.from_pretrained(path)


def _apply_chat_template_ids(tokenizer: Any, messages: list[dict]) -> list[int]:
    """`apply_chat_template(..., tokenize=True)`'s return type has changed across
    transformers versions: older releases return a plain `list[int]`; newer ones (verified
    against transformers 5.16) return a `BatchEncoding` (dict-like, with an `input_ids` key).
    Handle both rather than assuming one, since `pyproject.toml` declares support across that
    whole range."""
    result = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=False)
    if hasattr(result, "__getitem__") and not isinstance(result, list):
        return list(result["input_ids"])
    return list(result)


def render_batches_from_messages(
    tokenizer: Any, examples: list[dict], max_seq_length: int, ignored_label_id: int = -100
) -> list[Batch]:
    """Renders chat-format examples with the tokenizer's chat template and masks
    everything except assistant turns, mirroring common assistant-only SFT masking.

    Renders the *full* conversation (and every growing prefix of it) on each call to
    `apply_chat_template`, then attributes each message's tokens by diffing prefix lengths --
    deliberately NOT by calling `apply_chat_template` on a single message at a time. Many real
    chat templates (e.g. Llama-style ones) validate structure across the whole messages list
    they're given -- "conversation roles must alternate user/assistant/..." -- and raise a
    `TemplateError` if handed a lone message out of context, since a single-element list
    trivially fails "starts with user" once you're past the first turn. Verified against
    `hf-internal-testing/tiny-random-LlamaForCausalLM`'s (alternation-enforcing) template.
    """
    batches: list[Batch] = []
    for i, example in enumerate(examples):
        messages = example.get("messages", [])
        if not messages:
            continue

        full_ids = _apply_chat_template_ids(tokenizer, messages)
        labels = [ignored_label_id] * len(full_ids)

        prev_len = 0
        for j, msg in enumerate(messages):
            prefix_ids = _apply_chat_template_ids(tokenizer, messages[: j + 1])
            cur_len = len(prefix_ids)
            if cur_len < prev_len:
                # A template that doesn't monotonically extend the prefix would make "this
                # message's tokens" ill-defined; skip masking for it rather than slicing
                # with a nonsensical negative-length range.
                prev_len = cur_len
                continue
            if msg.get("role") == "assistant":
                # Clamp to full_ids' length: a per-prefix render can diverge by a token or two
                # from the full render right at the join point (whitespace/special-token
                # attachment), so treat full_ids as authoritative for where labels actually go.
                end = min(cur_len, len(full_ids))
                start = min(prev_len, end)
                labels[start:end] = full_ids[start:end]
            prev_len = cur_len

        input_ids = full_ids[:max_seq_length]
        labels = labels[:max_seq_length]
        batches.append(Batch(input_ids=input_ids, labels=labels, source_index=i))
    return batches
