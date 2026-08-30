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


def render_batches_from_messages(
    tokenizer: Any, examples: list[dict], max_seq_length: int, ignored_label_id: int = -100
) -> list[Batch]:
    """Renders chat-format examples with the tokenizer's chat template and masks
    everything except assistant turns, mirroring common assistant-only SFT masking."""
    batches: list[Batch] = []
    for i, example in enumerate(examples):
        messages = example.get("messages", [])
        if not messages:
            continue
        input_ids: list[int] = []
        labels: list[int] = []
        for msg in messages:
            rendered = tokenizer.apply_chat_template(
                [msg], tokenize=False, add_generation_prompt=False
            )
            token_ids = tokenizer(rendered, add_special_tokens=False)["input_ids"]
            input_ids.extend(token_ids)
            if msg.get("role") == "assistant":
                labels.extend(token_ids)
            else:
                labels.extend([ignored_label_id] * len(token_ids))
        input_ids = input_ids[:max_seq_length]
        labels = labels[:max_seq_length]
        batches.append(Batch(input_ids=input_ids, labels=labels, source_index=i))
    return batches
