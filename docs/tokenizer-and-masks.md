# Tokenizer, chat templates, and label masks

## Why this is the highest-leverage check in Ferret

A label mask that ends up all-`-100` (the conventional "ignore this token" id in
`torch.nn.CrossEntropyLoss(ignore_index=-100)` / Hugging Face's convention) produces a loss
computation that trains on nothing, while the loss value itself can still look like a normal
number moving around — see `fixtures/nan_loss` and `fixtures/zero_supervision` for two
different ways this manifests. `ferret check` / `ferret inspect-batch` exist primarily to
catch this before it burns compute.

## The `Batch` shape checks operate on

`ferret.checks.base.Batch` is intentionally framework-agnostic — plain Python lists, not
tensors, so checks run without torch or transformers installed:

```python
@dataclass
class Batch:
    input_ids: list[int]
    labels: list[int] | None = None
    attention_mask: list[int] | None = None
    text: str | None = None
    source_index: int | None = None
```

`ferret.integrations.transformers.render_batches_from_messages` shows the reference
implementation for turning `{"messages": [...]}` rows into `Batch`es via a real tokenizer's
chat template, masking every token from non-assistant turns to `ignored_label_id`.

## Checks

- **`check_zero_supervision`** (`checks/supervision.py`): fails if literally every label token
  across every sampled batch equals `ignored_label_id`; warns if the valid-supervision ratio
  is under 2% or any individual example has zero valid labels. See
  `SUSPICIOUS_RATIO_THRESHOLD` in that module.
- **`check_input_label_shape`**: fails if `input_ids` and `labels` have different lengths for
  any sampled example.
- **`check_special_tokens`** (`checks/tokenizer.py`): warns if `pad_token`/`eos_token_id`
  aren't set.
- **`check_chat_template`**: warns if `dataset.format: messages` but the tokenizer has no
  `chat_template`.
- **`check_tokenizer_model_mismatch`**: fails if `tokenizer.vocab_size` exceeds the model's
  input embedding row count — the classic "added tokens but forgot
  `resize_token_embeddings`" bug.

## Visualizing masks

```
$ ferret inspect-batch ferret.yaml
example 0  tokens=20  valid_labels=10
  mask: ..........##########
example 1  tokens=15  valid_labels=0
  mask: ...............
```

`.` = ignored label position, `#` = valid supervision target. Example 1 above would trip
`ZERO_EFFECTIVE_SUPERVISION` if every sampled example looked like it.

## Without a real tokenizer

`ferret check`/`ferret inspect-batch` work even when `transformers` isn't installed and no
tokenizer is configured: for `dataset.format: messages` rows without a tokenizer, Ferret falls
back to a deterministic whitespace tokenizer (hash-based token ids) purely so supervision-mask
checks still run offline. This is clearly an approximation — install `transformers` and
configure `tokenizer.path` for checks that need real vocab/special-token/chat-template
information (`check_special_tokens`, `check_chat_template`, `check_tokenizer_model_mismatch`
report `unsupported` without one).
