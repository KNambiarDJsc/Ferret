# Differential testing

## The idea

A "fast path" — a fused CUDA kernel, a hand-rolled loss reimplementation, a quantized export —
should agree with a slower, well-understood reference implementation on the same inputs,
within a declared numerical tolerance. When it doesn't, that's exactly the kind of bug that's
invisible in a loss curve (both the correct and incorrect version produce *a* number) but very
much visible if you diff them directly.

## The flagship fixture: masked LM loss

`ferret.differential.fixtures` (`masked_lm_loss_cases`) generates six edge cases used by
`ferret differential`:

| Case | What it stresses |
|---|---|
| `all_ignored` | Every label is the ignored id — the reference (`cross_entropy`) itself returns NaN here, which is itself informative: an all-ignored batch is a `ZERO_EFFECTIVE_SUPERVISION` bug, not just a numerical edge case |
| `single_valid_target` | Exactly one non-ignored label in the batch |
| `sparse_labels` | ~30% of labels valid, randomly distributed |
| `truncated_short_sequence` | A very short sequence (4 tokens) |
| `dtype_float16` / `dtype_bfloat16` | Reduced-precision logits |

The built-in reference (`reference_masked_lm_loss`) is `torch.nn.functional.cross_entropy`
with `ignore_index`. The built-in candidate (`naive_masked_lm_loss`) is a hand-rolled
manual-softmax reimplementation, representative of what someone might write for a fused
kernel — deliberately not using `cross_entropy` internally, so real precision differences can
surface under the dtype cases.

## Comparison statuses

`ferret.differential.comparator.compare_tensors` classifies every comparison into one of four
statuses (`ferret.constants.ComparisonStatus`):

- **`EXACT`** — zero absolute difference.
- **`NUMERICALLY_EQUIVALENT`** — within the declared tolerance profile's `atol`/`rtol` *and*
  cosine similarity above its threshold.
- **`SEMANTICALLY_DIVERGENT`** — outside tolerance, or within `atol`/`rtol` but with low
  cosine similarity (values close in magnitude but pointing in different directions — worth
  flagging even when the raw error looks small).
- **`NOT_COMPARABLE`** — shape mismatch, or either side contains a non-finite value. This is
  reported honestly rather than forced into a pass/fail — a NaN-vs-0.0 comparison (as happens
  on the `all_ignored` case above) isn't "the candidate is wrong," it's "this input shouldn't
  have been compared this way in the first place."

## Tolerance profiles (`differential/tolerances.py`)

| Profile | atol | rtol | min cosine similarity |
|---|---|---|---|
| `default` | 1e-4 | 1e-3 | 0.999 |
| `strict` | 1e-6 | 1e-5 | 0.99999 |
| `quantization` | 5e-2 | 5e-2 | 0.98 |

Every `ComparisonResult` records which profile it was judged under (`tolerance_profile`
field) — never a bare, unlabeled magic number.

## Running it

```bash
ferret differential --candidate fused_loss --reference torch
```

```python
from ferret.differential.runner import run_differential

comparisons = run_differential(candidate="fused_loss", reference="torch")
```

Unknown candidate/reference names raise `UnsupportedOperationError` (CLI exit code 4) rather
than silently falling back to something else.
