"""The regression catalog: known failure patterns, each backed by a fixture under `fixtures/`.

`ferret catalog list` / `ferret catalog search` read this registry. Every fixed bug
should get an entry here plus a fixture directory (see CONTRIBUTING.md).
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class CatalogEntry:
    id: str
    finding_code: str
    title: str
    description: str
    fixture: str


CATALOG: list[CatalogEntry] = [
    CatalogEntry(
        "zero-supervision-all-masked",
        "ZERO_EFFECTIVE_SUPERVISION",
        "All labels masked to -100",
        "Every label position in every sampled batch equals the ignored label id, "
        "so the loss trains on nothing.",
        "fixtures/zero_supervision",
    ),
    CatalogEntry(
        "suspicious-mask-ratio",
        "SUSPICIOUS_SUPERVISION_RATIO",
        "Suspiciously low supervision ratio",
        "Fewer than 2% of label tokens are valid across sampled batches, or some "
        "examples have zero valid labels while others don't.",
        "fixtures/suspicious_mask",
    ),
    CatalogEntry(
        "tokenizer-model-mismatch",
        "TOKENIZER_MODEL_MISMATCH",
        "Tokenizer vocab larger than model embedding table",
        "Tokens were added to the tokenizer but `resize_token_embeddings` was never "
        "called, so some token ids can't be embedded.",
        "fixtures/tokenizer_mismatch",
    ),
    CatalogEntry(
        "adapter-not-attached",
        "ADAPTER_NOT_ATTACHED",
        "LoRA target_modules match nothing",
        "The adapter's target_modules don't match any module name in the base model, "
        "so the adapter has zero effect on the forward pass.",
        "fixtures/adapter_not_attached",
    ),
    CatalogEntry(
        "no-gradient",
        "NO_GRADIENT",
        "Trainable parameter receives no gradient",
        "A `.detach()` or `no_grad()` block sits between a trainable parameter and the loss.",
        "fixtures/no_gradient",
    ),
    CatalogEntry(
        "no-parameter-update",
        "NO_PARAMETER_UPDATE",
        "Optimizer never updates a trainable parameter",
        "The parameter has requires_grad=True and a valid gradient, but isn't in the "
        "optimizer's param_groups.",
        "fixtures/no_parameter_update",
    ),
    CatalogEntry(
        "frozen-parameter-changed",
        "FROZEN_PARAMETER_CHANGED",
        "A frozen parameter moves anyway",
        "The optimizer was constructed with the full parameter list before freezing, "
        "so 'frozen' parameters still get updated.",
        "fixtures/frozen_parameter_changed",
    ),
    CatalogEntry(
        "nonfinite-gradient",
        "NONFINITE_GRADIENT",
        "Gradient contains NaN/Inf",
        "An unstable operation (e.g. division by a near-zero value) produces a "
        "non-finite gradient that would silently corrupt every subsequent step.",
        "fixtures/nonfinite_gradient",
    ),
    CatalogEntry(
        "nan-loss",
        "NAN_LOSS",
        "Loss is NaN",
        "Cross-entropy with an all-ignored label row produces NaN even before "
        "backward() is called.",
        "fixtures/nan_loss",
    ),
    CatalogEntry(
        "checkpoint-roundtrip-divergence",
        "CHECKPOINT_RELOAD_DIVERGENCE",
        "Reloaded checkpoint behaves differently",
        "A saved checkpoint reloads without error, but produces different outputs "
        "than the model that saved it (e.g. a missing buffer).",
        "fixtures/checkpoint_roundtrip",
    ),
    CatalogEntry(
        "missing-shard",
        "MISSING_SHARD",
        "Shard referenced by index is missing",
        "`model.safetensors.index.json` references a shard file that isn't present on disk.",
        "fixtures/missing_shard",
    ),
    CatalogEntry(
        "malformed-manifest",
        "MALFORMED_ARTIFACT",
        "Checkpoint directory has weights but no config",
        "A checkpoint directory has safetensors weights but no config.json, making "
        "the architecture unrecoverable.",
        "fixtures/malformed_manifest",
    ),
]


def get_entry(entry_id: str) -> CatalogEntry | None:
    return next((e for e in CATALOG if e.id == entry_id), None)
