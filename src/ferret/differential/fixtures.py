"""Built-in differential fixtures.

The flagship fixture is masked language-model loss: it's the highest-leverage
place a "fast path" (fused kernel, custom CUDA op, a hand-rolled reimplementation)
can silently diverge from the reference and quietly corrupt training.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class DifferentialCase:
    name: str
    logits: torch.Tensor
    labels: torch.Tensor
    ignored_label_id: int = -100


def _make_logits(batch: int, seq: int, vocab: int, dtype: torch.dtype, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.randn(batch, seq, vocab, generator=g).to(dtype)


def masked_lm_loss_cases() -> list[DifferentialCase]:
    vocab = 32
    cases: list[DifferentialCase] = []

    logits = _make_logits(2, 8, vocab, torch.float32, seed=0)
    labels = torch.full((2, 8), -100, dtype=torch.long)
    cases.append(DifferentialCase("all_ignored", logits, labels))

    logits = _make_logits(1, 8, vocab, torch.float32, seed=1)
    labels = torch.full((1, 8), -100, dtype=torch.long)
    labels[0, 3] = 5
    cases.append(DifferentialCase("single_valid_target", logits, labels))

    logits = _make_logits(2, 16, vocab, torch.float32, seed=2)
    labels = torch.randint(0, vocab, (2, 16), generator=torch.Generator().manual_seed(2))
    mask = torch.rand(2, 16, generator=torch.Generator().manual_seed(3)) < 0.7
    labels[mask] = -100
    cases.append(DifferentialCase("sparse_labels", logits, labels))

    logits = _make_logits(1, 4, vocab, torch.float32, seed=4)
    labels = torch.randint(0, vocab, (1, 4), generator=torch.Generator().manual_seed(4))
    cases.append(DifferentialCase("truncated_short_sequence", logits, labels))

    for dtype_name, dtype in (("float16", torch.float16), ("bfloat16", torch.bfloat16)):
        logits = _make_logits(2, 8, vocab, dtype, seed=5)
        labels = torch.randint(0, vocab, (2, 8), generator=torch.Generator().manual_seed(5))
        cases.append(DifferentialCase(f"dtype_{dtype_name}", logits, labels))

    return cases


def reference_masked_lm_loss(case: DifferentialCase) -> torch.Tensor:
    logits = case.logits.float()
    return torch.nn.functional.cross_entropy(
        logits.view(-1, logits.size(-1)),
        case.labels.view(-1),
        ignore_index=case.ignored_label_id,
    )


def naive_masked_lm_loss(case: DifferentialCase) -> torch.Tensor:
    """A hand-rolled reimplementation, representative of a 'fast path' someone
    might write for a fused/custom kernel. Deliberately uses manual log-softmax +
    gather instead of `cross_entropy` so real fixed-point/precision divergence
    can surface under the dtype cases.
    """
    logits = case.logits.float()
    log_probs = logits - torch.logsumexp(logits, dim=-1, keepdim=True)
    flat_log_probs = log_probs.view(-1, log_probs.size(-1))
    flat_labels = case.labels.view(-1)
    valid = flat_labels != case.ignored_label_id
    if not valid.any():
        return torch.zeros((), dtype=logits.dtype)
    picked = flat_labels.clamp_min(0)
    nll = -flat_log_probs.gather(1, picked.unsqueeze(1)).squeeze(1)
    nll = nll[valid]
    return nll.mean()


REFERENCE_IMPLEMENTATIONS = {
    "torch": reference_masked_lm_loss,
}

CANDIDATE_IMPLEMENTATIONS = {
    "torch": reference_masked_lm_loss,
    "fused_loss": naive_masked_lm_loss,
}
