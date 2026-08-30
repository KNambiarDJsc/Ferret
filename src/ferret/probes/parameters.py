"""Parameter snapshotting and diffing: did trainable params move, did frozen params stay put?"""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class ParamSnapshot:
    trainable: dict[str, torch.Tensor]
    frozen: dict[str, torch.Tensor]


def snapshot_parameters(model: torch.nn.Module) -> ParamSnapshot:
    trainable: dict[str, torch.Tensor] = {}
    frozen: dict[str, torch.Tensor] = {}
    for name, p in model.named_parameters():
        target = trainable if p.requires_grad else frozen
        target[name] = p.detach().clone()
    return ParamSnapshot(trainable=trainable, frozen=frozen)


@dataclass
class ParamDiff:
    unchanged_trainable: list[str]
    changed_trainable: list[str]
    changed_frozen: list[str]
    max_update_norm: dict[str, float]


def diff_parameters(before: ParamSnapshot, model: torch.nn.Module, atol: float = 1e-8) -> ParamDiff:
    current = {name: p.detach() for name, p in model.named_parameters()}

    unchanged_trainable: list[str] = []
    changed_trainable: list[str] = []
    max_update_norm: dict[str, float] = {}
    for name, before_t in before.trainable.items():
        after_t = current.get(name)
        if after_t is None:
            continue
        delta = (after_t - before_t).float()
        norm = torch.linalg.vector_norm(delta).item()
        max_update_norm[name] = norm
        if norm <= atol:
            unchanged_trainable.append(name)
        else:
            changed_trainable.append(name)

    changed_frozen: list[str] = []
    for name, before_t in before.frozen.items():
        after_t = current.get(name)
        if after_t is None:
            continue
        delta = (after_t - before_t).float()
        norm = torch.linalg.vector_norm(delta).item()
        if norm > atol:
            changed_frozen.append(name)

    return ParamDiff(
        unchanged_trainable=unchanged_trainable,
        changed_trainable=changed_trainable,
        changed_frozen=changed_frozen,
        max_update_norm=max_update_norm,
    )
