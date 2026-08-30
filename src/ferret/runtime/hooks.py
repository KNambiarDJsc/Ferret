"""Installs global `torch.optim` step hooks so `ferret.monitor()` can observe real training
loops without requiring any changes to user code.

Uses `torch.optim.register_optimizer_step_pre_hook` / `register_optimizer_step_post_hook`
(public PyTorch API, stable since 1.13 — see
https://docs.pytorch.org/docs/stable/generated/torch.optim.register_optimizer_step_post_hook.html)
rather than monkeypatching `Optimizer.step` directly. This matters: `Optimizer.step` is
overridden by every concrete optimizer (`SGD.step`, `AdamW.step`, ...), so patching the
base class method alone would silently never fire. The registered global hooks are called
by PyTorch's own per-subclass `step` wrapper for every optimizer, regardless of which class
defines `step`.

Works for any optimizer subclassing `torch.optim.Optimizer` that calls `.step()` — true for
every mainstream PyTorch training loop (custom, HF Trainer, Accelerate, TRL). Hooks are
removed when the `monitor()` context exits, even on exception.
"""

from __future__ import annotations

import sys
from collections import defaultdict
from typing import Any

import torch

# Public since torch 1.13, but only re-exported at the `torch.optim` top level in newer
# releases; `torch.optim.optimizer` is where they're actually defined on every version.
from torch.optim.optimizer import (
    register_optimizer_step_post_hook,
    register_optimizer_step_pre_hook,
)

from ferret.probes.gradients import inspect_gradients
from ferret.probes.parameters import snapshot_parameters
from ferret.runtime.recorder import Recorder
from ferret.runtime.sentinels import StepObservation, classify_step


class StepLimitReached(SystemExit):
    """Raised by the interceptor once `max_steps` optimizer.step() calls have been observed,
    so `ferret smoke <script>` can bound an otherwise-unbounded training loop.

    Subclasses SystemExit so a script's `except Exception:` handlers don't accidentally
    swallow it, matching normal Python "let this actually stop the process" semantics.
    """


class OptimizerStepInterceptor:
    """Context manager that installs global optimizer step hooks for its lifetime."""

    def __init__(
        self, recorder: Recorder, sample_rate: float = 1.0, max_steps: int | None = None
    ) -> None:
        self.recorder = recorder
        self.sample_rate = sample_rate
        self.max_steps = max_steps
        self._step_counts: dict[int, int] = defaultdict(int)
        self._pre_state: dict[int, dict[str, Any]] = {}
        self._total_steps = 0
        self._pre_handle = None
        self._post_handle = None
        self._optimized_param_ids: set[int] = set()
        self._uncovered_scanned = False
        self.uncovered_trainable_count = 0
        self.uncovered_trainable_shapes: list[str] = []

    def _should_sample(self, step_index: int) -> bool:
        if self.sample_rate >= 1.0:
            return True
        stride = max(1, round(1 / self.sample_rate))
        return step_index % stride == 0

    def _pre_hook(self, optimizer: torch.optim.Optimizer, args: tuple, kwargs: dict) -> None:
        opt_id = id(optimizer)
        step_index = self._step_counts[opt_id]
        if not self._should_sample(step_index):
            return

        params = [p for group in optimizer.param_groups for p in group["params"]]
        self._optimized_param_ids.update(id(p) for p in params)
        grads = inspect_gradients(_ParamOnlyModule(params))
        before = {id(p): p.detach().clone() for p in params}
        self._pre_state[opt_id] = {
            "params": params,
            "before": before,
            "grad_missing": len(grads.missing),
            "grad_nonfinite": len(grads.nonfinite),
            "grad_norm_mean": (sum(grads.norms.values()) / len(grads.norms))
            if grads.norms
            else 0.0,
            "trainable_total": sum(1 for p in params if p.requires_grad),
        }

    def _post_hook(self, optimizer: torch.optim.Optimizer, args: tuple, kwargs: dict) -> None:
        opt_id = id(optimizer)
        step_index = self._step_counts[opt_id]
        self._step_counts[opt_id] += 1

        state = self._pre_state.pop(opt_id, None)
        if state is None:
            return  # not sampled this step

        self._scan_uncovered_trainable_parameters()

        params = state["params"]
        update_norms = [
            torch.linalg.vector_norm((p.detach() - state["before"][id(p)]).float()).item()
            for p in params
        ]
        update_norm_mean = sum(update_norms) / len(update_norms) if update_norms else 0.0

        obs = StepObservation(
            step=step_index,
            optimizer_id=opt_id,
            grad_missing=state["grad_missing"],
            grad_nonfinite=state["grad_nonfinite"],
            grad_norm_mean=state["grad_norm_mean"],
            update_norm_mean=update_norm_mean,
            changed_frozen_count=0,
            trainable_total=state["trainable_total"],
        )
        codes = classify_step(obs)
        self.recorder.emit(
            "optimizer_step",
            step=step_index,
            optimizer_id=opt_id,
            grad_missing=state["grad_missing"],
            grad_nonfinite=state["grad_nonfinite"],
            grad_norm_mean=state["grad_norm_mean"],
            update_norm_mean=update_norm_mean,
            trainable_total=state["trainable_total"],
            sentinel_codes=codes,
        )

        self._total_steps += 1
        if self.max_steps is not None and self._total_steps >= self.max_steps:
            self.recorder.emit("step_limit_reached", total_steps=self._total_steps)
            raise StepLimitReached(0)

    def _scan_uncovered_trainable_parameters(self) -> None:
        """Best-effort NO_PARAMETER_UPDATE-via-omission detection.

        `ferret monitor`/`ferret smoke <script>` only see optimizer.step() calls, never the
        model object, so they structurally cannot know "which parameters *should* be
        trainable" the way `probes.learning.run_smoke` can (it's handed the model directly).
        As a best effort, this walks `nn.Module`/`nn.Parameter` objects *reachable from local
        variables on the call stack* at the moment `optimizer.step()` fires, for parameters
        with `requires_grad=True` that were never seen in any optimizer's `param_groups`.

        Deliberately scoped to the call stack (`sys._getframe`), not a global `gc.get_objects()`
        sweep of the whole process: a global sweep would flag *any* live trainable parameter
        anywhere in the interpreter, including ones that are legitimately not meant to be
        optimized here -- e.g. a frozen teacher model kept alive for a knowledge-distillation
        comparison, or an unrelated model left over from a previous cell in a notebook. Walking
        the stack's locals instead means "things actually in scope of this training call,"
        which is a much closer proxy for "things the caller would consider part of this run."

        Must run from inside a `_post_hook` call (synchronously nested inside the user's
        training loop), not at `monitor()` __exit__: by then the call stack has already
        unwound, so nothing would be found. Running on the first observed step means anything
        assigned to a local *after* that step (rare) could be missed — see
        docs/limitations.md.
        """
        if self._uncovered_scanned:
            return
        self._uncovered_scanned = True

        seen_module_ids: set[int] = set()

        def visit_module(module: torch.nn.Module) -> None:
            if id(module) in seen_module_ids:
                return
            seen_module_ids.add(id(module))
            for p in module.parameters(recurse=True):
                if p.requires_grad and id(p) not in self._optimized_param_ids:
                    self.uncovered_trainable_count += 1
                    self.uncovered_trainable_shapes.append(str(list(p.shape)))

        seen_value_ids: set[int] = set()
        frame = sys._getframe(2)  # caller of the post-hook dispatcher, i.e. optimizer.step()
        while frame is not None:
            for value in frame.f_locals.values():
                if id(value) in seen_value_ids:
                    continue
                seen_value_ids.add(id(value))
                if isinstance(value, torch.nn.Module):
                    visit_module(value)
                elif hasattr(value, "__dict__"):
                    # Shallow attribute scan: catches the very common `self.model = ...`
                    # pattern in class-based training loops (e.g. a Trainer subclass) where
                    # the model itself isn't a bare local variable.
                    for attr in vars(value).values():
                        if isinstance(attr, torch.nn.Module):
                            visit_module(attr)
            frame = frame.f_back

    def __enter__(self) -> OptimizerStepInterceptor:
        self._pre_handle = register_optimizer_step_pre_hook(self._pre_hook)
        self._post_handle = register_optimizer_step_post_hook(self._post_hook)
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if self._pre_handle is not None:
            self._pre_handle.remove()
        if self._post_handle is not None:
            self._post_handle.remove()


class _ParamOnlyModule:
    """Adapter so `probes.gradients.inspect_gradients` (which expects `.named_parameters()`)
    can run over a plain list of parameters gathered from `optimizer.param_groups`."""

    def __init__(self, params: list[torch.nn.Parameter]) -> None:
        self._params = params

    def named_parameters(self):
        for i, p in enumerate(self._params):
            yield f"param_{i}", p


__all__ = [
    "OptimizerStepInterceptor",
    "StepLimitReached",
    "snapshot_parameters",
    "inspect_gradients",
]
