# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Plugin-owned physical checkpoint addresses, scoped to one scheduled batch."""

from __future__ import annotations

import functools
from collections.abc import Callable
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass

TARGETS_ATTRIBUTE = "_hcu_mamba_checkpoint_targets"
# layer -> request -> (physical block, query start, query end, state position).
CheckpointTargets = dict[str, dict[str, tuple[int, int, int, int]]]


@dataclass
class CheckpointStep:
    targets: CheckpointTargets
    req_ids: list[str] | Callable[[], list[str]] | None = None


_STEP: ContextVar[CheckpointStep | None] = ContextVar(
    "hcu_mamba_checkpoint_step", default=None
)


@contextmanager
def checkpoint_step_scope(scheduler_output, req_ids=None):
    step = CheckpointStep(getattr(scheduler_output, TARGETS_ATTRIBUTE, {}), req_ids)
    token = _STEP.set(step)
    try:
        yield step
    finally:
        _STEP.reset(token)


def bind_checkpoint_requests(req_ids):
    step = _STEP.get()
    if step is not None:
        step.req_ids = req_ids


def checkpoint_targets_for_builder(builder, rows):
    step = _STEP.get()
    if step is None or not step.targets:
        return [None] * len(rows)
    req_ids = step.req_ids() if callable(step.req_ids) else step.req_ids
    if req_ids is None:
        raise RuntimeError("Checkpoint addresses require the worker request order")
    layers = getattr(builder, "layer_names", ())
    targets = [step.targets.get(name, {}) for name in layers]
    if not targets:
        return [None] * len(rows)
    if any(target != targets[0] for target in targets[1:]):
        raise RuntimeError("Layers sharing metadata have different checkpoint slots")
    # Padding rows have no request and must never acquire an export address.
    return [
        targets[0].get(req_ids[row]) if row < len(req_ids) else None for row in rows
    ]


def collect_checkpoint_targets(output, kv_cache_config, managers):
    targets: CheckpointTargets = {}
    for group, manager in zip(kv_cache_config.kv_cache_groups, managers):
        active = getattr(manager, "_hcu_checkpoint_targets", {})
        scheduled = {}
        for req_id, count in output.num_scheduled_tokens.items():
            target = active.get(req_id)
            if target is None:
                continue
            block, start, end, position = target
            if end - start != count:
                raise RuntimeError("Checkpoint slot belongs to a different query")
            scheduled[req_id] = (block.block_id, start, end, position)
        if scheduled:
            for name in group.layer_names:
                targets[name] = scheduled
    setattr(output, TARGETS_ATTRIBUTE, targets)


def checkpoint_runner_scope(function):
    """MRV1 reads request order after its batch has been reordered."""

    @functools.wraps(function)
    def execute(self, scheduler_output, *args, **kwargs):
        with checkpoint_step_scope(scheduler_output, lambda: self.input_batch.req_ids):
            return function(self, scheduler_output, *args, **kwargs)

    return execute
