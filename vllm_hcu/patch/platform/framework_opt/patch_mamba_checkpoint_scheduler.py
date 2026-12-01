# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Let checkpoint-capable prefill cross a resumed block within its budget."""

from __future__ import annotations
import __future__

import ast
import functools
import inspect
import linecache
import textwrap
from types import ModuleType

from ._common import (
    PatchCompatibilityError,
    already_applied,
    load_exact_module,
    require_callable,
    require_class,
    require_signature_prefix,
)
from .patch_mamba_checkpoint_interface import is_mamba_prefill_checkpoint_valid

TARGET_MODULE = "vllm.v1.core.sched.scheduler"
PATCH_ID = "platform.framework_opt.mamba.checkpoint_scheduler"
TARGETS = (
    f"{TARGET_MODULE}.Scheduler._mamba_block_aligned_split",
    f"{TARGET_MODULE}.Scheduler._update_after_schedule",
)
_MARKER = "_vllm_hcu_mamba_checkpoint_scheduler_applied"
_WRAPPER = "_vllm_hcu_mamba_checkpoint_scheduler_wrapper"


def _adapt_split(function):
    """Change one audited stop condition, preserving the upstream scheduler.

    Rewriting the function in memory retains all chunk-budget, Eagle, shared
    prefix and partial-tail rules. An unknown upstream condition fails closed.
    """
    try:
        tree = ast.parse(textwrap.dedent(inspect.getsource(function)))
    except (OSError, TypeError, SyntaxError) as exc:
        raise PatchCompatibilityError(f"cannot inspect {TARGETS[0]}") from exc
    if (
        function.__closure__
        or len(tree.body) != 1
        or not isinstance(tree.body[0], ast.FunctionDef)
    ):
        raise PatchCompatibilityError(f"unsupported function contract for {TARGETS[0]}")
    old = ast.parse(
        "start % block_size != 0 and not use_internal_checkpoint", mode="eval"
    ).body
    new = ast.parse(
        "start % block_size != 0 and not self.mamba_has_prefill_checkpoint_blocks",
        mode="eval",
    ).body
    candidates = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.IfExp)
        and isinstance(node.body, ast.Name)
        and node.body.id == "next_block_boundary"
        and isinstance(node.orelse, ast.Constant)
        and node.orelse.value == 0
    ]
    if len(candidates) != 1:
        raise PatchCompatibilityError(
            f"expected one resumed-block stop in {TARGETS[0]}"
        )
    stop = candidates[0]
    if ast.dump(stop.test) == ast.dump(new):
        return function
    if ast.dump(stop.test) != ast.dump(old):
        raise PatchCompatibilityError(f"unknown resumed-block stop in {TARGETS[0]}")
    stop.test = new
    tree.body[0].decorator_list = []
    source = ast.unparse(ast.fix_missing_locations(tree)) + "\n"
    filename = f"<{PATCH_ID}>"
    namespace = {}
    exec(  # noqa: S102 - audited upstream function, compiled only in memory
        compile(
            source,
            filename,
            "exec",
            flags=__future__.annotations.compiler_flag,
            dont_inherit=True,
        ),
        function.__globals__,
        namespace,
    )
    linecache.cache[filename] = (len(source), None, source.splitlines(True), filename)
    return functools.wraps(function)(namespace[function.__name__])


def apply_to_module(module: ModuleType) -> bool:
    target = load_exact_module(TARGET_MODULE, module)
    scheduler = require_class(target, "Scheduler", f"{TARGET_MODULE}.Scheduler")
    name = "_mamba_block_aligned_split"
    if already_applied(
        target,
        _MARKER,
        ((scheduler, name, _WRAPPER),
         (scheduler, "_update_after_schedule", _WRAPPER)),
    ):
        return False
    original = require_callable(scheduler, name, TARGETS[0])
    require_signature_prefix(
        original,
        TARGETS[0],
        (
            "self",
            "request",
            "num_new_tokens",
            "num_new_local_computed_tokens",
            "num_external_computed_tokens",
        ),
    )
    adapted = _adapt_split(original)
    original_update = require_callable(
        scheduler, "_update_after_schedule", TARGETS[1]
    )
    require_signature_prefix(original_update, TARGETS[1], ("self", "scheduler_output"))

    @functools.wraps(original_update)
    def update_after_schedule(self, scheduler_output):
        result = original_update(self, scheduler_output)
        from vllm_hcu.v1.mamba_checkpoint import collect_checkpoint_targets

        # The native schedule calls this hook just before returning its output.
        # Keep schedule itself inspectable: the prefill delayer AST-rewrites it
        # per EngineCore and deliberately rejects closure wrappers.
        collect_checkpoint_targets(
            scheduler_output,
            self.kv_cache_config,
            self.kv_cache_manager.coordinator.single_type_managers,
        )
        return result

    @functools.wraps(original)
    def split(
        self,
        request,
        num_new_tokens,
        num_new_local_computed_tokens=0,
        num_external_computed_tokens=0,
    ):
        return adapted(
            self,
            request,
            num_new_tokens,
            num_new_local_computed_tokens,
            num_external_computed_tokens,
        )

    setattr(split, _WRAPPER, True)
    setattr(update_after_schedule, _WRAPPER, True)
    # Also handle discovery after Scheduler imported the upstream predicate.
    target.is_mamba_prefill_checkpoint_valid = is_mamba_prefill_checkpoint_valid
    target._vllm_hcu_original_checkpoint_split = original
    target._vllm_hcu_original_checkpoint_update_after_schedule = original_update
    setattr(scheduler, name, split)
    scheduler._update_after_schedule = update_after_schedule
    setattr(target, _MARKER, True)
    return True


def apply(module: ModuleType | None = None) -> bool:
    return apply_to_module(load_exact_module(TARGET_MODULE, module))
