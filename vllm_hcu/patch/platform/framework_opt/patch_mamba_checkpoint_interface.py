# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Allow an internal checkpoint to reuse a private resumed Mamba slot."""

from __future__ import annotations

import functools
from types import ModuleType

from ._common import (
    already_applied,
    load_exact_module,
    require_callable,
    require_signature_prefix,
)

TARGET_MODULE = "vllm.v1.kv_cache_interface"
PATCH_ID = "platform.framework_opt.mamba.checkpoint_interface"
TARGETS = (f"{TARGET_MODULE}.is_mamba_prefill_checkpoint_valid",)
_MARKER = "_vllm_hcu_mamba_checkpoint_interface_applied"
_WRAPPER = "_vllm_hcu_mamba_checkpoint_interface_wrapper"


def is_mamba_prefill_checkpoint_valid(
    query_start: int,
    query_end: int,
    checkpoint_position: int,
    hash_block_size: int,
    mamba_block_size: int,
    checkpoint_alignment: int | None,
) -> bool:
    if checkpoint_alignment is None:
        return False
    assert checkpoint_alignment > 0
    checkpoint_col = (query_end + mamba_block_size - 1) // mamba_block_size - 2
    return (
        query_start % hash_block_size == 0
        # The initial state is consumed before this private slot is exported.
        # A column before it, including -1 for a one-block query, is unsafe.
        and checkpoint_col >= query_start // mamba_block_size
        and query_start + hash_block_size <= checkpoint_position
        and query_start < checkpoint_position < query_end
        and (checkpoint_position - query_start) % checkpoint_alignment == 0
    )


def apply_to_module(module: ModuleType) -> bool:
    interface = load_exact_module(TARGET_MODULE, module)
    name = "is_mamba_prefill_checkpoint_valid"
    if already_applied(interface, _MARKER, ((interface, name, _WRAPPER),)):
        return False
    original = require_callable(interface, name, TARGETS[0])
    require_signature_prefix(
        original,
        TARGETS[0],
        (
            "query_start",
            "query_end",
            "checkpoint_position",
            "hash_block_size",
            "mamba_block_size",
            "checkpoint_alignment",
        ),
    )
    replacement = functools.wraps(original)(
        # Keep the shared implementation independent of wrappers' metadata.
        lambda *args, **kwargs: is_mamba_prefill_checkpoint_valid(*args, **kwargs)
    )
    setattr(replacement, _WRAPPER, True)
    interface._vllm_hcu_original_checkpoint_valid = original
    setattr(interface, name, replacement)
    setattr(interface, _MARKER, True)
    return True


def apply(module: ModuleType | None = None) -> bool:
    return apply_to_module(load_exact_module(TARGET_MODULE, module))
