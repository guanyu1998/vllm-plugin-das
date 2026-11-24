# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Keep resumed Mamba states out of hashes for unrelated block boundaries.

All changes are process-local adapters. No vLLM source mutation is needed.
The original allocation, CoW, retention and connector paths remain in charge;
this adapter tracks the token position represented by each exceptional slot.
"""

from __future__ import annotations

import functools
from types import ModuleType

from ._common import (
    already_applied,
    load_exact_module,
    require_callable,
    require_class,
    require_signature_prefix,
)
from .patch_mamba_checkpoint_interface import is_mamba_prefill_checkpoint_valid

TARGET_MODULE = "vllm.v1.core.single_type_kv_cache_manager"
PATCH_ID = "platform.framework_opt.mamba.checkpoint_cache"
TARGETS = (
    f"{TARGET_MODULE}.SingleTypeKVCacheManager.cache_blocks",
    f"{TARGET_MODULE}.MambaManager",
)
_MARKER = "_vllm_hcu_mamba_checkpoint_cache_applied"
_WRAPPER = "_vllm_hcu_mamba_checkpoint_cache_wrapper"


def apply_to_module(module: ModuleType) -> bool:
    managers = load_exact_module(TARGET_MODULE, module)
    base = require_class(managers, "SingleTypeKVCacheManager", TARGETS[0])
    mamba = require_class(managers, "MambaManager", TARGETS[1])
    names = (
        "__init__",
        "_needs_internal_checkpoint",
        "get_num_blocks_to_allocate",
        "pop_blocks_for_free",
        "cache_blocks",
        "_cache_partial_tail_block",
    )
    wrapped = ((base, "cache_blocks", _WRAPPER),) + tuple(
        (mamba, name, _WRAPPER)
        for name in names + ("_record_mid_block_states", "_refine_block_mask")
    )
    if already_applied(managers, _MARKER, wrapped):
        return False
    original = {
        name: require_callable(mamba, name, f"{TARGETS[1]}.{name}") for name in names
    }
    base_cache = require_callable(base, "cache_blocks", TARGETS[0])
    contracts = {
        "__init__": ("self", "kv_cache_spec", "block_pool"),
        "_needs_internal_checkpoint": (
            "self",
            "request_id",
            "query_start",
            "query_end",
            "checkpoint_position",
        ),
        "get_num_blocks_to_allocate": (
            "self",
            "request_id",
            "num_tokens",
            "new_computed_blocks",
            "total_computed_tokens",
            "num_local_computed_tokens",
            "num_tokens_main_model",
            "apply_admission_cap",
        ),
        "pop_blocks_for_free": ("self", "request_id"),
        "cache_blocks": (
            "self",
            "request",
            "num_tokens",
            "retention_interval",
            "replay_boundary",
        ),
        "_cache_partial_tail_block": ("self", "request", "num_tokens"),
    }
    for name, parameters in contracts.items():
        require_signature_prefix(original[name], f"{TARGETS[1]}.{name}", parameters)
    require_signature_prefix(base_cache, TARGETS[0], contracts["cache_blocks"])

    @functools.wraps(original["__init__"])
    def init(self, kv_cache_spec, block_pool, **kwargs):
        original["__init__"](self, kv_cache_spec, block_pool, **kwargs)
        if self.mamba_cache_mode == "align":
            self._checkpoint_indices = {}
            self._req_chunk_ranges = {}
            self._mid_block_states = {}

    def needs_checkpoint(self, request_id, query_start, query_end, checkpoint_position):
        checkpoint_idx = (query_end + self.block_size - 1) // self.block_size - 2
        reuses_resumed_block = (
            query_start % self.block_size != 0
            and checkpoint_idx == query_start // self.block_size
        )
        blocks = self.req_to_blocks[request_id]
        return (
            self.has_prefill_checkpoint_blocks
            and is_mamba_prefill_checkpoint_valid(
                query_start,
                query_end,
                checkpoint_position,
                self.block_pool.hash_block_size,
                self.block_size,
                self.kv_cache_spec.prefill_checkpoint_alignment,
            )
            and checkpoint_idx >= 0
            and (
                reuses_resumed_block
                or checkpoint_idx >= len(blocks)
                or blocks[checkpoint_idx].is_null
                or (
                    request_id in self._allocated_block_reqs
                    and checkpoint_idx >= len(blocks) - self.num_speculative_blocks
                )
            )
        )

    @functools.wraps(original["get_num_blocks_to_allocate"])
    def get_num_blocks(
        self,
        request_id,
        num_tokens,
        new_computed_blocks,
        total_computed_tokens,
        num_local_computed_tokens,
        num_tokens_main_model,
        apply_admission_cap=False,
    ):
        result = original["get_num_blocks_to_allocate"](
            self,
            request_id,
            num_tokens,
            new_computed_blocks,
            total_computed_tokens,
            num_local_computed_tokens,
            num_tokens_main_model,
            apply_admission_cap=apply_admission_cap,
        )
        same_step_hit = (
            len(new_computed_blocks) > 0
            and new_computed_blocks[-1].block_hash in self.cached_blocks_this_step
        )
        if (
            self.mamba_cache_mode == "align"
            and not apply_admission_cap
            and not same_step_hit
        ):
            self._req_chunk_ranges[request_id] = (
                total_computed_tokens,
                num_tokens_main_model,
            )
            if self._checkpoint_positions.get(request_id, 0) > 0:
                # Cache publication can receive a different num_tokens under
                # multi-module MTP. Retain the slot selected at allocation.
                self._checkpoint_indices[request_id] = (
                    num_tokens_main_model + self.block_size - 1
                ) // self.block_size - 2
            else:
                self._checkpoint_indices.pop(request_id, None)
        return result

    @functools.wraps(original["pop_blocks_for_free"])
    def pop_blocks(self, request_id):
        result = original["pop_blocks_for_free"](self, request_id)
        if self.mamba_cache_mode == "align":
            for state in (
                self._checkpoint_indices,
                self._req_chunk_ranges,
                self._mid_block_states,
            ):
                state.pop(request_id, None)
        return result

    def record_mid_block_states(self, request, query_start, query_end):
        request_id = request.request_id
        prefill_end = max(request.num_prompt_tokens, request.num_tokens - 1)
        if query_start + 1 >= prefill_end:
            self._checkpoint_positions.pop(request_id, None)
            self._checkpoint_indices.pop(request_id, None)
            return
        states = self._mid_block_states.setdefault(request_id, {})
        start_idx = query_start // self.block_size
        last_idx = (query_end + self.block_size - 1) // self.block_size - 1
        if query_start % self.block_size and start_idx < last_idx:
            states[start_idx] = query_start
        checkpoint_position = self._checkpoint_positions.get(request_id, 0)
        if checkpoint_position > 0:
            checkpoint_idx = self._checkpoint_indices[request_id]
            if checkpoint_position != (checkpoint_idx + 1) * self.block_size:
                states[checkpoint_idx] = checkpoint_position
            else:
                states.pop(checkpoint_idx, None)

    def refine_block_mask(self, request, start_block, end_block, block_mask):
        states = getattr(self, "_mid_block_states", {}).get(request.request_id)
        if not states:
            return block_mask
        mask = (
            [True] * (end_block - start_block)
            if block_mask is None
            else list(block_mask)
        )
        for block_idx in states:
            if start_block <= block_idx < end_block:
                mask[block_idx - start_block] = False
        return mask

    @functools.wraps(base_cache)
    def cache_full_blocks(
        self, request, num_tokens, retention_interval=None, *, replay_boundary
    ):
        if not isinstance(self, mamba) or not getattr(
            self, "_mid_block_states", {}
        ).get(request.request_id):
            return base_cache(
                self,
                request,
                num_tokens,
                retention_interval,
                replay_boundary=replay_boundary,
            )

        num_cached_blocks = self.num_cached_block.get(request.request_id, 0)
        num_full_blocks = num_tokens // self.block_size
        if num_cached_blocks >= num_full_blocks:
            return
        reachable_boundaries = [replay_boundary]
        if request.shared_prefix_boundary:
            reachable_boundaries.append(request.shared_prefix_boundary)
        block_mask = self.reachable_block_mask(
            start_block=num_cached_blocks,
            end_block=num_full_blocks,
            alignment_tokens=self.cache_hit_alignment_tokens,
            kv_cache_spec=self.kv_cache_spec,
            use_eagle=self.use_eagle,
            retention_interval=retention_interval,
            reachable_boundaries=reachable_boundaries,
            dcp_world_size=self.dcp_world_size,
        )
        self.block_pool.cache_full_blocks(
            request=request,
            blocks=self.req_to_blocks[request.request_id],
            num_cached_blocks=num_cached_blocks,
            num_full_blocks=num_full_blocks,
            block_size=self.block_size,
            kv_cache_group_id=self.kv_cache_group_id,
            block_mask=self._refine_block_mask(
                request, num_cached_blocks, num_full_blocks, block_mask
            ),
        )
        self.num_cached_block[request.request_id] = num_full_blocks

    @functools.wraps(original["cache_blocks"])
    def cache_blocks(
        self, request, num_tokens, retention_interval=None, *, replay_boundary
    ):
        if self.mamba_cache_mode == "align":
            chunk_range = self._req_chunk_ranges.pop(request.request_id, None)
            if chunk_range is not None:
                self._record_mid_block_states(request, *chunk_range)
        return original["cache_blocks"](
            self,
            request,
            num_tokens,
            retention_interval,
            replay_boundary=replay_boundary,
        )

    @functools.wraps(original["_cache_partial_tail_block"])
    def cache_partial_tail(self, request, num_tokens):
        position = getattr(self, "_checkpoint_positions", {}).get(request.request_id, 0)
        if position <= 0:
            return original["_cache_partial_tail_block"](self, request, num_tokens)
        index = self._checkpoint_indices[request.request_id]
        blocks = self.req_to_blocks[request.request_id]
        assert 0 <= index < len(blocks)
        block = blocks[index]
        if block.block_hash_num_tokens == position:
            return None
        return self.block_pool.cache_partial_block(
            request=request,
            block=block,
            num_tokens=position,
            kv_cache_group_id=self.kv_cache_group_id,
            block_size=self.block_size,
            replace_existing_hashes=True,
        )

    replacements = {
        "__init__": init,
        "_needs_internal_checkpoint": functools.wraps(
            original["_needs_internal_checkpoint"]
        )(needs_checkpoint),
        "get_num_blocks_to_allocate": get_num_blocks,
        "pop_blocks_for_free": pop_blocks,
        "cache_blocks": cache_blocks,
        "_cache_partial_tail_block": cache_partial_tail,
        "_record_mid_block_states": record_mid_block_states,
        "_refine_block_mask": refine_block_mask,
    }
    for function in (cache_full_blocks, *replacements.values()):
        setattr(function, _WRAPPER, True)
    managers._vllm_hcu_original_mamba_checkpoint_methods = original
    managers._vllm_hcu_original_mamba_base_cache_blocks = base_cache
    base.cache_blocks = cache_full_blocks
    for name, function in replacements.items():
        setattr(mamba, name, function)
    setattr(managers, _MARKER, True)
    return True


def apply(module: ModuleType | None = None) -> bool:
    return apply_to_module(load_exact_module(TARGET_MODULE, module))
