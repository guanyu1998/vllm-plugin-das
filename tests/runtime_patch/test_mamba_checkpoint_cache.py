# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Exercise native cache allocation with only the plugin checkpoint fixes."""

from __future__ import annotations

from types import ModuleType, SimpleNamespace

import pytest
import torch
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
    MambaSpec,
)
from vllm.v1.request import Request

from vllm_hcu.patch.platform.framework_opt import (
    patch_mamba_checkpoint_cache as cache_patch,
)
from vllm_hcu.patch.platform.framework_opt import (
    patch_mamba_checkpoint_interface as interface_patch,
)
from vllm_hcu.patch.platform.framework_opt import (
    patch_mamba_checkpoint_scheduler as scheduler_patch,
)
from vllm_hcu.patch.platform.framework_opt._common import PatchCompatibilityError

pytest_plugins = ("tests.fixtures.mamba_checkpoint",)


@pytest.fixture(autouse=True)
def _activate_contract(mamba_checkpoint_contract):
    init_none_hash(sha256)


def _request(name, tokens):
    return Request(
        request_id=name,
        prompt_token_ids=tokens,
        sampling_params=SamplingParams(max_tokens=17),
        pooling_params=None,
        block_hasher=get_request_block_hasher(16, sha256),
    )


def _manager(speculative=0, checkpoints=1, mamba_groups=1):
    specs = [
        FullAttentionSpec(
            block_size=16, num_kv_heads=1, head_size=1, dtype=torch.float32
        )
    ]
    specs.extend(
        MambaSpec(
            block_size=64,
            shapes=((1, 1),),
            dtypes=(torch.float32,),
            mamba_cache_mode="align",
            num_speculative_blocks=speculative,
            num_prefill_checkpoint_blocks=checkpoints,
            prefill_checkpoint_alignment=16 if checkpoints else None,
        )
        for _ in range(mamba_groups)
    )
    config = KVCacheConfig(
        num_blocks=128,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroupSpec([f"layer{i}"], spec) for i, spec in enumerate(specs)
        ],
    )
    return KVCacheManager(
        config,
        max_model_len=8192,
        enable_caching=True,
        scheduler_block_size=64,
        hash_block_size=16,
    )


@pytest.mark.parametrize("source", ["local", "external"])
@pytest.mark.parametrize("chunk_end", [150, 192, 230])
@pytest.mark.parametrize("speculative", [0, 3])
@pytest.mark.parametrize("retention_interval", [None, 0])
def test_mid_block_resume_never_publishes_a_false_boundary(
    source,
    chunk_end,
    speculative,
    retention_interval,
):
    """State@96 must never be published as state@128, including PD and MTP."""
    manager = _manager(speculative=speculative)
    manager.coordinator.retention_interval = retention_interval
    if source == "local":
        owner = _request("owner", list(range(100)))
        assert manager.allocate_slots(owner, 100) is not None
        manager.free(owner)
        manager.new_step_starts()
    manager.take_boundary_state_offloads()
    request = _request("resume", list(range(300)))
    computed, hit, _ = manager.get_computed_blocks(request)
    request.shared_prefix_boundary = 128
    external = 96 if source == "external" else 0
    assert hit + external == 96
    assert (
        manager.allocate_slots(
            request,
            chunk_end - 96,
            hit,
            computed,
            num_external_computed_tokens=external,
        )
        is not None
    )

    mamba = manager.coordinator.single_type_managers[1]
    resumed = manager.get_blocks(request.request_id).blocks[1][1]
    assert resumed.block_hash_num_tokens != 128
    assert manager.block_pool.get_cached_block(request.block_hashes[7], [1]) is None
    offloads = manager.take_boundary_state_offloads().get(request.request_id, [])
    assert (1, resumed.block_id, 128) not in offloads
    position = mamba._checkpoint_positions[request.request_id]
    index = mamba._checkpoint_indices[request.request_id]
    checkpoint = manager.get_blocks(request.request_id).blocks[1][index]
    assert checkpoint.block_hash_num_tokens == position
    manager.free(request)
    manager.new_step_starts()

    probe = _request("probe", list(range(128)) + [999] * 16)
    assert manager.get_computed_blocks(probe)[1] == (96 if source == "local" else 0)
    assert all(
        request.request_id not in state
        for state in (
            mamba._mid_block_states,
            mamba._req_chunk_ranges,
            mamba._checkpoint_indices,
        )
    )


@pytest.mark.parametrize("published_tokens", [192, 193, 195])
def test_mtp_publishes_the_slot_reserved_at_allocation(published_tokens):
    manager = _manager(speculative=3, mamba_groups=2)
    request = _request("mtp", list(range(300)))
    assert manager.allocate_slots(request, 192, delay_cache_blocks=True) is not None
    for mamba in manager.coordinator.single_type_managers[1:]:
        assert mamba._checkpoint_indices[request.request_id] == 1
    # The publication count may include speculative tokens across a block edge.
    manager.cache_blocks(request, published_tokens)
    for mamba in manager.coordinator.single_type_managers[1:]:
        blocks = mamba.req_to_blocks[request.request_id]
        assert blocks[1].block_hash_num_tokens == 176
        assert blocks[2].block_hash_num_tokens != 176


def test_admission_probe_does_not_replace_a_pending_checkpoint():
    manager = _manager(speculative=3)
    request = _request("probe", list(range(300)))
    assert manager.allocate_slots(request, 150, delay_cache_blocks=True) is not None
    mamba = manager.coordinator.single_type_managers[1]
    before = [
        dict(state)
        for state in (
            mamba._checkpoint_positions,
            mamba._checkpoint_indices,
            mamba._req_chunk_ranges,
        )
    ]
    mamba.get_num_blocks_to_allocate(
        request.request_id,
        233,
        [],
        150,
        0,
        230,
        apply_admission_cap=True,
    )
    assert before == [
        mamba._checkpoint_positions,
        mamba._checkpoint_indices,
        mamba._req_chunk_ranges,
    ]


@pytest.mark.parametrize(
    ("start", "end", "position", "alignment", "expected"),
    [
        (96, 150, 144, 16, True),
        (96, 192, 176, 16, True),
        (96, 230, 224, 16, True),
        (128, 150, 144, 16, False),
        (0, 63, 48, 16, False),
        (97, 150, 144, 16, False),
        (96, 150, 144, None, False),
        (96, 150, 150, 16, False),
        (96, 150, 145, 16, False),
    ],
)
def test_checkpoint_validation(start, end, position, alignment, expected):
    from vllm.v1.kv_cache_interface import is_mamba_prefill_checkpoint_valid

    assert (
        is_mamba_prefill_checkpoint_valid(start, end, position, 16, 64, alignment)
        is expected
    )


@pytest.mark.parametrize(
    ("budget", "capable", "expected"),
    [(38400, True, 35264), (41600, True, 38863), (38400, False, 64)],
)
def test_long_resume_preserves_budget_and_required_boundaries(
    budget, capable, expected
):
    scheduler = SimpleNamespace(
        cache_config=SimpleNamespace(block_size=3200),
        hash_block_size=64,
        mamba_has_prefill_checkpoint_blocks=capable,
        mamba_prefill_checkpoint_alignment=64 if capable else None,
        use_eagle_block_drop=True,
        mamba_partial_cache_hit=True,
        mamba_fine_grained_prefix_cache=False,
        max_num_scheduled_tokens=budget,
        scheduler_config=SimpleNamespace(long_prefill_token_threshold=0),
    )
    request = SimpleNamespace(
        request_id="long",
        num_computed_tokens=211136,
        num_prompt_tokens=249999,
        num_tokens=249999,
        shared_prefix_boundary=0,
    )
    result = Scheduler._mamba_block_aligned_split(
        scheduler, request, min(budget, 38863)
    )
    assert result == expected
    assert result <= budget


def test_adapters_are_idempotent_and_registered_before_the_scheduler():
    from vllm_hcu.patch.platform import platform_framework_callback_names

    callbacks = list(platform_framework_callback_names())
    for adapter in (interface_patch, cache_patch, scheduler_patch):
        assert (adapter.PATCH_ID, adapter.TARGET_MODULE) in callbacks
        assert adapter.apply() is False
    assert callbacks.index(
        (scheduler_patch.PATCH_ID, scheduler_patch.TARGET_MODULE)
    ) < callbacks.index(
        ("platform.framework_opt.hcu_scheduler", scheduler_patch.TARGET_MODULE)
    )


def test_scheduler_adapter_rejects_an_unknown_stop_condition():
    class ChangedScheduler:
        def _mamba_block_aligned_split(
            self,
            request,
            num_new_tokens,
            num_new_local_computed_tokens=0,
            num_external_computed_tokens=0,
        ):
            return num_new_tokens

    module = ModuleType(scheduler_patch.TARGET_MODULE)
    module.Scheduler = ChangedScheduler
    with pytest.raises(PatchCompatibilityError, match="one resumed-block stop"):
        scheduler_patch.apply_to_module(module)
