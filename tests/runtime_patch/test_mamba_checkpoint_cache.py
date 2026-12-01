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
from vllm.v1.core.kv_cache_utils import (
    get_group_id,
    get_request_block_hasher,
    init_none_hash,
)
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


def _manager(speculative=0, checkpoints=1, mamba_groups=1, use_eagle=False):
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
        use_eagle=use_eagle,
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
        (128, 150, 144, 16, True),
        (0, 63, 48, 16, True),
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


@pytest.mark.parametrize("speculative", [0, 3])
@pytest.mark.parametrize("source", ["running", "local", "external"])
@pytest.mark.parametrize("use_eagle", [False, True])
def test_short_tail_uses_independent_slots_and_can_be_reused(
    speculative, source, use_eagle
):
    """A tail inside the last block must preserve both input and final state."""
    import pickle

    from vllm_hcu.v1.mamba_checkpoint import (
        TARGETS_ATTRIBUTE,
        collect_checkpoint_targets,
    )

    manager = _manager(speculative=speculative, mamba_groups=2, use_eagle=use_eagle)
    # With Eagle the retained state is one hash unit further behind the end.
    end = 166 if use_eagle else 150
    request = _request("tail", list(range(end)))
    computed, hit, _ = manager.get_computed_blocks(request)
    if source in ("running", "local"):
        warm_end = 160 if use_eagle and source == "local" else 128
        owner = (
            request if source == "running" else _request("owner", list(range(warm_end)))
        )
        assert manager.allocate_slots(owner, warm_end) is not None
        if source == "local":
            manager.free(owner)
            manager.new_step_starts()
            computed, hit, _ = manager.get_computed_blocks(request)
            assert hit == 128
        else:
            request.num_computed_tokens = 128
            manager.new_step_starts()
    manager.take_boundary_state_offloads()
    before_tables = [
        list(m.req_to_blocks[request.request_id])
        for m in manager.coordinator.single_type_managers[1:]
    ]
    assert (
        manager.allocate_slots(
            request,
            end - 128,
            hit,
            computed,
            num_external_computed_tokens=128 if source == "external" else 0,
        )
        is not None
    )
    managers = manager.coordinator.single_type_managers
    output = SimpleNamespace(num_scheduled_tokens={"tail": end - 128})
    collect_checkpoint_targets(output, manager.kv_cache_config, managers)
    payload = getattr(pickle.loads(pickle.dumps(output)), TARGETS_ATTRIBUTE)
    offloads = manager.take_boundary_state_offloads()["tail"]
    saved = []
    for i, mamba in enumerate(managers[1:], 1):
        block, start, end, position = mamba._hcu_checkpoint_targets["tail"]
        assert (start, end, position) == (128, request.num_tokens, 144)
        assert block not in mamba.req_to_blocks["tail"]
        assert block not in before_tables[i - 1]
        assert block.ref_cnt == 1
        assert block.block_hash_num_tokens == 144
        assert (i, block.block_id, 144) in offloads
        assert payload[f"layer{i}"]["tail"] == (
            block.block_id,
            128,
            request.num_tokens,
            144,
        )
        saved.append(block)
    # A checkpoint announced before its forward is not safe for a same-step hit.
    sibling = _request("sibling", list(range(192)))
    blocks, tokens, _ = manager.get_computed_blocks(sibling)
    if tokens == 144:
        assert manager.allocate_slots(sibling, 192 - tokens, tokens, blocks) is None
    manager.free(sibling)
    manager.free(request)
    manager.new_step_starts()
    blocks, tokens, _ = manager.get_computed_blocks(sibling)
    assert tokens == 144
    for group, block in enumerate(saved, 1):
        assert block.ref_cnt == 0
        assert blocks.blocks[group][-1] is block
        assert "tail" not in managers[group]._hcu_checkpoint_targets
        assert "tail" not in managers[group]._hcu_checkpoint_blocks
    # Replaying from the saved state must CoW rather than mutate shared state.
    assert manager.allocate_slots(sibling, 192 - tokens, tokens, blocks) is not None
    for block in saved:
        assert block.block_hash_num_tokens == 144
    manager.free(sibling)
    _, retained = manager.take_kv_cache_block_copies()
    manager.block_pool.free_blocks(retained)
    assert manager.block_pool.get_num_free_blocks() == 127


def test_short_tail_capacity_failure_and_probe_do_not_leak_slots():
    manager = _manager(speculative=3, mamba_groups=2)
    request = _request("capacity", list(range(150)))
    assert manager.allocate_slots(request, 128) is not None
    request.num_computed_tokens = 128
    manager.new_step_starts()
    pool = manager.block_pool
    # Leave enough for attention alone, but not two independent state exports.
    held = pool.get_new_blocks(pool.get_num_free_blocks() - 2)
    before = pool.get_num_free_blocks()
    assert manager.allocate_slots(request, 22) is None
    assert pool.get_num_free_blocks() >= before
    assert all(
        not m._hcu_checkpoint_blocks
        for m in manager.coordinator.single_type_managers[1:]
    )
    pool.free_blocks(held)
    assert manager.allocate_slots(request, 22, delay_cache_blocks=True) is not None
    for mamba in manager.coordinator.single_type_managers[1:]:
        target = mamba._hcu_checkpoint_targets[request.request_id]
        mamba.get_num_blocks_to_allocate(
            request.request_id, 300, [], 128, 128, 300, apply_admission_cap=True
        )
        assert mamba._hcu_checkpoint_targets[request.request_id] == target
    # Cancellation before publication also returns every un-hashed slot.
    manager.free(request)
    assert pool.get_num_free_blocks() == 127


def test_first_block_checkpoint_survives_decode_and_cancellation():
    manager = _manager(speculative=3)
    request = _request("short", list(range(63)))
    assert manager.allocate_slots(request, 63) is not None
    mamba = manager.coordinator.single_type_managers[1]
    block, start, end, position = mamba._hcu_checkpoint_targets["short"]
    assert (start, end, position) == (0, 63, 48)
    assert block not in mamba.req_to_blocks["short"]
    manager.new_step_starts()
    request.num_computed_tokens = 63
    request.append_output_token_ids(700)
    assert manager.allocate_slots(request, 1) is not None
    assert "short" not in mamba._hcu_checkpoint_targets
    assert block.block_hash_num_tokens == 48
    manager.free(request)
    assert block.ref_cnt == 0
    assert manager.block_pool.get_num_free_blocks() == 127


def test_mooncake_store_pins_independent_checkpoint_until_all_workers_finish():
    from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.store.data import (
        MooncakeStoreConnectorMetadata,
        MooncakeStoreWorkerMetadata,
    )
    from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.store.scheduler import (
        MooncakeStoreScheduler,
    )

    manager = _manager()
    request = _request("store-tail", list(range(63)))
    assert manager.allocate_slots(request, 63) is not None
    block = manager.coordinator.single_type_managers[1]._hcu_checkpoint_targets[
        request.request_id
    ][0]
    tables = manager.get_block_ids(request.request_id)
    assert block.block_id not in tables[1]
    store = object.__new__(MooncakeStoreScheduler)
    store._request_trackers = {
        request.request_id: SimpleNamespace(
            prefill_end_tokens=63,
            allocated_block_ids=tables,
        )
    }
    store._unfinished_requests = {request.request_id: (request, tables)}
    store._boundary_state_group_ids = frozenset({1})
    store._gpu_block_pool = manager.block_pool
    store._num_workers = 2
    store._next_store_job_id = 0
    store._pinned_saves = {}
    meta = MooncakeStoreConnectorMetadata({request.request_id}, set())
    store._handle_boundary_state_offloads(manager.take_boundary_state_offloads(), meta)
    assert meta.requests[0].boundary_state_offloads == [(1, block.block_id, 48)]
    store._reference_save_blocks(meta)
    assert block.ref_cnt == 2
    manager.free(request)
    assert block.ref_cnt == 1
    job = meta.requests[0].store_job_id
    completion = SimpleNamespace(
        kv_connector_worker_meta=MooncakeStoreWorkerMetadata({job: 1})
    )
    store.update_connector_output(completion)
    assert block.ref_cnt == 1
    store.update_connector_output(completion)
    assert block.ref_cnt == 0
    assert manager.block_pool.get_num_free_blocks() == 127


@pytest.mark.parametrize(
    ("start", "budget", "capable", "expected"),
    [
        (54400, 5599, True, 5599),
        (54400, 4641, True, 3200),
        (57600, 2399, True, 2399),
        (59904, 95, True, 95),
        (57600, 2399, False, 2304),
    ],
)
def test_original_60k_tail_scheduling(start, budget, capable, expected):
    scheduler = SimpleNamespace(
        cache_config=SimpleNamespace(block_size=3200),
        hash_block_size=64,
        mamba_has_prefill_checkpoint_blocks=capable,
        mamba_prefill_checkpoint_alignment=64 if capable else None,
        use_eagle_block_drop=True,
        mamba_partial_cache_hit=True,
        mamba_fine_grained_prefix_cache=False,
        max_num_scheduled_tokens=10240,
        scheduler_config=SimpleNamespace(long_prefill_token_threshold=0),
    )
    request = SimpleNamespace(
        request_id="60k",
        num_computed_tokens=start,
        num_prompt_tokens=59999,
        num_tokens=59999,
        shared_prefix_boundary=0,
    )
    assert Scheduler._mamba_block_aligned_split(scheduler, request, budget) == expected


def test_repeated_warmup_never_relabels_checkpoint_as_another_boundary():
    """Track physical state positions through the full 60k APC warmup flow."""
    config = KVCacheConfig(
        num_blocks=4096,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroupSpec(["attention"], FullAttentionSpec(
                block_size=64, num_kv_heads=1, head_size=1, dtype=torch.float32,
            )),
            KVCacheGroupSpec(["gdn"], MambaSpec(
                block_size=3200, shapes=((1, 1),), dtypes=(torch.float32,),
                mamba_cache_mode="align", num_speculative_blocks=3,
                num_prefill_checkpoint_blocks=1, prefill_checkpoint_alignment=64,
            )),
        ],
    )
    manager = KVCacheManager(
        config, max_model_len=65536, scheduler_block_size=3200,
        hash_block_size=64, use_eagle=True,
        enable_mamba_fine_grained_prefix_cache=True,
    )
    mamba = manager.coordinator.single_type_managers[1]
    scheduler = SimpleNamespace(
        cache_config=SimpleNamespace(block_size=3200), hash_block_size=64,
        mamba_has_prefill_checkpoint_blocks=True,
        mamba_prefill_checkpoint_alignment=64, use_eagle_block_drop=True,
        mamba_partial_cache_hit=True, mamba_fine_grained_prefix_cache=True,
        max_num_scheduled_tokens=10240,
        scheduler_config=SimpleNamespace(long_prefill_token_threshold=0),
    )
    states = {}
    writes = []
    warm = list(range(54400)) + list(range(100000, 100129))
    target = list(range(59999))
    for i, tokens in enumerate([warm] * 4 + [target] * 2):
        request = Request(
            request_id=f"warmup-{i}", prompt_token_ids=tokens,
            sampling_params=SamplingParams(max_tokens=1), pooling_params=None,
            block_hasher=get_request_block_hasher(64, sha256),
        )
        computed, hit, _ = manager.get_computed_blocks(request)
        if hit:
            source = computed.blocks[1][-1]
            assert states.get(source.block_id) == hit, (
                i, hit, source.block_id, source.block_hash_num_tokens, writes,
            )
        while request.num_computed_tokens + hit < request.num_prompt_tokens:
            start = request.num_computed_tokens + hit
            count = Scheduler._mamba_block_aligned_split(
                scheduler, request, min(10240, request.num_prompt_tokens - start), hit,
            )
            assert count > 0
            assert manager.allocate_slots(request, count, hit, computed) is not None
            copies, retained = manager.take_kv_cache_block_copies()
            for copy in copies:
                if copy.src_block_id in states:
                    states[copy.dst_block_id] = states[copy.src_block_id]
            manager.block_pool.free_blocks(retained)
            end = start + count
            # Simulate the real writer's final state and exported snapshot.
            table = mamba.req_to_blocks[request.request_id]
            states[table[(end - 1) // 3200].block_id] = end
            writes.append((i, start, end, table[(end - 1) // 3200].block_id,
                           dict(mamba._checkpoint_positions),
                           dict(mamba._checkpoint_indices)))
            target_slot = mamba._hcu_checkpoint_targets.get(request.request_id)
            if target_slot is not None:
                states[target_slot[0].block_id] = target_slot[3]
            elif mamba._checkpoint_positions.get(request.request_id, 0):
                states[table[mamba._checkpoint_indices[request.request_id]].block_id] = (
                    mamba._checkpoint_positions[request.request_id]
                )
            request.num_computed_tokens = end
            computed, hit = manager.empty_kv_cache_blocks, 0
            manager.new_step_starts()
        manager.free(request)
        for block in manager.block_pool.blocks:
            if (block.block_hash is not None
                    and get_group_id(block.block_hash) == 1):
                assert block.block_hash_num_tokens == states[block.block_id]
