# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""The default producer must retain both delayer and checkpoint behavior."""

from __future__ import annotations

import json
from types import MethodType, SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_hcu.v1 import prefill_delayer as pd
from vllm_hcu.v1.mamba_checkpoint import TARGETS_ATTRIBUTE

pytest_plugins = ("tests.fixtures.mamba_checkpoint",)


@pytest.fixture
def checkpoint_scheduler(tmp_path, mamba_checkpoint_contract, async_step):
    from vllm.config import CacheConfig, ModelConfig, SchedulerConfig, VllmConfig
    from vllm.sampling_params import SamplingParams
    from vllm.utils.hashing import sha256
    from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
    from vllm.v1.core.sched.async_scheduler import AsyncScheduler
    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.core.single_type_kv_cache_manager import register_all_kvcache_specs
    from vllm.v1.kv_cache_interface import (
        FullAttentionSpec,
        KVCacheConfig,
        KVCacheGroupSpec,
        MambaSpec,
    )
    from vllm.v1.request import Request, RequestStatus

    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text(json.dumps({
        "model_type": "llama", "architectures": ["LlamaForCausalLM"],
        "vocab_size": 256, "hidden_size": 16, "intermediate_size": 32,
        "num_hidden_layers": 1, "num_attention_heads": 1,
        "num_key_value_heads": 1, "max_position_embeddings": 512,
    }))
    cache = CacheConfig(block_size=64, enable_prefix_caching=True,
                        mamba_block_size=64, mamba_cache_mode="align")
    config = VllmConfig(
        model_config=ModelConfig(model=str(model), skip_tokenizer_init=True,
                                 dtype="float16", max_model_len=512),
        scheduler_config=SchedulerConfig(
            max_model_len=512, is_encoder_decoder=False,
            max_num_batched_tokens=64, max_num_seqs=8,
            enable_chunked_prefill=True, watermark=0.0,
        ),
        cache_config=cache,
    )
    cache.num_gpu_blocks = 128
    kv = KVCacheConfig(num_blocks=128, kv_cache_tensors=[], kv_cache_groups=[
        KVCacheGroupSpec(["attention"], FullAttentionSpec(
            block_size=16, num_kv_heads=1, head_size=16, dtype=torch.float16,
        )),
        KVCacheGroupSpec(["gdn"], MambaSpec(
            block_size=64, shapes=((1, 1),), dtypes=(torch.float32,),
            mamba_cache_mode="align", num_speculative_blocks=3,
            num_prefill_checkpoint_blocks=1, prefill_checkpoint_alignment=16,
        )),
    ])
    init_none_hash(sha256)
    register_all_kvcache_specs(config)
    scheduler_type = AsyncScheduler if async_step else Scheduler
    scheduler = scheduler_type(config, kv, Mock(), block_size=64,
                               hash_block_size=16, log_stats=False)
    request = Request(
        "tail", list(range(150)), SamplingParams(max_tokens=2), None,
        block_hasher=get_request_block_hasher(16, sha256),
    )
    manager = scheduler.kv_cache_manager
    assert manager.allocate_slots(request, 128) is not None
    request.num_computed_tokens = 128
    # Simulate completion of the warm chunk, including native state pruning.
    manager.remove_skipped_blocks(request.request_id, 128)
    request.status = RequestStatus.RUNNING
    request.is_prefill_chunk = True
    scheduler.requests[request.request_id] = request
    scheduler.running.append(request)
    return scheduler, request


@pytest.mark.parametrize("async_step", [False, True])
@pytest.mark.parametrize("hcu_scheduler", [False, True])
def test_delayer_defers_without_allocation_then_exports_short_tail(
    checkpoint_scheduler, async_step, hcu_scheduler, monkeypatch,
):
    from vllm.v1.core.sched import scheduler as scheduler_module
    from vllm.v1.engine.core import EngineCore
    from vllm.v1.request import RequestStatus

    from vllm_hcu.patch.platform.framework_opt import (
        patch_mamba_checkpoint_scheduler,
        patch_scheduler,
    )

    scheduler, request = checkpoint_scheduler
    if hcu_scheduler:
        # Production dispatch installs this adapter after checkpoint hooks.
        patch_scheduler.apply_to_module(scheduler_module)
    engine = SimpleNamespace(
        scheduler=scheduler, dp_group=None, dp_rank=0, dp_size=2,
        execute_dummy_batch=Mock(), _has_global_unfinished_reqs=Mock(),
    )
    engine.step_fn = MethodType(
        EngineCore.step_with_batch_queue if async_step else EngineCore.step,
        engine,
    )
    peer_ready = [False]
    votes = []

    def gather(controller, phase, value, elapsed_us=0):
        votes.append((phase, value))
        peer_value = int(peer_ready[0]) if phase == 0 else 0
        return [[controller.epoch, phase, value, 0, controller.max_wait_us],
                [controller.epoch, phase, peer_value, 0, controller.max_wait_us]]

    monkeypatch.setattr(pd.PrefillDelayer, "_gather", gather)
    manager = scheduler.kv_cache_manager
    before = manager.get_block_ids(request.request_id)
    free = manager.block_pool.get_num_free_blocks()
    mamba = manager.coordinator.single_type_managers[1]
    pd.install(engine, 50)
    pd.install(engine, 50)  # Both adapters remain idempotent when combined.
    assert patch_mamba_checkpoint_scheduler.apply() is False
    controller = getattr(engine, pd._ATTR)

    controller.begin()
    try:
        output = scheduler.schedule()
        assert controller.finalized and controller.event["reason"] == "wait"
    finally:
        controller.end()
    assert votes == [(0, 1), (1, 0)]
    assert output.total_num_scheduled_tokens == 0
    assert getattr(output, TARGETS_ATTRIBUTE) == {}
    assert not output.preempted_req_ids
    assert request.status == RequestStatus.RUNNING
    assert request.num_computed_tokens == 128 and request.num_preemptions == 0
    assert manager.get_block_ids(request.request_id) == before
    assert manager.block_pool.get_num_free_blocks() == free
    assert not mamba._hcu_checkpoint_targets

    peer_ready[0] = True
    controller.begin()
    try:
        output = scheduler.schedule()
        assert controller.finalized and controller.event["reason"] == "all_ready"
    finally:
        controller.end()
    assert votes == [(0, 1), (1, 0), (0, 1), (1, 22)]
    assert output.num_scheduled_tokens == {"tail": 22}
    assert request.num_computed_tokens == 150 and request.num_preemptions == 0
    block, start, end, position = mamba._hcu_checkpoint_targets["tail"]
    assert (start, end, position) == (128, 150, 144)
    assert block not in mamba.req_to_blocks["tail"]
    assert getattr(output, TARGETS_ATTRIBUTE) == {
        "gdn": {"tail": (block.block_id, 128, 150, 144)},
    }
