# SPDX-License-Identifier: Apache-2.0
"""Contract tests for opt-in service modes, without model weights or device allocations."""
from types import SimpleNamespace as NS

import pytest
import torch
from vllm.config import CUDAGraphMode
from vllm.v1.kv_cache_layout import KVCacheLayout

from hcu_vllm_das.attention.qwen4_hisparse_eager import _requested, _validate
from hcu_vllm_das.attention.qwen4_hisparse_pd import receiver, transfer_views


def config(monkeypatch):
    for key in ('VERIFY', 'AUDIT', 'GRAPH', 'PAGE_APC', 'PD'):
        monkeypatch.delenv(f'DAS_QWEN4_HISPARSE_{key}', raising=False)
    text = NS(indexer_budget=2048, indexer_compress_ratio=4, indexer_head_dim=128,
              num_key_value_heads=2, num_attention_heads=16, head_dim=256)
    return NS(
        model_config=NS(hf_text_config=text, enforce_eager=True,
                        hf_config=NS(architectures=['Qwen4ExpForCausalLM'])),
        use_v2_model_runner=True, speculative_config=None,
        parallel_config=NS(tensor_parallel_size=1, data_parallel_size=2, pipeline_parallel_size=1,
                           prefill_context_parallel_size=1, decode_context_parallel_size=1,
                           enable_expert_parallel=True),
        scheduler_config=NS(disable_hybrid_kv_cache_manager=False, scheduler_reserve_full_isl=True),
        cache_config=NS(enable_prefix_caching=False, prefix_match_unit=None,
                        enable_mamba_shared_prefix_checkpoint=False, cache_dtype='fp8_e5m2',
                        get_resolved_kv_cache_layout=lambda: KVCacheLayout.BLNHC),
        compilation_config=NS(cudagraph_mode=CUDAGraphMode.NONE),
        kv_transfer_config=NS(kv_connector='HiSparseConnector', kv_role='kv_both',
                              kv_connector_extra_config={'host_pool_gib': 4}),
        attention_config=NS(hisparse_config=NS(eager_host_mirror=True)),
    )


def test_explicit_native_only(monkeypatch):
    cfg = config(monkeypatch)
    _validate(cfg)
    cfg.speculative_config = NS(method='mtp', num_speculative_tokens=1)
    with pytest.raises(ValueError):
        _validate(cfg)
    monkeypatch.setenv('DAS_QWEN4_HISPARSE_VERIFY', '1')
    for k in (1, 3):
        cfg.speculative_config.num_speculative_tokens = k
        _validate(cfg)
    cfg.speculative_config.num_speculative_tokens = 2
    with pytest.raises(ValueError):
        _validate(cfg)


@pytest.mark.parametrize('case', ['host', 'architecture', 'apc', 'wrong_graph', 'ep', 'tp',
                                  'heads', 'mirror', 'pool', 'layout', 'audit', 'prefix32'])
def test_guards(case, monkeypatch):
    cfg = config(monkeypatch)
    if case == 'host':
        cfg.kv_transfer_config.kv_role = 'kv_producer'
    if case == 'architecture':
        cfg.model_config.hf_config.architectures = ['Other']
    if case == 'apc':
        cfg.cache_config.enable_prefix_caching = True
    if case == 'wrong_graph':
        cfg.compilation_config.cudagraph_mode = CUDAGraphMode.FULL
    if case == 'ep':
        cfg.parallel_config.enable_expert_parallel = False
    if case == 'tp':
        cfg.parallel_config.tensor_parallel_size = 2
    if case == 'heads':
        cfg.model_config.hf_text_config.num_key_value_heads = 1
    if case == 'mirror':
        cfg.attention_config.hisparse_config.eager_host_mirror = False
    if case == 'pool':
        cfg.kv_transfer_config.kv_connector_extra_config['host_pool_gib'] = 9
    if case == 'layout':
        cfg.cache_config.get_resolved_kv_cache_layout = lambda: KVCacheLayout.BLHNC
    if case == 'audit':
        cfg.model_config.enforce_eager = False
        cfg.compilation_config.cudagraph_mode = CUDAGraphMode.FULL_DECODE_ONLY
        monkeypatch.setenv('DAS_QWEN4_HISPARSE_GRAPH', '1')
        _validate(cfg)
        monkeypatch.setenv('DAS_QWEN4_HISPARSE_AUDIT', '1')
    if case == 'prefix32':
        cfg.cache_config.enable_prefix_caching = True
        monkeypatch.setenv('DAS_QWEN4_HISPARSE_PAGE_APC', '1')
        _validate(cfg)
        cfg.cache_config.prefix_match_unit = 32
    with pytest.raises(ValueError):
        _validate(cfg)


def test_offload_receiver_opt_in(monkeypatch):
    cfg = config(monkeypatch)
    children = [vars(cfg.kv_transfer_config), dict(kv_connector='MooncakeConnector',
                kv_role='kv_consumer', kv_connector_extra_config={'mooncake_protocol': 'rdma'})]
    cfg.kv_transfer_config = NS(kv_connector='MultiConnector', kv_role='kv_both',
                                kv_connector_extra_config={'connectors': children})
    assert not _requested(cfg)
    monkeypatch.setenv('DAS_QWEN4_HISPARSE_PD', 'decode')
    assert receiver(cfg.kv_transfer_config) and _requested(cfg)
    children[1]['kv_connector_extra_config']['mooncake_protocol'] = 'hip'
    with pytest.raises(ValueError):
        _requested(cfg)


def test_transfer_spans_keep_page_padding_and_offset():
    backing = torch.arange(128, dtype=torch.uint8)
    tensor = NS(layers=['a', 'b'], offset=2, block_stride=32, layer_stride=12, size=128,
                host_resident=True)
    config = NS(transfer_group_index_by_layer=dict(a=0, b=0), kv_cache_tensors=[tensor],
                num_blocks_of=lambda t: 4, transfer_groups=[tensor])
    caches = dict(a=backing[2:], b=backing[14:])
    specs = {n: NS(page_size_bytes=10, block_size=1) for n in caches}
    views = transfer_views(config, caches, specs, True)
    for i, v in enumerate(views.values()):
        assert v.data_ptr() == backing.data_ptr() + 2 + 12 * i
        assert v.stride(0) == 32 and v[0].numel() == 10
        torch.testing.assert_close(v[3].flatten(), backing[98+12*i:108+12*i])
    with pytest.raises(ValueError):
        transfer_views(config, caches, specs, False)
    tensor.offset = 13
    with pytest.raises(ValueError):
        transfer_views(config, caches, specs, True)


def test_host_layer_major_spans():
    raw = torch.arange(256, dtype=torch.uint8)
    tensor = NS(layers=['a', 'b'], offset=0, block_stride=32, layer_stride=128,
                size=256, host_resident=True)
    cfg = NS(transfer_group_index_by_layer=dict(a=0, b=0), kv_cache_tensors=[tensor],
             num_blocks_of=lambda t: 4, transfer_groups=[tensor])
    caches = dict(a=raw[:128], b=raw[128:])
    specs = {n: NS(page_size_bytes=32, block_size=1) for n in caches}
    views = transfer_views(cfg, caches, specs, True)
    for name, view in views.items():
        torch.testing.assert_close(view.flatten(), caches[name])
    with pytest.raises(ValueError):
        transfer_views(cfg, dict(a=raw, b=raw), specs, True)


def test_exact_pinned_subrange():
    backing = torch.arange(288, dtype=torch.int32).to(torch.uint8)
    registered = backing[17:273]
    tensor = NS(layers=['a', 'b'], offset=0, block_stride=32, layer_stride=128,
                size=256, host_resident=True)
    cfg = NS(transfer_group_index_by_layer=dict(a=0, b=0), kv_cache_tensors=[tensor],
             num_blocks_of=lambda t: 4, transfer_groups=[tensor])
    caches = dict(a=registered[:128], b=registered[128:])
    specs = {n: NS(page_size_bytes=32, block_size=1) for n in caches}
    views = transfer_views(cfg, caches, specs, True, registered)
    for name, view in views.items():
        assert view.untyped_storage().data_ptr() == registered.data_ptr()
        assert view.untyped_storage().nbytes() == 256
        torch.testing.assert_close(view.flatten(), caches[name])
    with pytest.raises(ValueError):
        transfer_views(cfg, caches, specs, True, backing[:256])


def test_partial_prefix_requires_explicit_checkpoint_pair(monkeypatch):
    cfg = config(monkeypatch)
    cfg.cache_config.enable_prefix_caching = True
    cfg.cache_config.prefix_match_unit = 32
    monkeypatch.setenv('DAS_QWEN4_HISPARSE_PARTIAL_APC', '1')
    with pytest.raises(ValueError):
        _validate(cfg)
    monkeypatch.setenv('DAS_QWEN4_HISPARSE_PAGE_APC', '1')
    with pytest.raises(ValueError):
        _validate(cfg)
    cfg.cache_config.enable_mamba_shared_prefix_checkpoint = True
    _validate(cfg)
    cfg.speculative_config = NS(method='mtp', num_speculative_tokens=1)
    with pytest.raises(ValueError):
        _validate(cfg)


def test_deterministic_selector_requires_unique_provider(monkeypatch):
    from hcu_vllm_das.attention.qwen4_qsa import _load_vendor_qsa
    from flash_attn import qsa_paged_select_tokens_func

    monkeypatch.setenv('DAS_QWEN4_DETERMINISTIC_SELECTOR', '1')
    monkeypatch.delenv('VLLM_HCU_FAST_QSA_SELECT', raising=False)
    monkeypatch.delenv('DAS_QWEN4_SELECTOR_AB_LIBRARY', raising=False)
    try:
        _load_vendor_qsa.cache_clear()
        with pytest.raises(ValueError, match='single FlashAttention'):
            _load_vendor_qsa()
        monkeypatch.setenv('VLLM_HCU_FAST_QSA_SELECT', '0')
        select, _ = _load_vendor_qsa()
        assert select.func is qsa_paged_select_tokens_func and select.keywords == {'deterministic': True}
        _load_vendor_qsa.cache_clear()
        monkeypatch.setenv('DAS_QWEN4_SELECTOR_AB_LIBRARY', '/not/loaded.so')
        with pytest.raises(ValueError, match='single FlashAttention'):
            _load_vendor_qsa()
    finally:
        _load_vendor_qsa.cache_clear()
