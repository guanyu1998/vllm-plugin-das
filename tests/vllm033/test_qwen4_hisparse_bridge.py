# SPDX-License-Identifier: Apache-2.0
"""Contract tests for opt-in service modes, without model weights or device allocations."""
from types import SimpleNamespace as NS

import pytest
from vllm.config import CUDAGraphMode
from vllm.v1.kv_cache_layout import KVCacheLayout

from hcu_vllm_das.attention.qwen4_hisparse_eager import _requested, _validate


def config(monkeypatch):
    for key in ('VERIFY', 'AUDIT', 'GRAPH', 'PAGE_APC'):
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
