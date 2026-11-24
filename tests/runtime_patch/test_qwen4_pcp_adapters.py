# SPDX-License-Identifier: Apache-2.0
"""Qwen4 PCP admission and construction must not alter native TP state."""

from types import ModuleType, SimpleNamespace

import pytest

from vllm_hcu.patch.worker.core_fix import patch_qwen4_exp_pcp, patch_qwen4_gdn_pcp
from vllm_hcu.patch.platform.framework_opt import patch_qwen4_pcp_kv_cache


def config(size=4, mode="replicated"):
    return SimpleNamespace(
        model_config=SimpleNamespace(architectures=["Qwen4ExpForCausalLM"]),
        parallel_config=SimpleNamespace(prefill_context_parallel_size=size,
                                        tensor_parallel_size=1),
        additional_config={"qwen4_pcp_gdn_mode": mode},
    )


def test_qsa_full_cache_construction_keeps_shared_parallel_config():
    seen = []

    class Backend:
        @classmethod
        def supports_pcp(cls):
            return False

    class QSA:
        def __init__(self, *, vllm_config, **kwargs):
            seen.append(vllm_config)
            self.attn_backend = Backend
            self.impl = SimpleNamespace(supports_pcp=False)

    module = ModuleType(patch_qwen4_exp_pcp.TARGET_MODULE)
    module.Qwen4ExpQSAAttention = QSA
    assert patch_qwen4_exp_pcp.apply_to_module(module)
    assert not patch_qwen4_exp_pcp.apply_to_module(module)
    cfg = config()
    layer = QSA(vllm_config=cfg)
    assert seen[0] is not cfg
    assert seen[0].parallel_config.prefill_context_parallel_size == 1
    assert cfg.parallel_config.prefill_context_parallel_size == 4
    assert cfg.parallel_config.tensor_parallel_size == 1
    assert layer.attn_backend.supports_pcp()
    assert layer.impl.supports_pcp
    assert not Backend.supports_pcp()


def test_gdn_constructor_selects_only_qwen4_head_mode(monkeypatch):
    from vllm import distributed
    from vllm_hcu.model_executor.layers import qwen4_gdn_cp

    constructions = []
    monkeypatch.setattr(distributed, "get_pcp_group",
                        lambda: SimpleNamespace(world_size=4, rank_in_group=2))
    monkeypatch.setattr(qwen4_gdn_cp, "Qwen4HeadMergedLinear",
                        lambda *args, **kwargs: (args, kwargs))
    monkeypatch.setattr(qwen4_gdn_cp, "finish_head_construction",
                        lambda layer, module, size, rank: constructions.append((size, rank)))

    class GDN:
        def __init__(self, config, vllm_config, prefix=""):
            self.gqa_interleaved_layout = False
            self.disable_tp_for_ba_proj = False
            self.qkvz = self.create_qkvz_proj(8, 16, 48, None, prefix)
            self.ba = self.create_ba_proj(8, 48, None, prefix)

        def create_qkvz_proj(self, hidden_size, key_dim, value_dim, quant_config, prefix):
            return "native qkvz"

        def create_ba_proj(self, hidden_size, num_v_heads, quant_config, prefix):
            return "native ba"

    module = ModuleType(patch_qwen4_gdn_pcp.TARGET_MODULE)
    module.QwenGatedDeltaNetAttention = GDN
    assert patch_qwen4_gdn_pcp.apply_to_module(module)
    assert not patch_qwen4_gdn_pcp.apply_to_module(module)
    native = GDN(None, config())
    assert native.qkvz == "native qkvz" and not constructions
    cfg = config(mode="head")
    split = GDN(None, cfg)
    assert split.qkvz[0][1] == [16, 16, 48, 48]
    assert split.ba[0][1] == [48, 48]
    assert split.qkvz[1]["head_rank"] == 2
    assert constructions == [(4, 2)]
    assert cfg.parallel_config.tensor_parallel_size == 1


@pytest.mark.parametrize("physical_width", [1, 4])
def test_cache_coordinator_accepts_logical_or_physical_width(physical_width):
    class Coordinator:
        def __init__(self, kv_cache_config, pcp_world_size=1, dcp_world_size=1):
            self.width = pcp_world_size

    module = ModuleType(patch_qwen4_pcp_kv_cache.TARGET_MODULE)
    module.HybridKVCacheCoordinator = Coordinator
    assert patch_qwen4_pcp_kv_cache.apply_to_module(module)
    cache = SimpleNamespace()
    patch_qwen4_pcp_kv_cache.mark_qwen4_cache_ownership(cache, config())
    assert Coordinator(cache, physical_width).width == 1
    with pytest.raises(ValueError, match="width mismatch"):
        Coordinator(cache, 2)
    with pytest.raises(ValueError, match="DCP1"):
        Coordinator(cache, physical_width, 2)


@pytest.mark.parametrize("size", [2, 4, 8])
def test_qwen4_hybrid_admission_bypasses_gqa_mla_restrictions(size):
    from tests.runtime_patch.test_glm52_pcp_config import _make_pcp_config
    from vllm_hcu.patch.platform.core_fix.patch_vllm_config import _validate_hcu_pcp_scope

    cfg = _make_pcp_config(
        architecture="Qwen4ExpForConditionalGeneration", use_mla=False,
        hybrid=True, multimodal=True, tp=1, pcp=size,
    )
    cfg.model_config.multimodal_config = SimpleNamespace(language_model_only=True)
    cfg.model_config.hf_text_config = SimpleNamespace(
        indexer_n_heads=4, linear_num_key_heads=16, linear_num_value_heads=48,
    )
    cfg.additional_config["qwen4_pcp_gdn_mode"] = "head"
    assert _validate_hcu_pcp_scope(cfg)
    assert cfg.parallel_config.tensor_parallel_size == 1
    cfg.model_config.multimodal_config.language_model_only = False
    with pytest.raises(ValueError, match="language-model-only"):
        _validate_hcu_pcp_scope(cfg)
