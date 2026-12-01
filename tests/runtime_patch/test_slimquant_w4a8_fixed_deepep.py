# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""SlimQuant W4A8 on fixed deepep_high_throughput / deepep_low_latency (Qwen4Exp)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from vllm_hcu.model_executor.layers.fused_moe import config_runtime, deepep_runtime
from vllm_hcu.model_executor.layers.fused_moe.experts import (
    dpsk_v4_deep_gemm_moe as deepgemm_module,
)
from vllm_hcu.model_executor.layers.quantization import (
    compressed_tensors_moe_runtime,
    slimquant_w4a8,
)

_QWEN = "Qwen4ExpForConditionalGeneration"


class _ParallelConfig(SimpleNamespace):
    # Use the plugin property and upstream backend selectors together. A
    # backend string alone must not advertise an internal dispatch kernel.
    use_all2all_kernels = property(config_runtime.use_all2all_kernels)

    @property
    def use_deepep_auto_kernels(self):
        return self._force_auto_kernels or config_runtime.use_deepep_auto_kernels(self)

    @property
    def use_deepep_ht_kernels(self):
        from vllm.model_executor.layers.fused_moe.config import FusedMoEParallelConfig

        return FusedMoEParallelConfig.use_deepep_ht_kernels.fget(self)

    @property
    def use_deepep_ll_kernels(self):
        from vllm.model_executor.layers.fused_moe.config import FusedMoEParallelConfig

        return FusedMoEParallelConfig.use_deepep_ll_kernels.fget(self)


def _moe(
    backend: str,
    architecture: str = _QWEN,
    *,
    dp_size: int = 4,
    pcp_size: int = 1,
    use_ep: bool = True,
    activation: str = "silu",
    moe_backend: str = "deep_gemm",
    enable_eplb: bool = False,
    auto_kernels: bool = False,
    **extra: object,
) -> SimpleNamespace:
    return SimpleNamespace(
        activation=SimpleNamespace(value=activation),
        moe_backend=moe_backend,
        moe_parallel_config=_ParallelConfig(
            dp_size=dp_size,
            pcp_size=pcp_size,
            is_sequence_parallel=False,
            use_ep=use_ep,
            all2all_backend=backend,
            enable_eplb=enable_eplb,
            _force_auto_kernels=auto_kernels,
        ),
        _hcu_vllm_config=SimpleNamespace(
            model_config=SimpleNamespace(architectures=[architecture])
        ),
        **extra,
    )


@pytest.fixture
def hcu_runtime(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        deepep_runtime, "current_platform", SimpleNamespace(is_rocm=lambda: True)
    )
    monkeypatch.setattr(
        deepep_runtime, "_require_slimquant_w4a8_hipc_runtime", lambda: None
    )


@pytest.mark.hcu
@pytest.mark.parametrize(
    ("backend", "expected"),
    [("deepep_high_throughput", False), ("deepep_low_latency", True)],
)
@pytest.mark.parametrize(
    "architecture",
    ["Qwen4ExpForCausalLM", "Qwen4ExpForConditionalGeneration", "Qwen4ExpMTP"],
)
def test_fixed_deepep_role_for_qwen4exp(
    hcu_runtime: None, backend: str, expected: bool, architecture: str
) -> None:
    moe = _moe(backend, architecture)

    assert deepep_runtime.slimquant_w4a8_fixed_deepep_use_low_latency(moe) is expected
    # A supported fixed layout is not a deepep_auto route.
    assert deepep_runtime.slimquant_w4a8_uses_deepep_auto(moe) is False


@pytest.mark.hcu
@pytest.mark.parametrize("pcp_size", [4, 8])
@pytest.mark.parametrize("architecture", [_QWEN, "Qwen4ExpMTP"])
@pytest.mark.parametrize("persisted_architecture", [False, True])
def test_fixed_ht_pcp_without_dp_selects_main_and_draft_models(
    monkeypatch, hcu_runtime, pcp_size, architecture, persisted_architecture
):
    import vllm.config

    monkeypatch.setattr(vllm.config, "get_current_vllm_config_or_none", lambda: None)
    moe = _moe(
        "deepep_high_throughput", architecture, dp_size=1, pcp_size=pcp_size
    )
    if persisted_architecture:
        del moe._hcu_vllm_config
        moe._hcu_model_architectures = (architecture,)

    assert moe.moe_parallel_config.use_deepep_ht_kernels
    assert not moe.moe_parallel_config.use_deepep_ll_kernels
    assert deepep_runtime.slimquant_w4a8_fixed_deepep_use_low_latency(moe) is False
    assert deepep_runtime.slimquant_w4a8_uses_deepep_auto(moe) is False


@pytest.mark.hcu
@pytest.mark.parametrize("pcp_size", [4, 8])
@pytest.mark.parametrize(
    ("backend", "use_ep"),
    [("deepep_low_latency", True), ("deepep_high_throughput", False)],
)
def test_fixed_deepep_pcp_without_dp_rejects_ll_and_missing_ep(
    hcu_runtime, pcp_size, backend, use_ep
):
    with pytest.raises(ValueError, match="requires dp_size > 1"):
        deepep_runtime.slimquant_w4a8_fixed_deepep_use_low_latency(
            _moe(backend, dp_size=1, pcp_size=pcp_size, use_ep=use_ep)
        )


@pytest.mark.hcu
@pytest.mark.parametrize(
    ("backend", "architecture"),
    [
        ("deepep_auto", _QWEN),
        ("allgather_reducescatter", _QWEN),
        ("deepep_high_throughput", "DeepseekV4ForCausalLM"),
        ("deepep_low_latency", "GlmMoeDsaForCausalLM"),
    ],
)
def test_fixed_deepep_role_is_none_outside_supported_combinations(
    hcu_runtime: None, backend: str, architecture: str
) -> None:
    moe = _moe(backend, architecture, auto_kernels=backend == "deepep_auto")

    assert deepep_runtime.slimquant_w4a8_fixed_deepep_use_low_latency(moe) is None


@pytest.mark.hcu
@pytest.mark.parametrize("backend", ["deepep_high_throughput", "deepep_low_latency"])
@pytest.mark.parametrize("architecture", ["DeepseekV4ForCausalLM", "UnknownModel"])
def test_fixed_deepep_still_rejected_for_other_architectures(
    hcu_runtime: None, backend: str, architecture: str
) -> None:
    with pytest.raises(ValueError, match="requires all2all_backend='deepep_auto'"):
        deepep_runtime.slimquant_w4a8_uses_deepep_auto(_moe(backend, architecture))


@pytest.mark.hcu
@pytest.mark.parametrize("backend", ["deepep_high_throughput", "deepep_low_latency"])
@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"dp_size": 1}, "requires dp_size > 1 with expert parallelism"),
        ({"use_ep": False}, "requires dp_size > 1 with expert parallelism"),
        ({"enable_eplb": True}, "does not support EPLB"),
        ({"auto_kernels": True}, "incompatible use_deepep_auto_kernels"),
        ({"moe_backend": "aiter"}, "requires moe_backend='auto' or 'deep_gemm'"),
        ({"activation": "situ"}, "supports only SiLU activation"),
    ],
)
def test_fixed_deepep_invalid_qwen4exp_config_fails_closed(
    hcu_runtime: None, backend: str, kwargs: dict[str, object], match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        deepep_runtime.slimquant_w4a8_fixed_deepep_use_low_latency(
            _moe(backend, **kwargs)
        )


@pytest.mark.hcu
def test_fixed_deepep_requires_rocm(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        deepep_runtime, "current_platform", SimpleNamespace(is_rocm=lambda: False)
    )

    with pytest.raises(RuntimeError, match="requires the HCU ROCm runtime"):
        deepep_runtime.slimquant_w4a8_fixed_deepep_use_low_latency(
            _moe("deepep_low_latency")
        )


@pytest.mark.hcu
@pytest.mark.parametrize(
    ("backend", "use_low_latency", "dp_size", "pcp_size", "architecture"),
    [
        ("deepep_high_throughput", False, 4, 1, _QWEN),
        ("deepep_low_latency", True, 4, 1, _QWEN),
        ("deepep_high_throughput", False, 1, 4, _QWEN),
        ("deepep_high_throughput", False, 1, 8, _QWEN),
        ("deepep_high_throughput", False, 1, 4, "Qwen4ExpMTP"),
        ("deepep_high_throughput", False, 1, 8, "Qwen4ExpMTP"),
    ],
)
def test_fixed_deepep_builds_w4a8_deepgemm_kernel_not_aiter(
    monkeypatch: pytest.MonkeyPatch,
    hcu_runtime: None,
    backend: str,
    use_low_latency: bool,
    dp_size: int,
    pcp_size: int,
    architecture: str,
) -> None:
    factory_calls: list[dict[str, object]] = []
    processed_layers: list[object] = []

    class W4A8Experts:
        def process_weights_after_loading(self, layer: object) -> None:
            processed_layers.append(layer)

    class W4A8Kernel:
        fused_experts = SimpleNamespace(experts=W4A8Experts())

        @staticmethod
        def apply(**kwargs: object) -> torch.Tensor:
            return kwargs["hidden_states"] + 3

    def make_fixed(**kwargs: object) -> W4A8Kernel:
        factory_calls.append(kwargs)
        return W4A8Kernel()

    monkeypatch.setattr(
        deepgemm_module,
        "make_fixed_deepep_deepgemm_w4a8_moe_kernel",
        make_fixed,
    )
    monkeypatch.setattr(
        deepgemm_module,
        "make_deepep_auto_deepgemm_w4a8_moe_kernel",
        lambda **_: pytest.fail("fixed backend must not build the auto kernel"),
    )
    monkeypatch.setattr(
        compressed_tensors_moe_runtime,
        "prewarm_aiter_w4a8_moe",
        lambda *_args: pytest.fail("fixed W4A8 must not prewarm AITER"),
    )
    monkeypatch.setattr(
        compressed_tensors_moe_runtime,
        "apply_aiter_w4a8_moe",
        lambda *_args: pytest.fail("fixed W4A8 must execute its DeepGEMM kernel"),
    )

    moe = _moe(backend, architecture, dp_size=dp_size, pcp_size=pcp_size)
    method = slimquant_w4a8.SlimQuantW4A8Int8AiterMoEMethod(object(), moe)
    routing_tables = (object(), object(), object())
    layer = SimpleNamespace(
        w13_weight=torch.nn.Parameter(
            torch.zeros((2, 8, 2), dtype=torch.int8), requires_grad=False
        ),
        w2_weight=torch.nn.Parameter(
            torch.zeros((2, 4, 2), dtype=torch.int8), requires_grad=False
        ),
        w13_weight_scale=torch.nn.Parameter(torch.ones((2, 8, 1)), requires_grad=False),
        w2_weight_scale=torch.nn.Parameter(torch.ones((2, 4, 1)), requires_grad=False),
        w13_input_scale=None,
        w2_input_scale=None,
        swiglu_limit=10.0,
        _expert_routing_tables=lambda: routing_tables,
    )

    method.process_weights_after_loading(layer)

    assert len(factory_calls) == 1
    call = factory_calls[0]
    assert call["use_low_latency"] is use_low_latency
    assert call["moe_config"] is moe
    assert call["routing_tables"] is routing_tables
    quant_config = call["moe_quant_config"]
    assert quant_config.weight_quant_dtype == "int4"
    assert quant_config.gemm1_clamp_limit == 10.0
    assert processed_layers == [layer]
    assert method.supports_int8_allgatherv_input is False
    x = torch.zeros((2, 4), dtype=torch.bfloat16)
    torch.testing.assert_close(
        method.apply(
            layer,
            x,
            torch.ones((2, 1), dtype=torch.float32),
            torch.zeros((2, 1), dtype=torch.int32),
            None,
            None,
        ),
        x + 3,
    )


def _w4a8_quant_config(layer_scale: torch.Tensor):
    return slimquant_w4a8.SlimQuantW4A8Int8AiterMoEMethod._get_deepgemm_moe_quant_config(
        SimpleNamespace(
            w13_weight_scale=layer_scale,
            w2_weight_scale=layer_scale,
            w13_input_scale=None,
            w2_input_scale=None,
            swiglu_limit=None,
        )
    )


@pytest.mark.hcu
@pytest.mark.parametrize(
    ("backend", "use_low_latency", "pf_tokens", "expected_tokens", "dp", "pcp"),
    [
        ("deepep_high_throughput", False, None, 8192, 4, 1),
        ("deepep_low_latency", True, 128, 128, 4, 1),
        ("deepep_high_throughput", False, None, 8192, 1, 4),
        ("deepep_high_throughput", False, None, 8192, 1, 8),
    ],
)
def test_fixed_deepep_factory_uses_role_fixed_experts_and_single_prepare_finalize(
    monkeypatch: pytest.MonkeyPatch,
    backend: str,
    use_low_latency: bool,
    pf_tokens: int | None,
    expected_tokens: int,
    dp: int,
    pcp: int,
) -> None:
    from vllm.model_executor.layers.fused_moe import all2all_utils

    prepare_finalize = SimpleNamespace(
        max_num_tokens_per_rank=lambda: pf_tokens,
        num_dispatchers=lambda: dp * pcp,
    )
    pf_calls: list[dict[str, object]] = []

    def maybe_make_prepare_finalize(**kwargs: object) -> object:
        pf_calls.append(kwargs)
        return prepare_finalize

    expert_calls: list[dict[str, object]] = []
    expert_instances: list[object] = []

    class FakeExperts:
        def __init__(self, **kwargs: object) -> None:
            expert_calls.append(kwargs)
            expert_instances.append(self)

    kernel_calls: list[tuple[object, object]] = []

    class FakeKernel:
        def __init__(self, pf: object, experts: object) -> None:
            kernel_calls.append((pf, experts))

    monkeypatch.setattr(
        all2all_utils, "maybe_make_prepare_finalize", maybe_make_prepare_finalize
    )
    monkeypatch.setattr(deepgemm_module, "DeepEPAutoW4A8Experts", FakeExperts)
    monkeypatch.setattr(deepgemm_module.mk, "FusedMoEKernel", FakeKernel)

    moe = _moe(backend, dp_size=dp, pcp_size=pcp, max_num_tokens=8192)
    routing_tables = (object(), object(), object())
    quant_config = _w4a8_quant_config(torch.ones((2, 8, 1)))

    kernel = deepgemm_module.make_fixed_deepep_deepgemm_w4a8_moe_kernel(
        quant_config, moe, routing_tables, use_low_latency=use_low_latency
    )

    assert isinstance(kernel, FakeKernel)
    assert [call["moe"] for call in pf_calls] == [moe]
    assert pf_calls[0]["routing_tables"] is routing_tables
    assert pf_calls[0]["use_monolithic"] is False
    assert len(expert_calls) == 1
    assert expert_calls[0]["fixed_use_low_latency"] is use_low_latency
    assert expert_calls[0]["max_num_tokens"] == expected_tokens
    assert expert_calls[0]["num_dispatchers"] == dp * pcp
    assert expert_calls[0]["quant_config"] is quant_config
    assert len(kernel_calls) == 1
    assert kernel_calls[0][0] is prepare_finalize
    assert kernel_calls[0][1] is expert_instances[0]


@pytest.mark.hcu
@pytest.mark.parametrize("pcp", [4, 8])
def test_fixed_ht_prepare_finalize_keeps_pcp_dispatchers_with_dp_one(monkeypatch, pcp):
    from vllm.model_executor.layers.fused_moe import all2all_utils

    buffer = object()
    handle_calls = []
    manager = SimpleNamespace(
        world_size=pcp,
        dp_world_size=1,
        rank=pcp - 1,
        get_handle=lambda args: (handle_calls.append(args), buffer)[1],
    )
    monkeypatch.setattr(all2all_utils, "get_ep_all2all_manager", lambda _: manager)
    moe = _moe("deepep_high_throughput", dp_size=1, pcp_size=pcp)
    moe.dp_size = 1
    moe.num_local_experts = 32
    moe.use_deepep_ht_kernels = moe.moe_parallel_config.use_deepep_ht_kernels

    pf = all2all_utils.maybe_make_prepare_finalize(
        moe=moe,
        quant_config=_w4a8_quant_config(torch.ones((2, 8, 1))),
        allow_new_interface=True,
    )

    assert handle_calls == [{}]
    assert pf.buffer is buffer
    assert pf.dp_size == 1
    assert pf.num_dispatchers() == pcp
    assert pf.rank_expert_offset == (pcp - 1) * 32
    assert pf.output_is_reduced()


@pytest.mark.parametrize("empty_view", ["ids", "weights", "both", "neither"])
def test_ht_empty_sender_normalizes_topk_storage_before_native_dispatch(empty_view):
    ids = torch.ones((1, 2), dtype=torch.int64)[:0]
    weights = torch.tensor([0.25, 0.75]).expand(0, -1).contiguous()
    if empty_view not in ("ids", "both"):
        ids = torch.empty((0, 2), dtype=torch.int64)
    if empty_view not in ("weights", "both"):
        weights = torch.empty((0, 2), dtype=torch.float32)
    calls = []
    pf = SimpleNamespace(_do_dispatch=lambda **kwargs: calls.append(kwargs))
    quant = _w4a8_quant_config(torch.ones((2, 8, 1)))
    hidden = torch.empty((0, 4), dtype=torch.bfloat16)

    deepep_runtime.ht_prepare_async(
        SimpleNamespace(), pf, hidden, weights, ids, 8, None, False, quant,
        defer_input_quant=True,
    )

    assert len(calls) == 1  # Empty senders still participate in the collective.
    assert calls[0]["tokens"] is hidden
    for name, source in (("rank_topk_ids", ids), ("rank_topk_weights", weights)):
        normalized = calls[0][name]
        assert normalized.shape == (0, 2)
        assert normalized.dtype == source.dtype
        assert normalized.device == source.device
        assert normalized.untyped_storage().nbytes() == 0
        assert normalized.data_ptr() == 0


@pytest.mark.hcu
@pytest.mark.parametrize(
    ("backend", "use_low_latency", "match"),
    [
        ("deepep_high_throughput", True, "requires the deepep_low_latency backend"),
        ("deepep_low_latency", False, "requires the deepep_high_throughput backend"),
    ],
)
def test_fixed_deepep_factory_rejects_mismatched_backend(
    backend: str, use_low_latency: bool, match: str
) -> None:
    with pytest.raises(RuntimeError, match=match):
        deepgemm_module.make_fixed_deepep_deepgemm_w4a8_moe_kernel(
            _w4a8_quant_config(torch.ones((2, 8, 1))),
            _moe(backend, max_num_tokens=8192),
            use_low_latency=use_low_latency,
        )


@pytest.mark.hcu
def test_fixed_deepep_factory_requires_llm_token_capacity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm.model_executor.layers.fused_moe import all2all_utils

    monkeypatch.setattr(
        all2all_utils,
        "maybe_make_prepare_finalize",
        lambda **_: SimpleNamespace(max_num_tokens_per_rank=lambda: None),
    )

    with pytest.raises(RuntimeError, match="LL token capacity is unavailable"):
        deepgemm_module.make_fixed_deepep_deepgemm_w4a8_moe_kernel(
            _w4a8_quant_config(torch.ones((2, 8, 1))),
            _moe("deepep_low_latency", max_num_tokens=8192),
            use_low_latency=True,
        )
