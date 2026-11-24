# SPDX-License-Identifier: Apache-2.0
"""Head ownership through fused checkpoint loads and GDN output projection."""

import pytest
import torch


@pytest.fixture
def cp_linear(monkeypatch):
    from vllm.model_executor.layers import linear
    from vllm.model_executor import parameter
    from vllm_hcu.model_executor.layers import qwen4_gdn_cp

    for module in (linear, parameter):
        monkeypatch.setattr(module, "get_tensor_model_parallel_rank", lambda: 0)
        monkeypatch.setattr(module, "get_tensor_model_parallel_world_size", lambda: 1)
    return qwen4_gdn_cp


@pytest.mark.parametrize("size", [2, 4, 8])
@pytest.mark.parametrize("v2", [False, True])
@pytest.mark.parametrize("fused", [False, True])
def test_qkvz_and_gating_checkpoint_heads_reassemble(cp_linear, size, v2, fused):
    for sizes in ([16, 16, 48, 48], [48, 48]):
        weights = [torch.arange(n * 3).reshape(n, 3).float() + i * 1000
                   for i, n in enumerate(sizes)]
        assembled = [[] for _ in sizes]
        for rank in range(size):
            layer = cp_linear.Qwen4HeadMergedLinear(
                3, sizes, head_size=size, head_rank=rank,
                bias=False, params_dtype=torch.float32,
            )
            loader = layer.weight_loader_v2 if v2 else layer.weight_loader
            if fused:
                loader(layer.weight, torch.cat(weights))
            else:
                for i, weight in enumerate(weights):
                    loader(layer.weight, weight, i)
            physical = layer.weight.detach()
            logical = physical if physical.shape[1] == 3 else physical.t()
            for i, part in enumerate(logical.split([n // size for n in sizes])):
                assembled[i].append(part.clone())
            assert layer.tp_size == 1
        for original, shards in zip(weights, assembled):
            torch.testing.assert_close(torch.cat(shards), original)


@pytest.mark.parametrize("size", [2, 4, 8])
@pytest.mark.parametrize("v2", [False, True])
def test_head_output_partial_sums_equal_full_linear(cp_linear, size, v2):
    torch.manual_seed(42)
    activations = torch.randn(11, 48)
    checkpoint = torch.randn(7, 48)
    partials = []
    for rank in range(size):
        layer = cp_linear.Qwen4HeadRowLinear(
            48, 7, head_size=size, head_rank=rank,
            bias=False, params_dtype=torch.float32,
        )
        loader = layer.weight_loader_v2 if v2 else layer.weight_loader
        loader(layer.weight, checkpoint)
        physical = layer.weight.detach()
        logical = physical if physical.shape == (7, 48 // size) else physical.t()
        partials.append(activations.chunk(size, dim=1)[rank] @ logical.t())
    torch.testing.assert_close(sum(partials), activations @ checkpoint.t())
