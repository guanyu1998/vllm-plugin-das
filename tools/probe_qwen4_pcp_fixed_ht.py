# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Real fixed-HT W4A8 kernel probe for DP1/PCP4 and DP1/PCP8.

Run explicitly with torchrun --standalone --nproc-per-node=4 (or 8).
Uses a real Gloo EP control group, DeepEP buffer, plugin prepare/finalize and
HIPC experts; a small manager facade supplies the EP/DP topology to the factory.
It does not initialize an engine, load a checkpoint, or exercise GDN/PD transfer.
"""
import json
import os
from datetime import timedelta
from types import SimpleNamespace as NS

os.environ.setdefault("VLLM_PLUGINS", "__disabled__")

from vllm_hcu.patch.worker import apply_worker_patches


class Compilation:
    pass


cfg = NS(
    parallel_config=NS(
        all2all_backend="deepep_high_throughput",
        tensor_parallel_size=1,
        pipeline_parallel_size=1,
    ),
    compilation_config=Compilation(),
    additional_config={"hcu": {"moe_backend": "deep_gemm"}},
)
apply_worker_patches(cfg)

import deep_ep
import torch
import torch.distributed as dist
from vllm.model_executor.layers.fused_moe import all2all_utils
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import FusedMoEParallelConfig
from vllm.v1.worker.workspace import init_workspace_manager
from vllm_hcu.model_executor.layers.fused_moe.deepep_runtime import (
    slimquant_w4a8_fixed_deepep_use_low_latency,
)
from vllm_hcu.model_executor.layers.fused_moe.experts.dpsk_v4_deep_gemm_moe import (
    make_fixed_deepep_deepgemm_w4a8_moe_kernel,
)
from vllm_hcu.model_executor.layers.quantization.slimquant_w4a8 import (
    SlimQuantW4A8Int8AiterMoEMethod,
)


def main():
    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    if world not in (4, 8):
        raise ValueError("This probe requires 4 or 8 HCU ranks")
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("gloo", timeout=timedelta(seconds=180))
    group = dist.group.WORLD
    hidden, intermediate, local_experts = 2560, 640, 2
    num_experts = world * local_experts
    configs = (
        deep_ep.Buffer.get_dispatch_config(world),
        deep_ep.Buffer.get_combine_config(world),
    )
    nvl_bytes = max(c.get_nvl_buffer_size_hint(hidden * 2, world) for c in configs)
    buffer = deep_ep.Buffer(group, num_nvl_bytes=nvl_bytes, explicitly_destroy=True)
    manager = NS(
        world_size=world, dp_world_size=1, rank=rank, get_handle=lambda _: buffer,
    )
    all2all_utils.get_ep_all2all_manager = lambda _=False: manager
    parallel = FusedMoEParallelConfig(
        tp_size=1, pcp_size=world, dp_size=1, ep_size=world,
        tp_rank=0, pcp_rank=rank, dp_rank=0, ep_rank=rank, sp_size=1,
        use_ep=True, all2all_backend="deepep_high_throughput", enable_eplb=False,
    )
    moe = NS(
        moe_parallel_config=parallel, dp_size=1, pcp_size=world,
        num_local_experts=local_experts, num_experts=num_experts,
        max_num_tokens=32, experts_per_token=2, moe_backend="deep_gemm",
        activation=MoEActivation.SILU,
        use_deepep_ht_kernels=parallel.use_deepep_ht_kernels,
        swiglu_limit=None, swiglu_alpha=None, swiglu_beta=None,
        activation_situ_beta=None, activation_situ_linear_beta=None,
        _hcu_model_architectures=("Qwen4ExpMTP",),
    )
    assert slimquant_w4a8_fixed_deepep_use_low_latency(moe) is False
    layer = torch.nn.Module()
    # 0x11 encodes two INT4 +1 values. HIPC consumes their high-nibble INT8
    # domain (+16), hence the /16 scale. Both gate/up projections equal the
    # constant input row; the down projection multiplies by global expert ID+1.
    for name, tensor in (
        ("w13_weight", torch.full((local_experts, intermediate * 2, hidden // 2),
                                  0x11, dtype=torch.int8, device=device)),
        ("w2_weight", torch.full((local_experts, hidden, intermediate // 2),
                                 0x11, dtype=torch.int8, device=device)),
        ("w13_weight_scale", torch.full((local_experts, intermediate * 2, 1),
                                        1 / (16 * hidden), device=device)),
        ("w2_weight_scale", (torch.arange(rank * local_experts + 1,
                                          (rank + 1) * local_experts + 1,
                                          device=device, dtype=torch.float32)
                             .view(-1, 1, 1).expand(-1, hidden, 1)
                             .contiguous() / (16 * intermediate))),
    ):
        layer.register_parameter(name, torch.nn.Parameter(tensor, requires_grad=False))
    layer.w13_input_scale = layer.w2_input_scale = None
    quant = SlimQuantW4A8Int8AiterMoEMethod._get_deepgemm_moe_quant_config(layer)
    kernel = make_fixed_deepep_deepgemm_w4a8_moe_kernel(
        quant, moe, use_low_latency=False,
    )
    kernel.fused_experts.process_weights_after_loading(layer)
    init_workspace_manager(device)
    expert_map = torch.full((num_experts,), -1, device=device, dtype=torch.int32)
    expert_map[rank * local_experts:(rank + 1) * local_experts] = torch.arange(
        local_experts, device=device, dtype=torch.int32)
    for scenario in ("sharded", "replicated_mtp", "empty_sender", "hot_expert"):
        tokens = 0 if scenario == "empty_sender" and rank == world - 1 else 3 + rank
        if scenario == "replicated_mtp":
            tokens = 4
        values = (torch.arange(tokens, device=device, dtype=torch.float32) + 1) / 8
        if scenario != "replicated_mtp":
            values += rank / 8
        x = values[:, None].expand(-1, hidden).to(torch.bfloat16).contiguous()
        ids = torch.stack(
            (torch.arange(tokens, device=device) % num_experts,
             (torch.arange(tokens, device=device) + world) % num_experts),
            dim=1,
        )
        if scenario == "hot_expert":
            ids[:, 0] = 0
            ids[:, 1] = 1
        # Retain the non-empty backing storage for the zero-token case to
        # exercise the plugin normalization required by the native DeepEP ABI.
        weights = (
            torch.tensor([0.25, 0.75], device=device)
            .expand(tokens, -1).contiguous()
        )
        result = kernel.apply(
            hidden_states=x, w1=layer.w13_weight, w2=layer.w2_weight,
            topk_ids=ids, topk_weights=weights, activation=MoEActivation.SILU,
            global_num_experts=num_experts, expert_map=expert_map,
            apply_router_weight_on_input=False,
        )
        expected = (
            torch.nn.functional.silu(values) * values
            * ((ids.float() + 1) * weights).sum(-1)
        )
        expected = expected[:, None].expand(-1, hidden)
        torch.cuda.synchronize()
        torch.testing.assert_close(result.float(), expected, rtol=0.03, atol=0.003)
        max_error = (result.float() - expected).abs().max().item() if tokens else 0
        print(json.dumps({
            "world": world, "dp": 1, "rank": rank, "scenario": scenario,
            "tokens": tokens, "max_abs_error": max_error, "status": "PASS",
        }), flush=True)
        dist.barrier()
    buffer.destroy()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
