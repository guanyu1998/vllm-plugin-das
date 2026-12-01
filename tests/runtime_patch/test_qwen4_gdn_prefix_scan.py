"""Ordered PCP scan and live full-head GDN outputs, caches and checkpoints."""
from datetime import timedelta
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F

from vllm_hcu.v1.qwen4_pcp_config import qwen4_gdn_head_size, qwen4_gdn_mode, validate_qwen4_pcp


def test_switch_defaults_and_serialized_worker_policy(monkeypatch):
    cfg = SimpleNamespace(
        model_config=SimpleNamespace(architectures=["Qwen4ExpForCausalLM"]),
        parallel_config=SimpleNamespace(prefill_context_parallel_size=4),
        additional_config={},
    )
    monkeypatch.delenv("VLLM_HCU_QWEN4_PCP_GDN_PREFIX_SCAN", raising=False)
    assert qwen4_gdn_mode(cfg) == "head" and qwen4_gdn_head_size(cfg) == 4
    cfg.additional_config["qwen4_pcp_gdn_mode"] = "head"
    monkeypatch.setenv("VLLM_HCU_QWEN4_PCP_GDN_PREFIX_SCAN", "1")
    assert qwen4_gdn_mode(cfg) == "prefix_scan" and qwen4_gdn_head_size(cfg) == 1
    cfg.use_v2_model_runner = True
    cfg.model_config.enforce_eager = True
    cfg.model_config.is_multimodal_model = False
    cfg.model_config.hf_text_config = SimpleNamespace(indexer_n_heads=4,
        linear_num_key_heads=16, linear_num_value_heads=48)
    cfg.parallel_config.tensor_parallel_size = 1
    cfg.parallel_config.pipeline_parallel_size = 1
    cfg.parallel_config.decode_context_parallel_size = 1
    cfg.parallel_config.enable_expert_parallel = True
    cfg.speculative_config = cfg.lora_config = cfg.kv_transfer_config = None
    validate_qwen4_pcp(cfg)
    assert cfg.additional_config["qwen4_pcp_gdn_mode"] == "prefix_scan"
    monkeypatch.delenv("VLLM_HCU_QWEN4_PCP_GDN_PREFIX_SCAN")
    assert qwen4_gdn_mode(cfg) == "prefix_scan" and qwen4_gdn_head_size(cfg) == 1
    cfg.additional_config["qwen4_pcp_gdn_mode"] = "replicated"
    assert qwen4_gdn_mode(cfg) == "replicated"
    cfg.additional_config["qwen4_pcp_gdn_mode"] = "typo"
    with pytest.raises(ValueError, match="qwen4_pcp_gdn_mode"):
        qwen4_gdn_mode(cfg)


def test_forward_dispatch_and_native_fallback(monkeypatch):
    from vllm_hcu.model_executor.layers import qwen4_gdn_prefix_scan as scan
    from vllm_hcu.v1 import qwen4_pcp as pcp
    import vllm.forward_context

    metadata = SimpleNamespace(num_decodes=0, num_spec_decodes=0)
    context = SimpleNamespace(attn_metadata={"layer": metadata})
    monkeypatch.setattr(vllm.forward_context, "get_forward_context", lambda: context)
    expected = torch.ones(2, 3)
    monkeypatch.setattr(scan, "prefill_forward", lambda *args: expected)
    calls = []
    batch = SimpleNamespace(is_decode=False, gather=lambda x: calls.append("gather") or x,
                            localize=lambda x: x)
    layer = SimpleNamespace(prefix="layer", tp_size=1, gqa_interleaved_layout=False,
        _qwen4_pcp_prefix_scan=True, _qwen4_pcp_forward=lambda x: x + 2)
    with pcp.qwen4_pcp_step_scope():
        pcp._BATCH.set(batch)
        assert pcp._gdn_forward(layer, torch.zeros(2, 3)) is expected
        assert not calls
        for decodes, spec in ((1, 0), (0, 1)):
            metadata.num_decodes, metadata.num_spec_decodes = decodes, spec
            result = pcp._gdn_forward(layer, torch.zeros(2, 3))
            torch.testing.assert_close(result, torch.full((2, 3), 2.))
        batch.is_decode = True
        assert scan.try_forward(layer, torch.zeros(2, 3), batch) is None
        batch.is_decode = False
        context.attn_metadata = None
        assert scan.try_forward(layer, torch.zeros(2, 3), batch) is None
        layer._qwen4_pcp_prefix_scan = False
        result = pcp._gdn_forward(layer, torch.zeros(2, 3))
        torch.testing.assert_close(result, torch.full((2, 3), 2.))


class Group:
    def __init__(self, rank, world):
        self.rank_in_group, self.world_size = rank, world
        self.device_group, self.ranks = dist.group.WORLD, list(range(world))

    def all_gather(self, value, dim=0):
        buffers = [torch.empty_like(value) for _ in self.ranks]
        dist.all_gather(buffers, value.contiguous())
        return torch.cat(buffers, dim=dim)

    def broadcast(self, value, src=0):
        dist.broadcast(value, src)
        return value


def _scan_worker(rank, world, rendezvous):
    from vllm_hcu.model_executor.layers.qwen4_gdn_prefix_scan import compose, exclusive_scan

    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=world,
                            timeout=timedelta(seconds=120))
    try:
        rng = torch.Generator().manual_seed(12)
        transforms = torch.randn((2 * world, 2, 2, 5, 3), generator=rng, dtype=torch.float64) * .04
        transforms[..., :3, :] += torch.eye(3)
        owned = (rank, 2 * world - 1 - rank)
        actual = exclusive_scan(transforms[list(owned)], Group(rank, world))
        prefix = torch.zeros_like(transforms[0])
        prefix[..., :3, :] = torch.eye(3)
        expected = []
        for transform in transforms:
            expected.append(prefix)
            prefix = compose(prefix, transform)
        torch.testing.assert_close(actual, torch.stack([expected[i] for i in owned]), rtol=1e-12, atol=1e-12)
    finally:
        dist.destroy_process_group()


def test_dual_chunk_scan_non_power_of_two(tmp_path):
    mp.spawn(_scan_worker, args=(3, f"file://{tmp_path}/scan"), nprocs=3)


def _layout(lengths, fresh, rank, world):
    segments = []
    start = 0
    for req, length in enumerate(lengths):
        width = (length + 2 * world - 1) // (2 * world)
        for index in (rank, 2 * world - 1 - rank):
            lo, hi = min(index * width, length), min((index + 1) * width, length)
            if hi > lo:
                segments.append(SimpleNamespace(global_req_idx=req,
                    global_slice=slice(start + lo, start + hi), begin=lo))
        start += length
    # Same reordering as HcuPCPManager, to exercise non-monotonic local rows.
    segments.sort(key=lambda s: fresh[s.global_req_idx] and s.begin == 0)
    indices = []
    for segment in segments:
        width = segment.global_slice.stop - segment.global_slice.start
        segment.local_slice = slice(len(indices), len(indices) + width)
        indices.extend(range(segment.global_slice.start, segment.global_slice.stop))
    return segments, indices


def _oracle(layer, x, lengths, has_state, slots, offsets):
    """Independent FP64 token recurrence, with BF16 projection/conv rounding."""
    projected = layer.in_proj_qkvz(x)[0].cpu()
    ba = layer.in_proj_ba(x)[0].float().cpu()
    raw = projected[:, :layer.conv_dim]
    z = projected[:, layer.conv_dim:].reshape(-1, layer.num_v_heads, layer.head_v_dim)
    hk, hv, dim, value = layer.num_k_heads, layer.num_v_heads, layer.head_k_dim, layer.head_v_dim
    cache = layer.kv_cache[0].cpu()
    if cache.shape[-2] != layer.conv_dim:
        cache = cache.transpose(-1, -2)
    states = layer.kv_cache[1].cpu()
    cores, exports = [], {}
    start = 0
    for req, length in enumerate(lengths):
        history = cache[slots[req], :, :3].double().clone()
        state = states[slots[req]].double().clone()
        if not has_state[req]:
            history.zero_()
            state.zero_()
        values = raw[start:start + length].double()
        joined = torch.cat((history, values.T), dim=-1)
        weight = layer.conv1d.weight.cpu().double()
        if weight.shape[0] != layer.conv_dim:
            weight = weight.permute(2, 1, 0)
        conv = F.conv1d(joined[None], weight,
                        bias=None, groups=layer.conv_dim)[0].T
        conv = F.silu(conv).to(x.dtype).float()
        q, k, v = conv.split((hk * dim, hk * dim, hv * value), dim=-1)
        q, k = q.reshape(length, hk, dim), k.reshape(length, hk, dim)
        q = (q * (q.square().sum(-1, keepdim=True) + 1e-6).rsqrt()).to(x.dtype).double()
        k = (k * (k.square().sum(-1, keepdim=True) + 1e-6).rsqrt()).to(x.dtype).double()
        q, k = (t.repeat_interleave(hv // hk, dim=1) for t in (q, k))
        v = v.reshape(length, hv, value).double()
        b, a = ba[start:start + length].chunk(2, dim=-1)
        beta = b.sigmoid().double()
        g = (-layer.A_log.float().cpu().exp() * F.softplus(a + layer.dt_bias.float().cpu())).double()
        for token in range(length):
            state = state * g[token, :, None, None].exp()
            residual = (v[token] - (state * k[token, :, None, :]).sum(-1)) * beta[token, :, None]
            state = state + residual[..., None] * k[token, :, None, :]
            cores.append((state * q[token, :, None, :]).sum(-1) * dim ** -.5)
            end = token + 1
            if end == length:
                exports[req, "final"] = (state.clone(), joined[:, end:end + 3].clone())
            if offsets[req] and end == offsets[req]:
                exports[req, "checkpoint"] = (state.clone(), joined[:, end:end + 3].clone())
        start += length
    core = torch.stack(cores).to(device=x.device, dtype=x.dtype)
    return layer._output_projection(core, z.to(x.device)), exports


def _gpu_worker(rank, world, rendezvous):
    from vllm_hcu.model_executor.layers.qwen4_gdn_prefix_scan import prefill_forward

    torch.set_num_threads(1)
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", init_method=rendezvous, rank=rank, world_size=world,
                            timeout=timedelta(seconds=240))
    try:
        if world >= 4:
            # Exercise the same provider dispatch as the serving worker.
            from vllm_hcu.patch.worker.op_opt import (
                patch_fla_chunk_delta_h, patch_fla_chunk_o, patch_fla_recompute_w_u,
            )
            for adapter in (patch_fla_chunk_delta_h, patch_fla_chunk_o, patch_fla_recompute_w_u):
                adapter.apply()
        device, dtype = torch.device("cuda", rank), torch.bfloat16
        rng = torch.Generator().manual_seed(191)
        d, hk, hv, k, v = 32, 2, (6 if world == 8 else 4), 128, 128
        c = 2 * hk * k + hv * v
        def rand(*shape, scale=1):
            return (torch.randn(shape, generator=rng) * scale).to(device=device, dtype=dtype)
        qweight, bweight = rand(c + hv * v, d, scale=d ** -.5), rand(2 * hv, d, scale=.1)
        oweight = rand(d, hv * v, scale=(hv * v) ** -.5)
        layer = SimpleNamespace(prefix="gdn", tp_size=1, gqa_interleaved_layout=False,
            conv_dim=c, conv_kernel_size=4, activation="silu", num_k_heads=hk, num_v_heads=hv,
            head_k_dim=k, head_v_dim=v,
            conv1d=SimpleNamespace(weight=rand(c, 1, 4, scale=.25), bias=None),
            A_log=torch.full((hv,), -4., device=device), dt_bias=torch.zeros(hv, device=device),
            in_proj_qkvz=lambda t: (F.linear(t, qweight), None),
            in_proj_ba=lambda t: (F.linear(t, bweight), None),
            kv_cache=(rand(16, c, 6), rand(16, hv, v, k, scale=.05).float()))
        def output(core, z):
            acc = core.float()
            acc = acc * (acc.square().mean(-1, keepdim=True) + 1e-6).rsqrt()
            return F.linear((acc * z.float().sigmoid()).to(dtype).flatten(-2), oweight)
        layer._output_projection = output
        # SD cache on odd ranks checks both physical orientations.
        if rank % 2:
            layer.kv_cache = (layer.kv_cache[0].transpose(-1, -2).contiguous(), layer.kv_cache[1])
            layer.conv1d.weight = layer.conv1d.weight.permute(2, 1, 0).contiguous()
        lengths, slots, offsets = [3, 11, 257, 1027], [2, 4, 6, 8], [0, 5, 64, 960]
        checkpoints = [0, 10, 11, 12]
        for step in range(2):
            has_state = [True, False, True, True] if step == 0 else [True] * 4
            active_offsets = [0] * 4 if world == 8 and step == 1 else offsets
            x = rand(sum(lengths), d)
            expected, exports = _oracle(layer, x, lengths, has_state, slots, active_offsets)
            local_segments, indices = _layout(lengths, [not t for t in has_state], rank, world)
            max_rows = max(len(_layout(lengths, [not t for t in has_state], r, world)[1]) for r in range(world)) + 7
            hidden = x.new_zeros(max_rows, d)
            hidden[:len(indices)] = x[indices]
            batch = SimpleNamespace(
                manager=SimpleNamespace(_pcp_group=Group(rank, world), _local_segments=local_segments),
                global_batch=SimpleNamespace(num_scheduled_tokens=np.array(lengths),
                    query_start_loc_np=np.array([0, *np.cumsum(lengths)])))
            metadata = SimpleNamespace(num_prefills=4,
                prefill_state_indices=torch.tensor(slots, device=device, dtype=torch.int32),
                prefill_has_initial_state=torch.tensor(has_state, device=device),
                _hcu_prefill_checkpoint=(SimpleNamespace(offsets_cpu=active_offsets,
                    state_indices=torch.tensor(checkpoints, device=device, dtype=torch.int32))
                    if any(active_offsets) else None))
            before = tuple(t.clone() for t in layer.kv_cache)
            actual = prefill_forward(layer, hidden, batch, metadata)
            def relative(actual, target):
                a, b = actual.double(), target.double().to(actual.device)
                return ((a - b).norm() / b.norm().clamp_min(1e-20)).item()
            out_error = relative(actual[:len(indices)], expected[indices]) if indices else 0.
            assert out_error < .02, (world, rank, step, "output", out_error)
            conv = layer.kv_cache[0]
            old_conv = before[0]
            if conv.shape[-2] != c:
                conv, old_conv = conv.transpose(-1, -2), old_conv.transpose(-1, -2)
            for (req, kind), (state, history) in exports.items():
                destination = slots[req] if kind == "final" else checkpoints[req]
                error = relative(layer.kv_cache[1][destination], state)
                assert error < .02, (world, rank, step, req, kind, error)
                torch.testing.assert_close(conv[destination, :, :3], history.to(device=device, dtype=dtype), rtol=0, atol=0)
            torch.testing.assert_close(conv[..., 3:], old_conv[..., 3:], rtol=0, atol=0)
            torch.testing.assert_close(layer.kv_cache[0][0], before[0][0], rtol=0, atol=0)
            torch.testing.assert_close(layer.kv_cache[1][0], before[1][0], rtol=0, atol=0)
            if rank == 0:
                print(f"PCP{world} continuation={step}: output rel L2={out_error:.6f}; final/checkpoint caches PASS", flush=True)
    finally:
        dist.destroy_process_group()


@pytest.mark.hcu
@pytest.mark.multi_hcu
@pytest.mark.parametrize("world", [2, 4, 8])
def test_live_gdn_prefix_scan_outputs_and_caches(world, tmp_path):
    if not torch.cuda.is_available() or torch.cuda.device_count() < world:
        pytest.skip(f"Requires {world} GPUs")
    mp.spawn(_gpu_worker, args=(world, f"file://{tmp_path}/gpu"), nprocs=world)
