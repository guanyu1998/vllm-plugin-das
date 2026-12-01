# SPDX-License-Identifier: Apache-2.0
"""Token-owned GDN on the PCP DualChunkSwap layout, with replicated caches.

Only short convolution halos and FP32 affine summaries are exchanged before
local attention. Two virtual chunks per rank are scanned in causal order.
Final/checkpoint states are replicated for native decode and Mooncake export.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.distributed as dist

from vllm.logger import init_logger

logger = init_logger("vllm.hcu.qwen4.gdn_prefix_scan")


def compose(left, right):
    """Packed [A; B], right(left(S)); state multiplies A on the right."""
    k = left.shape[-1]
    return torch.cat((left[..., :k, :] @ right[..., :k, :],
                      left[..., k:, :] @ right[..., :k, :] + right[..., k:, :]), dim=-2)


def _owner(chunk, world):
    return min(chunk, 2 * world - 1 - chunk)


def _predecessors(packed, distance, group):
    """Exchange only needed predecessors; combine same-peer messages in order."""
    rank, world = group.rank_in_group, group.world_size
    chunks = (rank, 2 * world - 1 - rank)
    send, receive = {}, {}
    previous = [None, None]
    for slot, chunk in enumerate(chunks):
        if chunk >= distance:
            source = chunk - distance
            peer = _owner(source, world)
            if peer == rank:
                previous[slot] = packed[chunks.index(source)]
            else:
                receive.setdefault(peer, []).append((source, slot))
        if chunk + distance < 2 * world:
            peer = _owner(chunk + distance, world)
            if peer != rank:
                send.setdefault(peer, []).append((chunk, slot))
    ops, buffers, keepalive = [], {}, []
    for peer, entries in sorted(receive.items()):
        entries.sort()
        buf = torch.empty((len(entries), *packed.shape[1:]), device=packed.device, dtype=packed.dtype)
        buffers[peer] = buf
        ops.append(dist.P2POp(dist.irecv, buf, group.ranks[peer], group=group.device_group))
    for peer, entries in sorted(send.items()):
        entries.sort()
        buf = torch.stack([packed[slot] for _, slot in entries]).contiguous()
        keepalive.append(buf)
        ops.append(dist.P2POp(dist.isend, buf, group.ranks[peer], group=group.device_group))
    for request in dist.batch_isend_irecv(ops) if ops else ():
        request.wait()
    for peer, entries in receive.items():
        for i, (_, slot) in enumerate(entries):
            previous[slot] = buffers[peer][i]
    return previous


def exclusive_scan(packed, group):
    """Ordered recursive doubling over 2P virtual chunks, then exclusive shift."""
    distance = 1
    while distance < 2 * group.world_size:
        previous = _predecessors(packed, distance, group)
        packed = torch.stack([packed[i] if prior is None else compose(prior, packed[i])
                              for i, prior in enumerate(previous)])
        distance *= 2
    previous = _predecessors(packed, 1, group)
    identity = torch.zeros_like(packed[0])
    k = identity.shape[-1]
    identity[..., :k, :] = torch.eye(k, device=packed.device, dtype=packed.dtype)
    return torch.stack([identity if prior is None else prior for prior in previous])


@dataclass
class WY:
    q: torch.Tensor
    k: torch.Tensor
    w: torch.Tensor
    u: torch.Tensor
    g: torch.Tensor

    def summary(self):
        from .qwen4_gdn_scan_kernels import affine_summary

        return affine_summary(self.k, self.w, self.u, self.g)

    def run(self, state):
        from vllm.third_party.flash_linear_attention.ops import chunk

        h, values, final = chunk.chunk_gated_delta_rule_fwd_h(
            k=self.k, w=self.w, u=self.u, g=self.g,
            initial_state=state[None].contiguous(), output_final_state=True,
        )
        output = chunk.chunk_fwd_o(q=self.q, k=self.k, v=values, h=h, g=self.g,
                                   scale=self.q.shape[-1] ** -0.5)
        return output[0], final[0]


def prepare_wy(q, k, v, g, beta):
    from vllm.third_party.flash_linear_attention.ops import chunk

    q, k, v, g, beta = (x[None].contiguous() for x in (q, k, v, g, beta))
    g = chunk.chunk_local_cumsum(g, chunk_size=64)
    a = chunk.chunk_scaled_dot_kkt_fwd(k=k, beta=beta, g=g, output_dtype=torch.float32)
    a = chunk.solve_tril(A=a, output_dtype=k.dtype)
    w, u = chunk.recompute_w_u_fwd(k=k, v=v, beta=beta, A=a, g_cumsum=g, cu_seqlens=None)
    return WY(q, k, w, u, g)


def _post_conv(layer, conv, ba):
    from vllm.third_party.flash_linear_attention.ops.fused_gdn_prefill_post_conv import fused_post_conv_prep

    b, a = ba.chunk(2, dim=-1)
    return fused_post_conv_prep(
        conv_output=conv, a=a.contiguous(), b=b.contiguous(),
        A_log=layer.A_log, dt_bias=layer.dt_bias,
        num_k_heads=layer.num_k_heads, head_k_dim=layer.head_k_dim,
        head_v_dim=layer.head_v_dim, apply_l2norm=True, output_g_exp=False,
    )


def _conv_cache(layer):
    state = layer.kv_cache[0]
    if state.shape[-2] == layer.conv_dim:
        return state
    if state.shape[-1] == layer.conv_dim:
        return state.transpose(-1, -2)
    raise RuntimeError("GDN prefix scan requires a full-head convolution cache")


def _conv_weights(layer):
    # HCU NN checkpoints store [W,1,C]; native checkpoints store [C,1,W].
    weight = layer.conv1d.weight
    if weight.ndim == 3 and weight.shape[1] == 1:
        weight = weight.squeeze(1)
    expected = (layer.conv_dim, layer.conv_kernel_size)
    if tuple(weight.shape) == expected:
        return weight.contiguous()
    if tuple(weight.shape) == expected[::-1]:
        return weight.T.contiguous()
    raise RuntimeError(f"GDN convolution weight shape {tuple(weight.shape)} does not match {expected}")


@torch.no_grad()
def try_forward(layer, hidden, batch):
    """Return local output, or None for native replicated decode/mixed/profile."""
    from vllm.forward_context import get_forward_context

    raw_metadata = get_forward_context().attn_metadata
    metadata = raw_metadata.get(layer.prefix) if isinstance(raw_metadata, dict) else None
    if metadata is None or batch.is_decode:
        return None
    if metadata.num_decodes or metadata.num_spec_decodes:
        logger.info_once("GDN prefix scan: mixed/speculative batches use replicated native GDN")
        return None
    if layer.tp_size != 1 or layer.gqa_interleaved_layout:
        raise RuntimeError("GDN prefix scan requires TP1 and non-interleaved Qwen4 projections")
    return prefill_forward(layer, hidden, batch, metadata)


@torch.no_grad()
def prefill_forward(layer, hidden, batch, metadata):
    from .qwen4_gdn_scan_kernels import causal_conv

    manager, global_batch = batch.manager, batch.global_batch
    group = manager._pcp_group
    rank, world = group.rank_in_group, group.world_size
    lengths = [int(x) for x in global_batch.num_scheduled_tokens]
    starts = [int(x) for x in global_batch.query_start_loc_np[:-1]]
    count = len(lengths)
    if metadata.num_prefills != count or any(n <= 0 for n in lengths):
        raise RuntimeError("GDN prefix scan metadata must describe all global prefill requests")
    checkpoint = getattr(metadata, "_hcu_prefill_checkpoint", None)
    offsets = checkpoint.offsets_cpu if checkpoint is not None else [0] * count
    if len(offsets) != count or any(not 0 <= int(o) < n for o, n in zip(offsets, lengths)):
        raise RuntimeError("GDN prefix checkpoint offsets do not match global requests")
    slots = metadata.prefill_state_indices.long()
    has_state = metadata.prefill_has_initial_state
    conv_cache, ssm_cache = _conv_cache(layer), layer.kv_cache[1]
    window = layer.conv_kernel_size - 1
    # Native prefill uses the first W-1 columns, including when MTP allocates
    # a larger convolution state. Clone all inputs before writing cache slots.
    histories = conv_cache.index_select(0, slots)[..., :window].clone()
    initial = ssm_cache.index_select(0, slots).float()
    histories[~has_state] = 0
    initial[~has_state] = 0
    projected, _ = layer.in_proj_qkvz(hidden)
    ba, _ = layer.in_proj_ba(hidden)
    raw = projected[:, :layer.conv_dim].contiguous()
    z = projected[:, layer.conv_dim:].reshape(-1, layer.num_v_heads, layer.head_v_dim)
    local_segments = manager._local_segments
    tails = raw.new_zeros((2, count, window, layer.conv_dim))
    for segment in local_segments:
        lo, hi = segment.global_slice.start, segment.global_slice.stop
        if hi == lo:
            continue
        req = segment.global_req_idx
        chunk_size = (lengths[req] + 2 * world - 1) // (2 * world)
        virtual = (lo - starts[req]) // chunk_size
        side = int(virtual >= world)
        assert _owner(virtual, world) == rank
        take = min(window, hi - lo)
        if take:
            tails[side, req, -take:] = raw[segment.local_slice][-take:]
    # Rank-major pairs; enough even if a halo spans several tiny/empty chunks.
    gathered = group.all_gather(tails.flatten(0, 1), dim=0).reshape(2 * world, count, window, layer.conv_dim)

    def history_at(req, position):
        columns = []
        chunk_size = (lengths[req] + 2 * world - 1) // (2 * world)
        for pos in range(position - window, position):
            if pos < 0:
                columns.append(histories[req, :, pos + window])
            else:
                virtual = pos // chunk_size
                owner = _owner(virtual, world)
                side = int(virtual >= world)
                end = min((virtual + 1) * chunk_size, lengths[req])
                columns.append(gathered[2 * owner + side, req, window - (end - pos)])
        return torch.stack(columns, dim=-1) if columns else histories[req]

    k, v, h = layer.head_k_dim, layer.head_v_dim, layer.num_v_heads
    summaries = torch.zeros((2, count, h, k + v, k), device=hidden.device, dtype=torch.float32)
    summaries[..., :k, :] = torch.eye(k, device=hidden.device)
    pieces = {(side, req): [] for side in (0, 1) for req in range(count)}
    weights = _conv_weights(layer)
    for segment in local_segments:
        req = segment.global_req_idx
        lo = segment.global_slice.start - starts[req]
        hi = segment.global_slice.stop - starts[req]
        if hi == lo:
            continue
        local = segment.local_slice
        chunk_size = (lengths[req] + 2 * world - 1) // (2 * world)
        side = int(lo // chunk_size >= world)
        history = history_at(req, lo)
        conv = causal_conv(raw[local], history, weights, layer.conv1d.bias, layer.activation)
        inputs = _post_conv(layer, conv, ba[local])
        cut = int(offsets[req])
        bounds = [lo] + ([cut] if lo < cut < hi else []) + [hi]
        # Splitting at the requested checkpoint exports its exact token state,
        # including when its offset is not aligned to a local 64-token chunk.
        for begin, end in zip(bounds, bounds[1:]):
            wy = prepare_wy(*(x[begin - lo:end - lo] for x in inputs))
            summaries[side, req] = compose(summaries[side, req], wy.summary())
            rows = slice(local.start + begin - lo, local.start + end - lo)
            past = torch.cat((history, raw[local.start:rows.stop].T), dim=-1)
            after = past[:, -window:].contiguous() if window else past[:, :0]
            pieces[side, req].append((end, rows, wy, after))

    prefixes = exclusive_scan(summaries, group)
    core = hidden.new_zeros((hidden.shape[0], h, v))
    exports = {}
    for (side, req), blocks in pieces.items():
        if not blocks:
            continue
        prefix = prefixes[side, req]
        state = initial[req] @ prefix[..., :k, :] + prefix[..., k:, :]
        for end, rows, wy, after in blocks:
            core[rows], state = wy.run(state)
            if end == lengths[req]:
                exports[req, "final"] = (state, after)
            if offsets[req] > 0 and end == offsets[req]:
                exports[req, "checkpoint"] = (state, after)

    # Native decode/MTP and the PD connector consume full-head caches on every
    # rank. Broadcast actual recurrence results, not the affine approximation.
    for req, length in enumerate(lengths):
        for kind, position, destination in (
            ("final", length, slots[req:req + 1]),
            ("checkpoint", int(offsets[req]),
             checkpoint.state_indices[req:req + 1].long() if checkpoint is not None else None),
        ):
            if not position:
                continue
            chunk_size = (length + 2 * world - 1) // (2 * world)
            owner = _owner((position - 1) // chunk_size, world)
            payload = torch.empty(h * v * k + layer.conv_dim * window,
                                  device=hidden.device, dtype=torch.float32)
            if rank == owner:
                state, after = exports[req, kind]
                payload[:h * v * k] = state.flatten()
                payload[h * v * k:] = after.flatten()
            group.broadcast(payload, src=owner)
            ssm_cache.index_copy_(0, destination, payload[:h * v * k].reshape(1, h, v, k).to(ssm_cache.dtype))
            if window:
                conv_cache[..., :window].index_copy_(
                    0, destination, payload[h * v * k:].reshape(1, layer.conv_dim, window).to(conv_cache.dtype))
    return layer._output_projection(core, z)
