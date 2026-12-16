# SPDX-License-Identifier: Apache-2.0
"""Bound QSA main-KV I/O. Only a Qwen4 worker may attach this to a layer.

The connector owns the lifetime of resident pages and submitted host DMA.
Neither the ordinary QSA provider nor the DSA cache API is reconfigured here.
"""
from dataclasses import dataclass

import torch

from .qwen4_hisparse import QsaPhysicalReader
from .qwen4_hisparse_binding import resolve_rows, write_target


@dataclass(frozen=True)
class Batch:
    """Translate QSA side metadata without modifying FlashAttention metadata."""

    num_reqs: int
    num_actual_tokens: int
    num_decode_tokens: int
    max_query_len: int
    req_id_per_token: torch.Tensor
    query_start_loc: torch.Tensor
    num_decodes: int
    seq_lens: torch.Tensor
    block_size: int

    @classmethod
    def from_side(cls, side, runtime):
        d, n = side.num_decode_tokens, side.num_actual_tokens
        reqs = side.num_decodes + side.num_prefills
        dev = runtime.device
        if not (
            0 < reqs <= runtime.max_num_reqs
            and 0 <= side.num_decodes <= reqs
            and 0 <= d <= n
            and n == d + side.num_prefill_tokens
            and bool(side.num_prefills) == bool(n - d)
            and (not d or 0 < side.decode_query_len <= runtime.max_swap_rows // runtime.max_num_reqs)
            and d <= runtime.max_swap_rows
        ):
            raise ValueError('QSA metadata exceeds the per-request or batch budget')
        for buf, size in ((side.token_to_req, n), (side.query_start_loc, reqs + 1),
                          (side.seq_lens, reqs)):
            if (buf.device != dev or buf.dtype != torch.int32 or buf.ndim != 1
                    or not buf.is_contiguous() or buf.numel() < size):
                raise ValueError('invalid QSA batch metadata buffer')
        return cls(reqs, n, d, side.max_query_len, side.token_to_req[:n],
                   side.query_start_loc[:reqs+1], side.num_decodes,
                   side.seq_lens[:reqs], runtime.hot.block_size)


class QsaLayerIO:
    """Resident writes, physical decode and logical prefill for one QSA layer."""

    def __init__(self, handle):
        rt = handle.runtime
        if (handle.view is None or handle.source_block_table is None
                or handle.block_table is None or rt.request_state_indices is None
                or handle.slot_mapping is None or handle.mirror_slot_mapping is None
                or rt.host_cache is None or not rt.eager_host_mirror
                or handle.view.cache.data_ptr() != rt.hot.cache.data_ptr()
                or handle.view.cache.stride() != rt.hot.cache.stride()
                or rt.row_width != 1024 or rt.kv_dtype != torch.uint8
                or not rt.is_group_leader or rt.index_group.followers):
            raise ValueError('QSA requires a fully bound, independent E5M2 cache')
        self.handle = handle
        self.audit_steps = 0
        self.reader = QsaPhysicalReader(rt.hot, rt.max_swap_rows, 2, 'fp8_e5m2')
        self.batch = None

    def prepare(self, side):
        """Called by the worker after start_step; never at model construction."""
        self.batch = None
        batch = Batch.from_side(side, self.handle.runtime)
        self.handle.prepare_group_for_batch(batch)
        self.batch = batch
        return batch

    def target(self, n):
        if self.batch is None or self.batch.num_actual_tokens != n:
            raise ValueError('QSA resident write and scheduled batch disagree')
        return write_target(self.handle, n)

    def finish(self):
        # Do not resubmit or retry a failed stateful write. Core defers the
        # decode mirror and invalidation until the worker finishes the step.
        self.handle.finish_kv_update()

    def _prefill(self, batch):
        from vllm.v1.hisparse.runtime import build_hisparse_prefill_staging_plan

        handle = self.handle
        rt = handle.runtime
        prefills = slice(batch.num_decodes, batch.num_reqs)
        states = rt.request_state_indices[prefills].long()
        if handle.all_context_pages_resident:
            return handle.view.cache, handle.block_table.index_select(0, states)
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError('non-resident QSA prefill requires eager staging')
        table = handle.source_block_table[prefills]
        lengths = batch.seq_lens[prefills]
        # Exact eager upper bound. Do not multiply the full 262K context by
        # the whole batch, or include the decode prefix in the staging slab.
        used = (lengths.long() + batch.block_size - 1) // batch.block_size
        pages = used.tolist()
        if not pages or min(pages) <= 0 or max(pages) > table.size(1):
            raise ValueError('invalid QSA prefill source span')
        plan = build_hisparse_prefill_staging_plan(table, lengths, batch.block_size, sum(pages))
        plan.ensure_gpu_sources(handle.block_table, states, batch.block_size)
        host = rt.host_cache.view(-1, batch.block_size, 1024)
        return rt.gather_prefill_cache(host, plan, handle.view.cache), plan.block_table

    def attend(self, query, logical, output, k_scale, v_scale, vendor, max_seq_len=None):
        batch = self.batch
        if (batch is None or query.shape != (batch.num_actual_tokens, 16, 256)
                or logical.shape != (len(query), 2051) or output.shape != query.shape):
            raise ValueError('invalid scheduled QSA reader shape')
        # Preserve the ordinary E5M2 reader's split/reduction schedule. The
        # resolver still consumes full rows; only its packed output is sliced.
        width = logical.size(1)
        if max_seq_len is not None and 0 < max_seq_len < width:
            width = min(width, (max_seq_len + 15) // 16 * 16)
        d = batch.num_decode_tokens
        if d:
            last = batch.num_decodes
            physical, counts = resolve_rows(self.handle, logical[:d], batch.req_id_per_token[:d],
                                       batch.query_start_loc[last:last+1])
            self.reader.read(query[:d], physical[:, :width], output[:d], k_scale, v_scale)
            if self.audit_steps > 0:
                from .qwen4_hisparse_audit import verify_selected_rows
                verify_selected_rows(self, logical[:d], physical, counts, query[:d],
                                     output[:d], k_scale, v_scale)
                self.audit_steps -= 1
        if d < len(query):
            cache, table = self._prefill(batch)
            k, v = cache.unflatten(-1, (2, 512)).chunk(2, -1)
            requests = batch.req_id_per_token[d:] - batch.num_decodes
            vendor(query[d:], k, v, logical[d:, :width], table, requests,
                   out=output[d:], k_scale=k_scale, v_scale=v_scale,
                   kv_cache_dtype='fp8_e5m2')
        return output
