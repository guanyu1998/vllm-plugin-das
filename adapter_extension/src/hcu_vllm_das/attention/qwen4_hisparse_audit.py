# SPDX-License-Identifier: Apache-2.0
"""Optional, synchronous validation of live E5M2 selections. Never capture."""
import torch
from vllm.logger import init_logger

logger = init_logger('vllm.hcu.qwen4.audit')


def verify_selected_rows(io, logical, physical, counts, query, output, k_scale, v_scale):
    """Independently reconstruct selected KV using both scheduler tables.

    This does not change the indexer, cache placement, or copy stream. Host
    rows are only consulted for sealed pages with no resident copy. Current
    tokens must be resident before the connector's final DMA runs.
    """
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError('QSA synchronous audit cannot run inside graph capture')
    handle = io.handle
    rt = handle.runtime
    page = handle.view.block_size
    requests = io.batch.req_id_per_token[:len(logical)].tolist()
    lengths = io.batch.seq_lens.tolist()
    valid_rows = int(io.batch.query_start_loc[io.batch.num_decodes])
    verified = host_rows = 0
    max_error = 0.0
    for row, req in enumerate(requests[:valid_rows]):
        if not 0 <= req < len(lengths):
            raise RuntimeError('invalid QSA request')
        values = logical[row].long()
        values = values[values >= 0]
        size = len(values)
        if not size or int(counts[row]) != size or int(values.max()) >= lengths[req]:
            raise RuntimeError('QSA selected-row count or visibility mismatch')
        state = int(rt.request_state_indices[req])
        if not 0 <= state < rt.max_num_reqs:
            raise RuntimeError('invalid QSA state index')
        cols, offsets = values // page, values % page
        blocks = handle.block_table[state, cols].long()
        expected = handle.view.cache[blocks.clamp_min(0), offsets]
        missing = blocks <= 0
        sources = handle.source_block_table[req, cols[missing]].long()
        if len(sources):
            if int(sources.min()) <= 0:
                raise RuntimeError('unbacked QSA page')
            ids = sources * page + offsets[missing]
            expected[missing] = rt.host_cache[ids.cpu()].to(query.device)
        ids = physical[row, :size].long()
        if int(ids.min()) < 0:
            raise RuntimeError('QSA physical row missing')
        actual = rt.hot.attention_cache[ids // page, ids % page]
        if not torch.equal(expected, actual):
            raise RuntimeError('QSA physical KV differs from the selected logical rows')
        k, v = expected.view(torch.float8_e5m2).float().view(size, 2, 512).chunk(2, -1)
        # Check one Q head per KV head against FP32, without duplicating an
        # entire context. Report the error; compare bitwise only for KV data.
        q = query[row, ::8].float()
        scores = ((k * k_scale) * q.unsqueeze(0)).sum(-1) / 16.0
        ref = (scores.softmax(0).unsqueeze(-1) * (v * v_scale)).sum(0)
        observed = output[row, ::8].float()
        if not torch.isfinite(observed).all():
            raise RuntimeError('nonfinite QSA attention output')
        max_error = max(max_error, float((observed - ref).abs().max()))
        verified += size
        host_rows += len(sources)
    logger.info('QSA verified queries=%d selected=%d nonresident=%d fp32_max_abs=%.6f',
                valid_rows, verified, host_rows, max_error)
