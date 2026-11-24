# SPDX-License-Identifier: Apache-2.0
"""Commit one MTP token/rollback history across Qwen4 PCP head owners.

The target GDN states are disjoint head slices. Draft execution is replicated,
but numerical ties can differ after distributed expert reductions. Rank zero
therefore chooses draft inputs and verification results before any rank updates
its recurrent state, PLE history, or QSA compression cache.
"""
from __future__ import annotations

from functools import wraps

import torch

from vllm_hcu.model_executor.layers.attention.pcp import in_replicated_mtp_batch


def install_qwen4_pcp_mtp(runner):
    from vllm_hcu.v1.qwen4_pcp_config import is_qwen4_pcp

    config = runner.vllm_config
    speculator = getattr(runner, "speculator", None)
    if not is_qwen4_pcp(config) or speculator is None:
        return
    if getattr(runner, "_qwen4_pcp_mtp_group", None) is not None:
        return
    from vllm.distributed import get_pcp_group
    from vllm.logger import init_logger

    group = get_pcp_group()
    if group.world_size != config.parallel_config.prefill_context_parallel_size:
        raise RuntimeError("Qwen4 MTP PCP group does not match configuration")
    original = speculator.sample_draft

    @wraps(original)
    def sample_draft(*args, **kwargs):
        tokens = original(*args, **kwargs)
        if in_replicated_mtp_batch() and tokens.numel():
            tokens = group.broadcast(tokens.contiguous(), src=0)
        return tokens

    speculator.sample_draft = sample_draft
    runner._qwen4_pcp_mtp_group = group
    init_logger("vllm.hcu.qwen4.pcp").info(
        "Qwen4 PCP MTP: replicated draft, synchronized tokens and GDN rollback; PCP=%d",
        group.world_size,
    )


def sync_qwen4_pcp_sampler_output(runner, out):
    group = getattr(runner, "_qwen4_pcp_mtp_group", None)
    if group is None or not in_replicated_mtp_batch():
        return out
    output, accepted, rejected = out
    tokens = output.sampled_token_ids
    if accepted is None or rejected is None or tokens.ndim != 2:
        raise RuntimeError("Qwen4 MTP requires tokens and verification counts")
    n, width = tokens.shape
    if accepted.shape != (n,) or rejected.shape != (n,):
        raise RuntimeError("Qwen4 MTP verification batch dimensions disagree")
    if not n:
        return out
    columns = torch.arange(width, device=tokens.device)
    valid = tokens.masked_fill(columns[None, :] >= accepted[:, None], -1)
    decisions = torch.cat((valid.reshape(-1).long(), accepted.long(), rejected.long()))
    decisions = group.broadcast(decisions, src=0)
    end = n * width
    tokens.copy_(decisions[:end].view(n, width))
    accepted.copy_(decisions[end:end+n])
    rejected.copy_(decisions[end+n:end+2*n])
    output.num_sampled, output.num_rejected = accepted, rejected
    return out
