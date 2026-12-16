# SPDX-License-Identifier: Apache-2.0
"""Eager-only check for stale reads after rejection in Qwen4 speculative GDN."""
from collections import Counter
from functools import wraps

import torch
from vllm.logger import init_logger

logger = init_logger('vllm.hcu.qwen4.gdn_rollback')


def check_accepted_state(fn):
    """Replay real inputs privately after removing every rejected state.

    Never feed the shadow tensors back to a live request. This tests independence
    from stale rows; it is not an independent arithmetic implementation.
    """
    seen = Counter()
    first_layer = None
    steps = 0

    @wraps(fn)
    def checked(**kwargs):
        nonlocal steps, first_layer
        ids = kwargs['state_indices']
        weight = kwargs['conv_weight']
        if (steps >= 256 or ids.shape != (1, 4) or kwargs['raw_qkv'].size(0) != 4
                or torch.cuda.is_current_stream_capturing()):
            return fn(**kwargs)
        if first_layer is None:
            first_layer = weight.data_ptr()
        if weight.data_ptr() != first_layer:
            return fn(**kwargs)
        slots = ids[0].tolist()
        if min(slots) <= 0 or len(set(slots)) != 4:
            return fn(**kwargs)
        steps += 1
        accepted = int(kwargs['num_accepted_tokens'][0])
        if not 1 <= accepted <= 4 or seen[accepted] >= 6:
            return fn(**kwargs)
        conv = kwargs['conv_state']
        states = kwargs['ssm_state']
        out = kwargs['out']
        if conv.shape[1:] != (8192, 6) or states.shape[1:] != (32, 128, 128):
            raise ValueError('unrecognized GDN conv or SSM shape')
        column = accepted - 1
        # The previous accepted SSM and its matching three convolution
        # samples are the only entries needed. Poison all other source rows.
        private = dict(kwargs)
        shadow_s = torch.full_like(states[:5], torch.nan, memory_format=torch.contiguous_format)
        shadow_c = torch.full_like(conv[:5], torch.nan, memory_format=torch.contiguous_format)
        shadow_c[1, :, column:column+3].copy_(conv[slots[0], :, column:column+3])
        shadow_s[accepted].copy_(states[slots[column]])
        shadow_o = torch.full_like(out, torch.nan)
        private.update(state_indices=ids.new_tensor([[1, 2, 3, 4]]), conv_state=shadow_c,
                       ssm_state=shadow_s, out=shadow_o)
        fn(**private)
        result = fn(**kwargs)
        if not (torch.equal(shadow_o, out) and torch.equal(shadow_c[1], conv[slots[0]])
                and torch.equal(shadow_s[1:5], states[slots])
                and shadow_s[0].isnan().all() and shadow_c[0].isnan().all()
                and shadow_s[1:].isfinite().all() and shadow_o.isfinite().all()):
            raise RuntimeError('GDN accepted-state replay mismatch')
        seen[accepted] += 1
        logger.info('Q4 rollback step=%d accepted=%d bitexact=out,conv,ssm null_untouched=1',
                    steps, accepted)
        return result

    return checked
