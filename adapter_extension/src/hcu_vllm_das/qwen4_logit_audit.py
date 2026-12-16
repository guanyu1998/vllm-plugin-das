# SPDX-License-Identifier: Apache-2.0
"""Test-only first-token logit capture. One dedicated TP1 server, one synthetic prompt."""
from functools import wraps
import os
from pathlib import Path
import re


def install():
    import numpy as np
    import torch
    from vllm.models.qwen4_exp.amd.model import Qwen4ExpForCausalLM

    original = Qwen4ExpForCausalLM.compute_logits
    if getattr(original, '_q4_logit_audit', False):
        return
    folder = Path.cwd()
    if not (folder.name.startswith(('single_tight_logits', 'single_off_logits'))
            and os.getenv('QWEN4_DP_SIZE') == '1' and os.getenv('QWEN4_TP_SIZE') == '1'
            and os.getenv('QWEN4_DECODE_GRAPH') == '0' and os.getenv('HOST') == '127.0.0.1'):
        raise ValueError('logit audit requires dedicated TP1 eager fixture')
    request = folder / 'logits.request'

    @wraps(original)
    def save(self, hidden_states):
        scores = original(self, hidden_states)
        if scores is None or torch.cuda.is_current_stream_capturing() or not request.is_file():
            return scores
        key = request.read_text().strip()
        if not re.fullmatch(r'(256|4307|8193|32768|60000)-[012]', key):
            raise ValueError('unexpected logit probe key')
        if scores.ndim != 2 or scores.size(0) != 1:
            raise ValueError('single prompt probe received a batch')
        # A chunked prompt can produce multiple calls. Keep the last before
        # the single-token API completion and check argmax on the client.
        target = folder / f'logits-{key}.npy'
        tmp = target.with_suffix('.tmp')
        with tmp.open('xb') as f:
            np.save(f, scores[0].detach().float().cpu().numpy(), allow_pickle=False)
        tmp.replace(target)
        return scores

    save._q4_logit_audit = True
    Qwen4ExpForCausalLM.compute_logits = save
