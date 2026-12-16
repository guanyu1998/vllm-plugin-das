# SPDX-License-Identifier: Apache-2.0
"""Explicit, process-local override for matched Qwen4 selector experiments."""
import hashlib
import os
from pathlib import Path

from vllm.logger import init_logger

logger = init_logger("vllm.hcu.qwen4_selector_ab")
_seen = set()


def resolve(vendor):
    library = os.environ.get('DAS_QWEN4_SELECTOR_AB_LIBRARY')
    if not library:
        return vendor
    path = Path(library)
    if not path.is_absolute() or path.name not in ('base.so', 'trial.so'):
        raise ValueError('expected an absolute path to base.so or trial.so')
    with path.open('rb') as f:
        digest = hashlib.file_digest(f, 'sha256').hexdigest()
    if digest != os.environ.get('DAS_QWEN4_SELECTOR_AB_SHA256'):
        raise ValueError('Qwen4 selector test library digest mismatch')
    import torch
    torch.ops.load_library(str(path))
    namespace = getattr(torch.ops, 'q4' + path.stem)
    op = namespace.select.default
    logger.info('Qwen4 selector A/B library=%s sha256=%s', path, digest)

    def select(q, k, bt, req, pos, lens, token_topk, compress_ratio, *, out, max_seq_len=None):
        if (q.shape[0] < 128 or q.shape[1:] != (4, 128) or k.shape[1] != 536
                or token_topk != 2048 or compress_ratio != 4):
            return vendor(q, k, bt, req, pos, lens, token_topk, compress_ratio,
                          out=out, max_seq_len=max_seq_len)
        result = op(q, k, bt, req, pos, lens, token_topk, compress_ratio,
                    max_seq_len, out, None, 128, False)
        if os.getenv('DAS_QWEN4_SELECTOR_AB_RECEIPTS') == '1':
            columns = bt.shape[1] * k.shape[1]
            if max_seq_len is not None:
                columns = min(columns, max_seq_len // compress_ratio)
            capturing = torch.cuda.is_current_stream_capturing()
            key = (path.stem, capturing, columns >= 8192, q.shape[0] == 128)
            if key not in _seen:
                logger.info('QSA_AB called=%s rows=%d columns=%d capture=%s',
                            path.stem, q.shape[0], columns, capturing)
                _seen.add(key)
        return result

    return select
