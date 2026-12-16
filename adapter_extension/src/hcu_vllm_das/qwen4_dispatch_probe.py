# SPDX-License-Identifier: Apache-2.0
"""Opt-in MRv2 QSA trace. Associate captured provider calls with actual DP replays."""
from collections import Counter
from contextvars import ContextVar
from functools import wraps
import time

from vllm.logger import init_logger

_active = ContextVar('qsa_target_capture', default=None)
_batch = ContextVar('qsa_scheduled_rows', default=None)
logger = init_logger('vllm.hcu.qwen4.dispatch')


def install(install_fast):
    from vllm.models.qwen4_exp.amd.indexer_qsa import QSAIndexer
    from vllm.v1.worker.gpu.cudagraph_utils import CudaGraphManager, ModelCudaGraphManager
    from vllm.v1.worker.gpu.kv_connector import ActiveKVConnector

    before = QSAIndexer._select
    capture = CudaGraphManager.capture
    if getattr(capture, '_qsa_probe', False):
        return

    @wraps(before)
    def fallback(indexer, query, metadata, out):
        result = before(indexer, query, metadata, out)
        receipt = _active.get()
        if receipt is not None:
            receipt['vendor' if getattr(indexer, '_hcu_qsa_selector', None) else 'other'] += 1
        return result

    QSAIndexer._select = fallback
    install_fast()
    actual = QSAIndexer._select
    if not getattr(actual, '_hcu_fast_qsa_select', False):
        raise RuntimeError('selector probe requires the fast QSA wrapper')

    @wraps(actual)
    def provider(indexer, query, metadata, out):
        receipt = _active.get()
        if receipt is None:
            return actual(indexer, query, metadata, out)
        old = receipt.total()
        result = actual(indexer, query, metadata, out)
        if receipt.total() == old:
            receipt['fast'] += 1
        return result

    @wraps(capture)
    def measured(manager, create_forward_fn, progress_bar_desc):
        if not isinstance(manager, ModelCudaGraphManager):
            return capture(manager, create_forward_fn, progress_bar_desc)
        manager._q4_providers = {}

        def make(desc, warmup):
            forward = create_forward_fn(desc, warmup=warmup)
            if warmup:
                return forward

            def run(mode):
                receipt = Counter()
                token = _active.set(receipt)
                try:
                    result = forward(mode)
                    manager._q4_providers[desc] = receipt
                    return result
                finally:
                    _active.reset(token)
            return run

        result = capture(manager, make, progress_bar_desc)
        for desc, receipt in manager._q4_providers.items():
            logger.info('QSA_BUCKET rows=%d providers=%s', desc.num_tokens, dict(receipt))
        return result

    pre = ActiveKVConnector.pre_forward
    replay = CudaGraphManager.run_fullgraph

    @wraps(pre)
    def mark(connector, scheduler_output, input_batch=None, *args, **kwargs):
        result = pre(connector, scheduler_output, input_batch, *args, **kwargs)
        _batch.set(None if input_batch is None or connector._disabled else
                   (int(input_batch.num_tokens), len(input_batch.req_ids)))
        return result

    @wraps(replay)
    def run(manager, desc):
        result = replay(manager, desc)
        if isinstance(manager, ModelCudaGraphManager):
            n, r = _batch.get() or (-1, -1)
            _batch.set(None)
            receipt = manager._q4_providers.get(desc, Counter())
            i = getattr(manager, '_q4_calls', 0)
            if i % 16 == 0:
                logger.info('QSA_REPLAY t=%d step=%d real=%d req=%d bucket=%d fast=%d vendor=%d other=%d',
                            time.time_ns(), i, n, r, desc.num_tokens, receipt['fast'], receipt['vendor'], receipt['other'])
            manager._q4_calls = i + 1
        return result

    measured._qsa_probe = True
    QSAIndexer._select = provider
    CudaGraphManager.capture = measured
    ActiveKVConnector.pre_forward = mark
    CudaGraphManager.run_fullgraph = run
