# SPDX-License-Identifier: Apache-2.0
"""Bounded HIP event samples and graph node counts for isolated profiling runs."""
import ctypes as ct
import os
from collections import Counter, deque
from contextvars import ContextVar
from functools import wraps
from time import perf_counter_ns

from vllm.logger import init_logger

logger = init_logger('vllm.hcu.qwen4.graph_events')
_keep = ContextVar('qsa_graph_inspection', default=False)


def _nodes(graph):
    lib = ct.CDLL('libamdhip64.so')
    ptr = ct.c_void_p(graph.raw_cuda_graph())
    n = ct.c_size_t()
    if not ptr or lib.hipGraphGetNodes(ptr, None, ct.byref(n)) or not 0 < n.value < 100000:
        raise RuntimeError('invalid or missing HIP graph')
    nodes = (ct.c_void_p * n.value)()
    if lib.hipGraphGetNodes(ptr, nodes, ct.byref(n)):
        raise RuntimeError('cannot inspect HIP graph')
    counts = Counter()
    for node in nodes:
        kind = ct.c_int()
        if lib.hipGraphNodeGetType(ct.c_void_p(node), ct.byref(kind)):
            raise RuntimeError('cannot inspect HIP node type')
        counts[kind.value] += 1
    # The local HIP ABI defines type 0 as hipGraphNodeTypeKernel.
    return counts


def install():
    import torch
    from vllm.models.qwen4_exp.amd.model import Qwen4ExpForCausalLM
    from vllm.v1.worker.gpu.cudagraph_utils import CudaGraphManager
    from vllm.v1.worker.gpu.spec_decode.dflash.speculator import DFlashSpeculator
    from vllm.v1.worker.gpu.spec_decode.rejection_sampler import RejectionSampler
    from vllm.v1.worker.gpu.spec_decode.target_dependent_ar.speculator import TargetDependentARSpeculator

    capture = CudaGraphManager.capture
    if getattr(capture, '_q4_events', False):
        return
    if not torch.version.hip or os.environ.get('DAS_QWEN4_GRAPH_EVENTS') != '1':
        raise RuntimeError('requires explicit HIP trace opt-in')
    create = torch.cuda.CUDAGraph.__new__
    initialize = torch.cuda.CUDAGraph.__init__
    pending = deque()
    sequence = 0
    count = Counter()

    @wraps(create)
    def create_graph(cls, keep_graph=False):
        return create(cls, keep_graph or _keep.get())

    def init_graph(self, keep_graph=False):
        # In this HIP wheel the pybind constructor, not just __new__, owns
        # keep_graph. A live graph is required for hipGraphGetNodes.
        return initialize(self, keep_graph or _keep.get())

    @wraps(capture)
    def inspect(self, *args, **kwargs):
        token = _keep.set(True)
        try:
            result = capture(self, *args, **kwargs)
        finally:
            _keep.reset(token)
        for desc, graph in self.graphs.items():
            graph.instantiate()
            counts = _nodes(graph)
            logger.info('Q4TOPO manager=%s rows=%d nodes=%d kernels=%d types=%s',
                        type(self).__name__, desc.num_tokens, sum(counts.values()), counts[0], dict(counts))
        return result

    def measure(cls, method, stage):
        original = getattr(cls, method)

        @wraps(original)
        def measured(self, *args, **kwargs):
            nonlocal sequence
            if (_keep.get() or not torch.cuda.is_initialized()
                    or torch.cuda.is_current_stream_capturing()):
                return original(self, *args, **kwargs)
            label = stage
            if stage == 'graph':
                desc = args[0] if args else kwargs['desc']
                label = f'{type(self).__name__}:{desc.num_tokens}'
            # Drain only fully executed event pairs. Never insert a stream wait.
            while pending and pending[0][4].query():
                order, name, cpu, start, end = pending.popleft()
                logger.info('Q4TIME seq=%d stage=%s host_us=%.3f stream_us=%.3f',
                            order, name, cpu, start.elapsed_time(end) * 1000)
            count[label] += 1
            if count[label] <= 8 or count[label] > 88 or len(pending) >= 256:
                return original(self, *args, **kwargs)
            sequence += 1
            order = sequence
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record()
            t = perf_counter_ns()
            result = original(self, *args, **kwargs)
            host = (perf_counter_ns() - t) / 1000
            b.record()
            pending.append((order, label, host, a, b))
            return result

        setattr(cls, method, measured)

    inspect._q4_events = True
    torch.cuda.CUDAGraph.__new__ = staticmethod(create_graph)
    torch.cuda.CUDAGraph.__init__ = init_graph
    CudaGraphManager.capture = inspect
    measure(CudaGraphManager, 'run_fullgraph', 'graph')
    measure(TargetDependentARSpeculator, 'propose', 'native_propose')
    measure(DFlashSpeculator, 'propose', 'dflash_propose')
    measure(Qwen4ExpForCausalLM, 'compute_logits', 'target_lm')
    measure(RejectionSampler, '__call__', 'rejection')
