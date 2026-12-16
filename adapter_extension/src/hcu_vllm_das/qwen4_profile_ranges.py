# SPDX-License-Identifier: Apache-2.0
"""Opt-in Qwen4 MRv2 ranges for profiling, with no device synchronization."""
from functools import wraps


def _instrument(owner, name, label, record):
    original = getattr(owner, name)
    if getattr(original, '_qwen4_profile_ranges', False):
        return

    @wraps(original)
    def traced(self, *args, **kwargs):
        with record(label(self, *args, **kwargs)):
            return original(self, *args, **kwargs)

    traced._qwen4_profile_ranges = True
    setattr(owner, name, traced)


def _graph_name(self, desc, *args, **kwargs):
    stage = {
        'ModelCudaGraphManager': 'target',
        'SpeculatorCudaGraphManager': 'native_mtp',
        'DFlashCudaGraphManager': 'dflash2',
    }.get(type(self).__name__, type(self).__name__)
    return f'qwen4::{stage}:rows={desc.num_tokens}'


def install():
    from torch.profiler import record_function
    from vllm.models.qwen4_exp.amd.model import Qwen4ExpForCausalLM
    from vllm.v1.worker.gpu.cudagraph_utils import CudaGraphManager
    from vllm.v1.worker.gpu.spec_decode.rejection_sampler import RejectionSampler

    _instrument(CudaGraphManager, 'run_fullgraph', _graph_name, record_function)
    _instrument(Qwen4ExpForCausalLM, 'compute_logits',
                lambda *_a, **_kw: 'qwen4::target_lm_head', record_function)
    _instrument(RejectionSampler, '__call__',
                lambda *_a, **_kw: 'qwen4::rejection', record_function)
