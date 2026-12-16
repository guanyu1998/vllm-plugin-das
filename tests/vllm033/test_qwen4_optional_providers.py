# SPDX-License-Identifier: Apache-2.0
"""Control-path isolation: missing or rejected providers never launch a kernel."""
from contextlib import contextmanager

import pytest

from hcu_vllm_das import qwen4_profile_ranges


def test_profile_does_not_double_wrap_or_swallow_error():
    log = []
    @contextmanager
    def record(label):
        log.append(label)
        try:
            yield
        finally:
            log.append('close')
    class ModelCudaGraphManager:
        def run(self, desc):
            raise LookupError('sentinel')
    for _ in range(2):
        qwen4_profile_ranges._instrument(ModelCudaGraphManager, 'run',
                                          qwen4_profile_ranges._graph_name, record)
    with pytest.raises(LookupError, match='sentinel'):
        ModelCudaGraphManager().run(SimpleNamespace(num_tokens=128))
    assert log == ['qwen4::target:rows=128', 'close']
