# SPDX-License-Identifier: Apache-2.0
"""Control-path isolation: missing or rejected providers never launch a kernel."""
import hashlib
from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch

from hcu_vllm_das import gdn_ck, qwen4_profile_ranges
from hcu_vllm_das.attention import qwen4_selector_ab


def test_provider_rejects_unknown_binary(tmp_path, monkeypatch):
    lib = tmp_path / 'trial.so'
    lib.write_bytes(b'unreviewed')
    monkeypatch.setattr(torch.ops, 'load_library', lambda *_: pytest.fail('unsafe load'))
    monkeypatch.delenv('DAS_QWEN4_SELECTOR_AB_LIBRARY', raising=False)
    orig = object()
    assert qwen4_selector_ab.resolve(orig) is orig
    monkeypatch.setenv('DAS_QWEN4_SELECTOR_AB_LIBRARY', str(lib))
    monkeypatch.setenv('DAS_QWEN4_SELECTOR_AB_SHA256', '0' * 64)
    with pytest.raises(ValueError, match='digest'):
        qwen4_selector_ab.resolve(orig)
    with pytest.raises(ValueError, match='SHA256'):
        gdn_ck._slot_provider(str(lib), '0' * 64)
    with pytest.raises(ValueError, match='absolute'):
        gdn_ck._slot_provider('relative.so', None)


def test_selector_small_shape_uses_vendor(tmp_path, monkeypatch):
    lib = tmp_path / 'base.so'
    lib.write_bytes(b'fixture')
    monkeypatch.setenv('DAS_QWEN4_SELECTOR_AB_LIBRARY', str(lib))
    monkeypatch.setenv('DAS_QWEN4_SELECTOR_AB_SHA256', hashlib.sha256(lib.read_bytes()).hexdigest())
    monkeypatch.setattr(torch.ops, 'load_library', lambda *_: None)
    op = SimpleNamespace(default=lambda *args: 'trial')
    monkeypatch.setattr(torch.ops, 'q4base', SimpleNamespace(select=op))
    select = qwen4_selector_ab.resolve(lambda *args, **kw: 'vendor')
    k = SimpleNamespace(shape=(1, 536, 1, 128))
    def invoke(n):
        return select(SimpleNamespace(shape=(n, 4, 128)), k, None, None, None, None,
                      2048, 4, out=None)
    assert invoke(127) == 'vendor'
    assert invoke(128) == 'trial'


def test_missing_slot_provider_before_dispatch(monkeypatch):
    import importlib
    def missing(name):
        raise ModuleNotFoundError(name=name)
    monkeypatch.setattr(importlib, 'import_module', missing)
    gdn_ck._slot_provider.cache_clear()
    try:
        assert gdn_ck._slot_provider('aiter', None) is None
    finally:
        gdn_ck._slot_provider.cache_clear()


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
