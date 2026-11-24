# SPDX-License-Identifier: Apache-2.0
"""Construct QSA with the full-cache contract supplied by the HCU PCP runner."""

from __future__ import annotations

import copy
import functools
from types import ModuleType

from vllm_hcu.v1.qwen4_pcp_config import is_qwen4_pcp
from ._common import load_exact_module, require_class, require_callable

TARGET_MODULE = "vllm.models.qwen4_exp.amd.qsa"
PATCH_ID = "worker.core_fix.qwen4_exp.pcp"
TARGETS = (f"{TARGET_MODULE}.Qwen4ExpQSAAttention.__init__",)
_MARKER = "_hcu_qwen4_pcp_init"


def apply_to_module(module: ModuleType) -> bool:
    owner = load_exact_module(TARGET_MODULE, module)
    cls = require_class(owner, "Qwen4ExpQSAAttention", TARGETS[0])
    original = require_callable(cls, "__init__", TARGETS[0])
    if getattr(original, _MARKER, False):
        return False

    @functools.wraps(original)
    def initialize(self, *, vllm_config, **kwargs):
        if not is_qwen4_pcp(vllm_config):
            return original(self, vllm_config=vllm_config, **kwargs)
        # The native owner receives full-cache metadata. Do not mutate the
        # shared configuration or the TP/PCP process groups during construction.
        local_config = copy.copy(vllm_config)
        local_config.parallel_config = copy.copy(vllm_config.parallel_config)
        local_config.parallel_config.prefill_context_parallel_size = 1
        original(self, vllm_config=local_config, **kwargs)
        from vllm_hcu.v1.qwen4_pcp import full_cache_backend

        self.attn_backend = full_cache_backend(self.attn_backend)
        self.impl.supports_pcp = True

    setattr(initialize, _MARKER, True)
    cls.__init__ = initialize
    return True


def apply(module: ModuleType | None = None) -> bool:
    return apply_to_module(load_exact_module(TARGET_MODULE, module))
