# SPDX-License-Identifier: Apache-2.0
"""Qwen4 PCP cache blocks cover full contexts, including state/side caches."""

import functools
import inspect
from types import ModuleType

from ._common import load_exact_module, require_callable, require_class
from vllm_hcu.v1.qwen4_pcp_config import is_qwen4_pcp

TARGET_MODULE = "vllm.v1.core.kv_cache_coordinator"
PATCH_ID = "platform.framework_opt.qwen4_pcp_hybrid_cache"
TARGETS = (f"{TARGET_MODULE}.HybridKVCacheCoordinator.__init__",)
_OWNER = "_hcu_qwen4_pcp_replicated_width"
_MARKER = "_hcu_qwen4_pcp_hybrid_cache"


def mark_qwen4_cache_ownership(cache, config):
    if hasattr(cache, _OWNER):
        delattr(cache, _OWNER)
    if is_qwen4_pcp(config):
        setattr(cache, _OWNER, config.parallel_config.prefill_context_parallel_size)


def apply_to_module(module: ModuleType) -> bool:
    owner = load_exact_module(TARGET_MODULE, module)
    cls = require_class(owner, "HybridKVCacheCoordinator", TARGETS[0])
    original = require_callable(cls, "__init__", TARGETS[0])
    if getattr(original, _MARKER, False):
        return False
    signature = inspect.signature(original)

    @functools.wraps(original)
    def initialize(*args, **kwargs):
        bound = signature.bind(*args, **kwargs)
        bound.apply_defaults()
        cache = bound.arguments["kv_cache_config"]
        size = getattr(cache, _OWNER, None)
        if size is not None:
            # MRV2's scheduler already passes logical PCP1 in this snapshot.
            # Other callers may pass the physical group width explicitly.
            if bound.arguments["pcp_world_size"] not in (1, size):
                raise ValueError("Qwen4 cache ownership/PCP width mismatch")
            if bound.arguments["dcp_world_size"] != 1:
                raise ValueError("Qwen4 replicated PCP caches require DCP1")
            bound.arguments["pcp_world_size"] = 1
        return original(*bound.args, **bound.kwargs)

    setattr(initialize, _MARKER, True)
    cls.__init__ = initialize
    return True


def apply(module: ModuleType | None = None) -> bool:
    return apply_to_module(load_exact_module(TARGET_MODULE, module))
