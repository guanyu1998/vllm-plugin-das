# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Opt-in EngineCore-only DP prefill admission adapter."""

from __future__ import annotations

import functools
import os
from types import ModuleType

from vllm_hcu.platforms import envs as henvs

from ._common import (already_applied, load_exact_module, require_callable,
                      require_class, require_signature_prefix)

TARGET_MODULE = "vllm.v1.engine.core"
PATCH_ID = "platform.framework_opt.prefill_delayer"
TARGETS = (f"{TARGET_MODULE}.DPEngineCoreProc.__init__",)
_MARKER = "_vllm_hcu_prefill_delayer_applied"
_WRAPPER = "_vllm_hcu_prefill_delayer_wrapper"


def supported_config(config):
    transfer = getattr(config, "kv_transfer_config", None)
    if getattr(transfer, "kv_role", None) != "kv_producer":
        return False
    parallel = config.parallel_config
    return (
        parallel.enable_expert_parallel and parallel.data_parallel_size > 1
        and parallel.all2all_backend in (
            "allgather_reducescatter", "deepep_high_throughput"
        )
        and not parallel.enable_dbo
        and not getattr(parallel, "enable_eplb", False)
        and all(getattr(parallel, field, 1) == 1 for field in (
            "tensor_parallel_size", "pipeline_parallel_size",
            "prefill_context_parallel_size", "decode_context_parallel_size"))
        and config.scheduler_config.prefill_schedule_interval == 1
        and config.use_v2_model_runner
    )


def apply_to_module(module: ModuleType) -> bool:
    target = load_exact_module(TARGET_MODULE, module)
    proc = require_class(target, "DPEngineCoreProc", TARGETS[0])
    if already_applied(target, _MARKER, ((proc, "__init__", _WRAPPER),)):
        return False
    original = require_callable(proc, "__init__", TARGETS[0])
    require_signature_prefix(original, TARGETS[0], ("self", "vllm_config"))

    @functools.wraps(original)
    def init(self, vllm_config, *args, **kwargs):
        enabled = henvs.VLLM_HCU_PREFILL_DELAYER
        role = getattr(vllm_config.kv_transfer_config, "kv_role", None)
        if enabled and role == "kv_producer" and not supported_config(vllm_config):
            raise ValueError(
                "HCU prefill delayer requires P-only TP/PP/PCP/DCP=1, DP>1, EP, "
                "all2all backend allgather_reducescatter or deepep_high_throughput, "
                "V2 runner, no DBO/EPLB, prefill interval=1"
            )
        result = original(self, vllm_config, *args, **kwargs)
        if enabled and supported_config(vllm_config):
            from vllm_hcu.v1.prefill_delayer import install

            install(self, henvs.VLLM_HCU_PREFILL_DELAYER_MAX_WAIT_MS,
                    os.getenv("VLLM_HCU_PREFILL_DELAYER_TRACE_DIR"))
        return result

    setattr(init, _WRAPPER, True)
    proc.__init__ = init
    setattr(target, _MARKER, True)
    return True


def apply(module: ModuleType | None = None) -> bool:
    return apply_to_module(load_exact_module(TARGET_MODULE, module))
