# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Mooncake output tracing and priming for P-sampled first tokens."""

from __future__ import annotations

import functools
from types import ModuleType

from vllm_hcu.first_token import handoff_params, seed_output_state, seed_token
from vllm_hcu.platforms import envs as henvs

from ._common import (
    PatchCompatibilityError,
    load_exact_module,
    require_callable,
    require_class,
    require_signature_prefix,
)

TARGET_MODULE = "vllm.v1.engine.output_processor"
PATCH_ID = "platform.framework_opt.output_processor_ttft"
TARGETS = (
    f"{TARGET_MODULE}.OutputProcessor.process_outputs",
    f"{TARGET_MODULE}.OutputProcessor.add_request",
)
_MARKER = "_vllm_hcu_output_processor_ttft_applied"
_WRAPPER = "_vllm_hcu_output_processor_ttft_wrapper"


def apply_to_module(module: ModuleType) -> bool:
    target = load_exact_module(TARGET_MODULE, module)
    output_processor = require_class(
        target, "OutputProcessor", f"{TARGET_MODULE}.OutputProcessor"
    )
    process_outputs = require_callable(output_processor, "process_outputs", TARGETS[0])
    add_request = require_callable(output_processor, "add_request", TARGETS[1])
    if getattr(output_processor, _MARKER, False):
        if not all(
            getattr(method, _WRAPPER, False)
            for method in (process_outputs, add_request)
        ):
            raise PatchCompatibilityError(
                "HCU OutputProcessor TTFT marker is stale; restart the process"
            )
        return False
    require_signature_prefix(
        process_outputs,
        TARGETS[0],
        ("self", "engine_core_outputs", "engine_core_timestamp", "iteration_stats"),
    )
    require_signature_prefix(add_request, TARGETS[1], ("self", "request", "prompt"))

    @functools.wraps(add_request)
    def hcu_add_request(self, request, prompt, *args, **kwargs):
        params = (getattr(request.sampling_params, "extra_args", None) or {}).get(
            "kv_transfer_params"
        )
        handoff = handoff_params(params)
        token_id = None
        # Validate before EngineCore admission so malformed internal protocol
        # requests become API errors instead of crashing the scheduler process.
        if handoff is not None:
            from vllm import envs

            sampling = request.sampling_params
            if params.get("do_remote_decode") and sampling.max_tokens != 1:
                raise ValueError("HCU first-token producer requires max_tokens=1")
            if sampling.stop or sampling.logprobs is not None or request.resumable:
                raise ValueError("Unsupported HCU first-token sampling mode")
            if params.get("do_remote_prefill") and not handoff.get("release_only"):
                if not envs.VLLM_USE_V2_MODEL_RUNNER:
                    raise ValueError("HCU first-token handoff requires V2 model runner")
                if sampling.max_tokens <= 1:
                    raise ValueError("HCU first-token decode requires max_tokens > 1")
        if (
            handoff is not None
            and params.get("do_remote_prefill")
            and not handoff.get("release_only")
        ):
            token_id = seed_token(params, len(request.prompt_token_ids or []))
        result = add_request(self, request, prompt, *args, **kwargs)
        if token_id is not None:
            seed_output_state(self.request_states[request.request_id], token_id)
        return result

    @functools.wraps(process_outputs)
    def hcu_process_outputs(
        self,
        engine_core_outputs,
        engine_core_timestamp=None,
        iteration_stats=None,
    ):
        if henvs.VLLM_HCU_MOONCAKE_TTFT_TRACE:
            from vllm_hcu.distributed.kv_transfer.kv_connector.v1.mooncake.mooncake_connector import (
                log_ttft_event,
            )

            for output in engine_core_outputs:
                req_state = self.request_states.get(output.request_id)
                if req_state is not None and req_state.is_prefilling:
                    log_ttft_event(
                        "d_first_token",
                        req_id=output.request_id,
                        kv_params=output.kv_transfer_params,
                    )
        return process_outputs(
            self,
            engine_core_outputs,
            engine_core_timestamp,
            iteration_stats,
        )

    setattr(hcu_process_outputs, _WRAPPER, True)
    setattr(hcu_add_request, _WRAPPER, True)
    output_processor._vllm_hcu_original_add_request = add_request
    output_processor.add_request = hcu_add_request
    output_processor._vllm_hcu_original_process_outputs = process_outputs
    output_processor.process_outputs = hcu_process_outputs
    setattr(output_processor, _MARKER, True)
    return True


def apply(module: ModuleType | None = None) -> bool:
    return apply_to_module(load_exact_module(TARGET_MODULE, module))


__all__ = ["PATCH_ID", "TARGETS", "TARGET_MODULE", "apply", "apply_to_module"]
