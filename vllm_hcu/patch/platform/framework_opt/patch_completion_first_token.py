# SPDX-License-Identifier: Apache-2.0
"""Acknowledge first-token continuation on the decoder's first SSE output."""

from __future__ import annotations

import functools
import json
from types import ModuleType

from vllm_hcu.first_token import FIRST_TOKEN_KEY, handoff_params

from ._common import (
    PatchCompatibilityError,
    load_exact_module,
    require_callable,
    require_class,
    require_signature_prefix,
)

TARGET_MODULE = "vllm.entrypoints.openai.completion.serving"
PATCH_ID = "platform.framework_opt.completion_first_token"
TARGETS = (f"{TARGET_MODULE}.OpenAIServingCompletion.completion_stream_generator",)
_MARKER = "_vllm_hcu_first_token_stream_applied"
_WRAPPER = "_vllm_hcu_first_token_stream_wrapper"


def apply_to_module(module: ModuleType) -> bool:
    target = load_exact_module(TARGET_MODULE, module)
    serving = require_class(target, "OpenAIServingCompletion", TARGET_MODULE)
    original = require_callable(serving, "completion_stream_generator", TARGETS[0])
    if getattr(serving, _MARKER, False):
        if not getattr(original, _WRAPPER, False):
            raise PatchCompatibilityError("HCU completion first-token marker is stale")
        return False
    require_signature_prefix(
        original, TARGETS[0], ("self", "request", "engine_inputs", "result_generator")
    )

    @functools.wraps(original)
    async def stream(self, request, *args, **kwargs):
        params = request.kv_transfer_params
        handoff = handoff_params(params)
        pending_ack = handoff is not None and params.get("do_remote_prefill")
        chunks = original(self, request, *args, **kwargs)
        try:
            async for chunk in chunks:
                if (
                    pending_ack
                    and chunk.startswith("data: ")
                    and chunk[6:].strip() != "[DONE]"
                ):
                    payload = json.loads(chunk[6:])
                    if payload.get("choices"):
                        payload[FIRST_TOKEN_KEY] = {
                            key: handoff[key]
                            for key in ("version", "token_id", "prompt_tokens")
                        }
                        chunk = (
                            "data: " + json.dumps(payload, ensure_ascii=False) + "\n\n"
                        )
                        pending_ack = False
                yield chunk
        finally:
            await chunks.aclose()

    setattr(stream, _WRAPPER, True)
    serving.completion_stream_generator = stream
    setattr(serving, _MARKER, True)
    return True


def apply(module: ModuleType | None = None) -> bool:
    return apply_to_module(load_exact_module(TARGET_MODULE, module))


__all__ = ["PATCH_ID", "TARGETS", "TARGET_MODULE", "apply", "apply_to_module"]
