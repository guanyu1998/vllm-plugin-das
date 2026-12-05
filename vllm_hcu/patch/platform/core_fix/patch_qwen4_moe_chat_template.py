# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Expose the Qwen4 checkpoint's compatibility template to vLLM's renderer."""

from pathlib import Path
from types import ModuleType

from ._common import PatchCompatibilityError, load_exact_module

TARGET_MODULE = "vllm.transformers_utils.chat_templates.registry"
PATCH_ID = "platform.core_fix.qwen4_moe.chat_template"
TARGETS = (f"{TARGET_MODULE}._MODEL_TYPE_TO_CHAT_TEMPLATE_FALLBACK",)


def _checkpoint_template(tokenizer_name_or_path: str) -> Path | None:
    path = Path(tokenizer_name_or_path) / "tokenizer-compat" / "chat_template.jinja"
    return path if path.is_file() else None


def apply_to_module(module: ModuleType) -> None:
    target = load_exact_module(TARGET_MODULE, module)
    registry = getattr(target, "_MODEL_TYPE_TO_CHAT_TEMPLATE_FALLBACK", None)
    if not isinstance(registry, dict):
        raise PatchCompatibilityError(f"{TARGETS[0]} must be a dictionary")

    # The renderer uses this fallback for template metadata. Tokenization still
    # dispatches to the checkpoint's native apply_chat_template implementation.
    for model_type in ("qwen4_exp", "qwen4_exp_text"):
        registry.setdefault(model_type, _checkpoint_template)
