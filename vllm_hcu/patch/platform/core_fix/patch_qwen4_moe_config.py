# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Register Qwen4 MoE checkpoint names on the paired vLLM config loader."""

from types import ModuleType

from ._common import PatchCompatibilityError, load_exact_module

TARGET_MODULE = "vllm.transformers_utils.config"
PATCH_ID = "platform.core_fix.qwen4_moe.config_registry"
TARGETS = (
    f"{TARGET_MODULE}._CONFIG_REGISTRY",
    "vllm.transformers_utils.configs._CLASS_TO_MODULE",
)
_MODEL_CONFIGS = {
    "qwen4_moe": "Qwen4MoeConfig",
    "qwen4_moe_text": "Qwen4MoeTextConfig",
}
_CONFIG_MODULE = "vllm_hcu.models.qwen4_exp.checkpoint_config"


def apply_to_module(module: ModuleType) -> bool:
    from vllm.transformers_utils import configs

    target = load_exact_module(TARGET_MODULE, module)
    registry = getattr(target, "_CONFIG_REGISTRY", None)
    exports = getattr(configs, "_CLASS_TO_MODULE", None)
    if not isinstance(registry, dict):
        raise PatchCompatibilityError(f"{TARGETS[0]} must be a dictionary")
    if not isinstance(exports, dict):
        raise PatchCompatibilityError(f"{TARGETS[1]} must be a dictionary")

    # Keep the config imports lazy. Loading HCU model classes here would
    # re-enter vllm.config before ModelConfig has finished importing.
    applied = False
    for model_type, class_name in _MODEL_CONFIGS.items():
        if model_type not in registry:
            exports[class_name] = _CONFIG_MODULE
            registry[model_type] = class_name
            applied = True
    return applied
