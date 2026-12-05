# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Load Qwen4 MoE checkpoint metadata with the paired Qwen4Exp implementation."""

from vllm.transformers_utils.configs.qwen4_exp import Qwen4ExpConfig, Qwen4ExpTextConfig

_ARCHITECTURES = {
    "Qwen4MoeForConditionalGeneration": "Qwen4ExpForConditionalGeneration",
    "Qwen4MoeForCausalLM": "Qwen4ExpForCausalLM",
}


def _normalize(config_dict, model_type):
    config_dict = {**config_dict, "model_type": model_type}
    if architectures := config_dict.get("architectures"):
        config_dict["architectures"] = [
            _ARCHITECTURES.get(name, name) for name in architectures
        ]
    return config_dict


class Qwen4MoeConfig(Qwen4ExpConfig):
    model_type = "qwen4_moe"

    @classmethod
    def from_dict(cls, config_dict, **kwargs):
        config_dict = _normalize(config_dict, Qwen4ExpConfig.model_type)
        for key, config_class in Qwen4ExpConfig.sub_configs.items():
            if isinstance(sub_config := config_dict.get(key), dict):
                config_dict[key] = _normalize(sub_config, config_class.model_type)
        # Return the native config so architecture selection and MTP dispatch
        # both see the Qwen4Exp names used by the paired vLLM.
        return Qwen4ExpConfig.from_dict(config_dict, **kwargs)


class Qwen4MoeTextConfig(Qwen4ExpTextConfig):
    model_type = "qwen4_moe_text"

    @classmethod
    def from_dict(cls, config_dict, **kwargs):
        return Qwen4ExpTextConfig.from_dict(
            _normalize(config_dict, Qwen4ExpTextConfig.model_type), **kwargs
        )
