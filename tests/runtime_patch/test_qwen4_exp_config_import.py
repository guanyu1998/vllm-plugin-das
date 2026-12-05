# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Regression coverage for Qwen4-Exp's lazy package import order."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path


def test_qwen4_exp_config_import_after_hcu_platform_activation() -> None:
    env = os.environ.copy()
    env["VLLM_PLUGINS"] = "hcu"
    code = """
import importlib

from vllm.platforms import current_platform
from vllm_hcu.patch.worker import prepare_worker_patches

assert current_platform.device_type
prepare_worker_patches()
config_module = importlib.import_module(
    "vllm.transformers_utils.configs.qwen4_exp"
)
assert config_module.Qwen4ExpTextConfig is not None
"""
    result = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )

    assert result.returncode == 0, result.stdout + result.stderr


def test_qwen4_moe_checkpoint_uses_native_config_and_mtp(tmp_path: Path) -> None:
    checkpoint = {
        "model_type": "qwen4_moe",
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "text_config": {
            "model_type": "qwen4_moe_text",
            "mtp_num_hidden_layers": 1,
            "split_ngram_parts": 128,
        },
        "vision_config": {"model_type": "qwen4_moe_vision"},
    }
    (tmp_path / "config.json").write_text(json.dumps(checkpoint), encoding="utf-8")
    template = tmp_path / "tokenizer-compat" / "chat_template.jinja"
    template.parent.mkdir()
    template.write_text("{{ messages }}", encoding="utf-8")
    env = os.environ.copy()
    env["VLLM_PLUGINS"] = "hcu"
    code = """
import copy
import sys
from pathlib import Path

from vllm.engine.arg_utils import EngineArgs  # use the serve CLI's import order
from transformers import AutoConfig
from vllm.platforms import current_platform
from vllm.config.speculative import SpeculativeConfig
from vllm.transformers_utils.chat_templates.registry import (
    get_chat_template_fallback_path,
)
from vllm.transformers_utils.config import get_config
from vllm.transformers_utils.configs.qwen4_exp import (
    Qwen4ExpConfig, Qwen4ExpTextConfig, Qwen4ExpVisionConfig,
)

assert EngineArgs and current_platform.device_type
config = get_config(sys.argv[1], trust_remote_code=True)
assert type(config) is Qwen4ExpConfig
assert type(config.text_config) is Qwen4ExpTextConfig
assert type(config.vision_config) is Qwen4ExpVisionConfig
assert config.architectures == ["Qwen4ExpForConditionalGeneration"]
assert config.text_config.split_ngram_parts == 128
assert type(AutoConfig.from_pretrained(sys.argv[1])) is Qwen4ExpConfig
assert get_chat_template_fallback_path(config.model_type, sys.argv[1]) == (
    Path(sys.argv[1]) / "tokenizer-compat" / "chat_template.jinja"
)
assert get_chat_template_fallback_path(config.model_type, sys.argv[1] + "/other") is None
assert Qwen4ExpConfig.model_type == "qwen4_exp"
assert Qwen4ExpTextConfig.model_type == "qwen4_exp_text"
draft = SpeculativeConfig.hf_config_override(copy.deepcopy(config))
assert draft.model_type == "qwen4_exp_mtp"
assert draft.architectures == ["Qwen4ExpMTP"]
assert draft.n_predict == 1
"""
    result = subprocess.run(
        [sys.executable, "-c", code, str(tmp_path)],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )

    assert result.returncode == 0, result.stdout + result.stderr
