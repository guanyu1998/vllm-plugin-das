# SPDX-License-Identifier: Apache-2.0
"""Qwen4-only GDN head partitioning, without changing a process group."""

from __future__ import annotations

import functools
import inspect
from types import ModuleType

from vllm_hcu.v1.qwen4_pcp_config import qwen4_gdn_head_size
from ._common import load_exact_module, require_class, require_callable

TARGET_MODULE = "vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn"
PATCH_ID = "worker.core_fix.qwen4_gdn.pcp"
TARGETS = tuple(f"{TARGET_MODULE}.QwenGatedDeltaNetAttention.{name}" for name in (
    "__init__", "create_qkvz_proj", "create_ba_proj",
))
_MARKER = "_hcu_qwen4_gdn_pcp"


def apply_to_module(module: ModuleType) -> bool:
    module = load_exact_module(TARGET_MODULE, module)
    cls = require_class(module, "QwenGatedDeltaNetAttention", TARGETS[0])
    original = require_callable(cls, "__init__", TARGETS[0])
    if getattr(original, _MARKER, False):
        return False
    signature = inspect.signature(original)
    qkvz = cls.create_qkvz_proj
    ba = cls.create_ba_proj

    @functools.wraps(original)
    def initialize(self, *args, **kwargs):
        bound = signature.bind(self, *args, **kwargs)
        config = bound.arguments["vllm_config"]
        size = qwen4_gdn_head_size(config)
        self._qwen4_pcp_construct_heads = size
        original(self, *args, **kwargs)
        if size > 1:
            if self.gqa_interleaved_layout or self.disable_tp_for_ba_proj:
                raise ValueError("Qwen4 PCP requires non-interleaved native GDN projections")
            from vllm.distributed import get_pcp_group
            from vllm_hcu.model_executor.layers.qwen4_gdn_cp import finish_head_construction

            finish_head_construction(self, module, size, get_pcp_group().rank_in_group)

    def project_qkvz(self, hidden_size, key_dim, value_dim, quant_config, prefix):
        size = getattr(self, "_qwen4_pcp_construct_heads", 1)
        if size == 1:
            return qkvz(self, hidden_size, key_dim, value_dim, quant_config, prefix)
        from vllm.distributed import get_pcp_group
        from vllm_hcu.model_executor.layers.qwen4_gdn_cp import Qwen4HeadMergedLinear

        return Qwen4HeadMergedLinear(
            hidden_size, [key_dim, key_dim, value_dim, value_dim],
            head_size=size, head_rank=get_pcp_group().rank_in_group,
            bias=False, quant_config=quant_config, prefix=prefix,
        )

    def project_ba(self, hidden_size, num_v_heads, quant_config, prefix):
        size = getattr(self, "_qwen4_pcp_construct_heads", 1)
        if size == 1:
            return ba(self, hidden_size, num_v_heads, quant_config, prefix)
        from vllm.distributed import get_pcp_group
        from vllm_hcu.model_executor.layers.qwen4_gdn_cp import Qwen4HeadMergedLinear

        return Qwen4HeadMergedLinear(
            hidden_size, [num_v_heads, num_v_heads],
            head_size=size, head_rank=get_pcp_group().rank_in_group,
            bias=False, quant_config=quant_config, prefix=prefix,
        )

    setattr(initialize, _MARKER, True)
    cls.__init__ = initialize
    cls.create_qkvz_proj = project_qkvz
    cls.create_ba_proj = project_ba
    return True


def apply(module: ModuleType | None = None) -> bool:
    return apply_to_module(load_exact_module(TARGET_MODULE, module))
