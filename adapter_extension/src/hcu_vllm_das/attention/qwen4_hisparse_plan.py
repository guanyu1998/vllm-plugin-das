# SPDX-License-Identifier: Apache-2.0
"""Qwen4-only HiSparse group planning for vLLM 0.33; no global registrations.

Use explicit QSA ownership. FullAttentionSpec is not an MLA and the compressed
indexer's MLAAttentionSpec is not a source of transferable K/V rows.
"""
from dataclasses import dataclass
from enum import Enum
from typing import Any

import torch


class Role(Enum):
    MAIN = 'qsa_kv'
    INDEX = 'compressed_index'
    RING = 'raw_ring'
    GDN = 'gdn'
    PLE = 'ple'


@dataclass(frozen=True)
class Plan:
    config: Any
    runtime: Any
    host_bytes_per_rank: int
    gpu_bytes_per_rank: int
    hot_blocks_per_request: int
    roles: dict[str, Role]
    replicas: int
    max_num_reqs: int

    @property
    def host_bytes(self):
        return self.host_bytes_per_rank * self.replicas

    def check_device(self, device):
        from hcu_adapter.kernels.hisparse import validate_hisparse_residency_capacity
        if torch.cuda.get_device_properties(device).gcnArchName.split(':')[0] != 'gfx936':
            raise ValueError('Qwen4 E5M2 offload requires gfx936')
        validate_hisparse_residency_capacity(device, self.runtime.device_buffer_size,
                                             self.runtime.max_union_rows)


def _uniform(specs):
    from vllm.v1.kv_cache_interface import UniformTypeKVCacheSpecs
    group = UniformTypeKVCacheSpecs.from_specs(specs)
    if group is None:
        raise ValueError('inconsistent QSA layer specs')
    return group


def build_groups(cfg, specs, roles, *, before_layout=False):
    """Build mixed QSA groups before the HCU memory profile.

    Requires an explicit owner for each cache. The caller must not install a
    partial plan for the worker; with no owners this returns control to Core.
    """
    if not roles or cfg.attention_config.hisparse_config is None:
        return None
    from vllm.config import CUDAGraphMode
    from vllm.v1.hisparse.layout import (
        HISPARSE_HOT_SUFFIX, HISPARSE_RESIDENT_SUFFIX,
    )
    from vllm.v1.hisparse.runtime import ResolvedHiSparseConfig
    from vllm.v1.kv_cache_interface import (
        CircularBufferSpec, FullAttentionSpec, HiSparseHotSpec, HiSparseResidentSpec,
        KVCacheGroupRole, KVCacheGroupSpec, MLAAttentionSpec, MambaSpec,
    )
    from vllm.v1.kv_cache_layout import KVCacheLayout
    pc, sc = cfg.parallel_config, cfg.scheduler_config
    if (not cfg.use_v2_model_runner or not sc.scheduler_reserve_full_isl
            or sc.disable_hybrid_kv_cache_manager or cfg.compilation_config.cudagraph_mode == CUDAGraphMode.FULL):
        raise ValueError('QSA offload requires MRv2, HMA, full ISL reservation and a non-FULL-only graph mode')
    if (pc.tensor_parallel_size, pc.pipeline_parallel_size, pc.decode_context_parallel_size,
            pc.prefill_context_parallel_size) != (1, 1, 1, 1) or pc.data_parallel_size not in (1, 2):
        raise ValueError('unsupported QSA parallel topology')
    if ((not before_layout and cfg.cache_config.get_resolved_kv_cache_layout() is not KVCacheLayout.BLNHC)
            or cfg.cache_config.cache_dtype != 'fp8_e5m2'):
        raise ValueError('requires BLNHC E5M2 cache')
    if roles.keys() != specs.keys() or not all(isinstance(r, Role) for r in roles.values()):
        raise ValueError('missing, extra or unknown cache role')
    sources = {name: spec for name, spec in specs.items() if roles[name] == Role.MAIN}
    indices = {name: spec for name, spec in specs.items() if roles[name] == Role.INDEX}
    rings = {name: spec for name, spec in specs.items() if roles[name] == Role.RING}
    if (not sources or indices.keys() != {name.removesuffix('.attn')+'.indexer.compressed_key_cache' for name in sources}
            or rings.keys() != {name.removesuffix('.attn')+'.indexer.raw_key_cache' for name in sources}):
        raise ValueError('each QSA main layer must own exactly one compressed key and one ring')
    page = cfg.cache_config.block_size
    if page <= 0 or page % 4:
        raise ValueError('invalid QSA block size')
    runtime = ResolvedHiSparseConfig.from_vllm_config(cfg, 2051, page)
    if runtime is None or not runtime.eager_host_mirror:
        raise ValueError('QSA requires eager host mirror')
    steps = runtime.max_union_rows // 2051 - 1
    if steps not in (0, 1, 3):
        raise ValueError('unsupported verification width')
    ring = (4 + steps + 3) // 4 * 4
    for name, spec in specs.items():
        role = roles[name]
        if role == Role.MAIN:
            valid = (type(spec) is FullAttentionSpec and spec.block_size == page and spec.dtype == torch.uint8
                     and (spec.num_kv_heads, spec.head_size, spec.head_size_v) == (2, 256, 256)
                     and spec.unpadded_page_size_bytes == page*1024 and not spec.sliding_window
                     and not spec.attention_chunk_size and not spec.non_causal)
        elif role == Role.INDEX:
            valid = (type(spec) is MLAAttentionSpec and spec.dtype == torch.bfloat16
                     and spec.num_kv_heads == 1 and spec.head_size == 128
                     and spec.block_size == page and spec.tokens_per_state == 4)
        elif role == Role.RING:
            valid = (isinstance(spec, CircularBufferSpec) and spec.block_size == ring and page % ring == 0
                     and spec.dtype == torch.bfloat16 and spec.num_kv_heads == 1)
        else:
            valid = isinstance(spec, MambaSpec) and spec.tp_replicated == (role == Role.PLE)
        if not valid:
            raise ValueError(f'incompatible QSA cache role {role.value} for {name}')
    hot = (runtime.device_buffer_size+page-1)//page
    groups = [KVCacheGroupSpec(list(sources), _uniform(sources), host_resident=True,
                               role=KVCacheGroupRole.HISPARSE_SOURCE),
              KVCacheGroupSpec(list(indices), _uniform(indices), role=KVCacheGroupRole.HISPARSE_INDEXER)]
    # Separate derived groups: layers with unrelated selections do not own the
    # same hot block table. The device slab is shared, not one slab per group.
    for suffix in (HISPARSE_RESIDENT_SUFFIX, HISPARSE_HOT_SUFFIX):
        for name, spec in sources.items():
            layer = name+suffix
            if layer in specs:
                raise ValueError('derived QSA cache name already exists')
            size = spec.page_size_bytes
            derived = (HiSparseResidentSpec(block_size=page, page_size=size)
                       if suffix == HISPARSE_RESIDENT_SUFFIX else
                       HiSparseHotSpec(block_size=page, page_size=size, blocks_per_request=hot))
            groups.append(KVCacheGroupSpec([layer], derived, enable_kv_transfer=False))
    for name, spec in specs.items():
        if roles[name] in (Role.RING, Role.GDN, Role.PLE):
            groups.append(KVCacheGroupSpec([name],spec))
    return groups, runtime, hot


def build_plan(cfg, specs, roles, *, gpu_bytes, host_bytes):
    """Size a standalone plan with explicit per-rank byte budgets."""
    from vllm.v1.hisparse.layout import get_hisparse_kv_cache_config
    built = build_groups(cfg, specs, roles)
    if built is None:
        return None
    groups, runtime, hot = built
    pc, sc = cfg.parallel_config, cfg.scheduler_config
    sources = groups[0].layer_names
    result = get_hisparse_kv_cache_config(cfg, groups, gpu_bytes, host_bytes)
    host = [t for t in result.kv_cache_tensors if t.host_resident]
    gpu = [t for t in result.kv_cache_tensors if not t.host_resident]
    actual_host = result.hisparse_host_num_blocks * result.hisparse_host_block_stride
    if not host or max(t.size for t in host) > actual_host or actual_host > host_bytes:
        raise ValueError('host pool page stride exceeds budget')
    actual_gpu = max(t.size for t in gpu)
    minimum = 1 + len(sources)*hot*sc.max_num_seqs
    if actual_gpu > gpu_bytes or result.num_blocks <= minimum:
        raise ValueError('device pool cannot reserve hot blocks plus resident pages')
    return Plan(result, runtime, actual_host, actual_gpu, hot, dict(roles), pc.data_parallel_size, sc.max_num_seqs)
