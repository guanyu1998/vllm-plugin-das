# SPDX-License-Identifier: Apache-2.0
"""Qwen4 main KV views for host-backed HMA; never silently repack the pool."""
import torch

from .qwen4_hisparse_plan import Role


def host_rows(cache, block_size, registered):
    """Convert Core [B,H,N,C] metadata with BLNHC storage to [B,N,H*C]."""
    if (cache.device.type != 'cpu' or cache.dtype != torch.uint8 or cache.ndim != 4
            or cache.shape[1:] != (2, block_size, 512)
            or cache.stride() != (block_size*1024, 512, 1024, 1)):
        raise ValueError('QSA expects physically contiguous BLNHC E5M2 host rows')
    if (registered is None or registered.device.type != 'cpu' or not registered.is_contiguous()
            or cache.data_ptr() < registered.data_ptr()
            or cache.data_ptr()+cache.nbytes > registered.data_ptr()+registered.nbytes):
        raise ValueError('QSA cache lies outside the registered host range')
    return cache.transpose(1, 2).view(cache.shape[0], block_size, 1024)


def bind(plan, layers, caches, tables, pool):
    """Adapt only the QSA source layers. All GPU views remain owned by Core."""
    from vllm.v1.hisparse.binding import bind_hisparse_kv_caches
    sources = {name for name,role in plan.roles.items() if role==Role.MAIN}
    page = plan.config.kv_cache_groups[0].kv_cache_spec.block_size
    if not sources or set(plan.config.kv_cache_groups[0].layer_names)!=sources:
        raise ValueError('QSA source group ownership changed')
    prepared = {name:host_rows(caches[name],page,pool.registered) for name in sources}
    for name, rows in prepared.items():
        if rows.size(0)!=plan.config.hisparse_host_num_blocks:
            raise ValueError('host block count changed')
        if layers[name].hisparse_cache.runtime.row_width != rows.size(2):
            raise ValueError('target runtime row width mismatch')
    caches.update(prepared)
    return bind_hisparse_kv_caches(forward_context=layers, kv_cache_config=plan.config,
                                   kv_caches=caches, block_tables=tables, host_pool=pool)


def write_target(handle, num_rows):
    """Views for either the E5M2 writer or fused QSA prepare, without a KV copy."""
    if handle.view is None or handle.slot_mapping is None:
        raise RuntimeError('QSA resident view not bound')
    cache, slots, active = handle.write_target(num_rows, handle.slot_mapping.numel())
    if (cache.dtype!=torch.uint8 or cache.ndim!=3 or cache.size(-1)!=1024
            or cache.stride()[1:]!=(1024,1) or active!=num_rows):
        raise ValueError('invalid main KV geometry or truncated QSA write')
    k,v = cache.unflatten(-1,(2,512)).chunk(2,dim=-1)
    return k,v,slots


def create_runtime(plan, device, max_num_reqs):
    """Use the HIP capacity validator only in this QSA constructor.

    No platform override, mutation of runtime globals, or changes to other
    models' checks. Refuse upstream drift instead of dropping validation.
    """
    from types import FunctionType
    from vllm.v1.hisparse.runtime import HiSparseRuntime
    if (device.type != 'cuda' or device.index is None or max_num_reqs <= 0
            or max_num_reqs > plan.max_num_reqs):
        raise ValueError('invalid HCU runtime device or request capacity')
    init = HiSparseRuntime.__init__
    check_name = '_check_residency_shared_memory'
    if (init.__closure__ or check_name not in init.__code__.co_names
            or check_name not in init.__globals__):
        raise RuntimeError('unsupported HiSparse runtime constructor')
    plan.check_device(device.index)  # load provider before Core tests for registration

    def validate(target, config):
        if target != device or config is not plan.runtime:
            raise ValueError('unexpected runtime configuration')
        plan.check_device(target.index)

    local_init = FunctionType(init.__code__, init.__globals__ | {check_name: validate},
                              init.__name__, init.__defaults__)
    local_init.__kwdefaults__ = init.__kwdefaults__
    rt = HiSparseRuntime.__new__(HiSparseRuntime)
    steps = plan.runtime.max_union_rows // plan.runtime.top_k
    local_init(rt, plan.runtime, max_num_reqs, 1024, torch.uint8, device,
               max_swap_rows=steps * max_num_reqs)
    return rt


def resolve_rows(handle, logical, requests, valid_rows):
    """Resolve a leader's one- or multi-row selection without altering decode_batch."""
    rt = handle.runtime
    if (not rt.is_group_leader or rt.index_group.followers or handle.source_block_table is None
            or handle.view is None or handle.view.block_size != rt.hot.block_size
            or handle.view.cache.data_ptr() != rt.hot.cache.data_ptr()
            or handle.view.cache.stride() != rt.hot.cache.stride()):
        raise ValueError('QSA needs an independent leader with co-owned resident and hot slabs')
    if (logical.ndim != 2 or logical.size(1) != 2051 or not logical.is_contiguous()
            or logical.dtype != torch.int32 or not 0 < len(logical) <= rt.max_swap_rows
            or requests.shape != (len(logical),) or requests.dtype != torch.int32
            or valid_rows.shape != (1,) or valid_rows.dtype != torch.int32
            or not (logical.device == requests.device == valid_rows.device == rt.device)):
        raise ValueError('invalid QSA index buffer, request IDs or valid row count')
    return handle.swap_in(requests, handle.source_block_table, logical,
                          block_size=rt.hot.block_size, num_valid_rows=valid_rows,
                          return_valid_counts=True)
