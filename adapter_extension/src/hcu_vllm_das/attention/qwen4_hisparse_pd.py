# SPDX-License-Identifier: Apache-2.0
"""Opt-in Qwen4 TP1 Mooncake handoff. The producer never allocates Host KV."""
from functools import wraps
import hashlib
import os

import torch
from vllm.logger import init_logger

from .qwen4_hisparse_plan import Role, _uniform

logger = init_logger('vllm.hcu.qwen4.pd')


def _rdma(config):
    return (config.get('kv_connector') == 'MooncakeConnector'
            and config.get('kv_connector_extra_config', {}).get('mooncake_protocol') == 'rdma')


def receiver(transfer):
    if (os.getenv('DAS_QWEN4_HISPARSE_PD') != 'decode'
            or getattr(transfer, 'kv_connector', None) != 'MultiConnector'
            or transfer.kv_role != 'kv_both'):
        return False
    children = transfer.kv_connector_extra_config.get('connectors', [])
    if (len(children) != 2 or children[0].get('kv_connector') != 'HiSparseConnector'
            or children[0].get('kv_role') != 'kv_both' or not _rdma(children[1])
            or children[1].get('kv_role') != 'kv_consumer'):
        raise ValueError('QSA PD requires HiSparseConnector and a Mooncake RDMA consumer')
    return True


def check_transport(cfg):
    role = os.environ['DAS_QWEN4_HISPARSE_PD']
    tc = cfg.kv_transfer_config
    expected = 'kv_producer' if role == 'prefill' else 'kv_consumer'
    if (role not in ('prefill', 'decode') or tc is None or tc.kv_role != expected
            or tc.kv_connector != 'MooncakeConnector'
            or tc.kv_connector_extra_config.get('mooncake_protocol') != 'rdma'
            or os.getenv('MC_DISABLE_HIP') != '1'
            or cfg.parallel_config.tensor_parallel_size != 1
            or cfg.parallel_config.pipeline_parallel_size != 1
            or cfg.parallel_config.data_parallel_size != 2
            or not cfg.parallel_config.enable_expert_parallel
            or cfg.cache_config.cache_dtype != 'fp8_e5m2'
            or cfg.cache_config.enable_prefix_caching
            or cfg.speculative_config is None or cfg.speculative_config.method != 'dflash'
            or cfg.speculative_config.num_speculative_tokens != 3):
        raise ValueError('QSA PD is limited to fixed TP1 DP2 EP2 E5M2 DMTP3 RDMA without APC')


def source_groups(cfg, specs):
    from vllm.v1.kv_cache_interface import KVCacheGroupSpec
    from .qwen4_hisparse_eager import _classify, _is_qsa

    if not _is_qsa(cfg) or cfg.attention_config.hisparse_config is not None:
        raise ValueError('QSA PD producer must be a non-offloaded Qwen4 model')
    check_transport(cfg)
    target = {n: s for n, s in sorted(specs.items()) if not s.is_draft}
    roles = _classify(target)
    groups = []
    for role in (Role.MAIN, Role.INDEX):
        layers = {n: s for n, s in target.items() if roles[n] == role}
        if len(layers) != 10 or any(s.block_size != 2144 for s in layers.values()):
            raise ValueError('unexpected QSA layer count or page size for PD')
        groups.append(KVCacheGroupSpec(list(layers), _uniform(layers)))
    groups.extend(KVCacheGroupSpec([n], s) for n, s in target.items()
                  if roles[n] not in (Role.MAIN, Role.INDEX))
    groups.extend(KVCacheGroupSpec([n], s) for n, s in sorted(specs.items()) if s.is_draft)
    return groups


def transfer_views(config, caches, specs, decode, registered=None):
    """Expose only transferable per-layer spans. No synthetic GPU pool on the wire.

    Arbitrary aliasing is valid between groups but not within a group. Sending
    an entire allocation row from P would overwrite unrelated layers on D. In
    particular the first draft and target page may alias on P but not on D.
    """
    names = config.transfer_group_index_by_layer
    if set(names) != set(specs) or not set(names).issubset(caches):
        raise ValueError('Mooncake layer map differs from QSA transfer groups')
    host_storage = None
    if registered is not None:
        # Core reserves a padding page before pinning an aligned subrange.
        # Mooncake registers entire storages, so expose precisely that subrange.
        if (not decode or not registered.is_cpu or not registered.is_contiguous()
                or registered.element_size() != 1):
            raise ValueError('invalid registered Host backing')
        base = registered.untyped_storage()
        start = registered.data_ptr() - base.data_ptr()
        host_storage = base[start:start + registered.nbytes]
        if host_storage.data_ptr() != registered.data_ptr() or host_storage.nbytes() != registered.nbytes:
            raise ValueError('Host storage slice must not allocate or resize')
    views = {}
    schema = []
    for t in config.kv_cache_tensors:
        for i, name in enumerate(t.layers):
            if name not in names:
                continue
            g = names[name]
            cache = caches[name]
            host = decode and g == 0
            storage = host_storage if host and host_storage is not None else cache.untyped_storage()
            offset = t.offset + i * t.layer_stride
            stride = t.block_stride
            size = specs[name].page_size_bytes
            count = config.num_blocks_of(t)
            # D's registered Host pool is LBNHC, not GPU BLNHC: the
            # second layer begins after all of the first layer's pages.
            end = offset + (count - 1) * stride + size
            layer_major = host and t.layer_stride == count * stride
            limit = offset % stride if layer_major and stride > 0 else offset
            if (name in views or t.host_resident != host or (cache.device.type == 'cpu') != host
                    or cache.device.type not in ('cpu', 'cuda') or min(count, size, stride) < 1
                    or offset < 0 or limit + size > stride
                    or (host and cache.data_ptr() - storage.data_ptr() != offset)
                    or end > storage.nbytes() or end > t.size):
                raise ValueError(f'unsafe QSA transfer span: {name} {offset=} {stride=} {size=} {count=} {end=} {host=}')
            views[name] = torch.empty(0, device=cache.device, dtype=torch.uint8).set_(
                storage, offset, (count, 1, 1, size), (stride, size, size, 1))
            schema.append((g, name, specs[name].block_size, size))
    if set(views) != set(names):
        raise ValueError('missing QSA transfer view')
    schema.sort()
    digest = hashlib.sha256(repr(schema).encode()).hexdigest()
    logger.info('QSA PD wire schema=%s layers=%d groups=%d host_layers=%d',
                digest, len(schema), len(config.transfer_groups), sum(v.is_cpu for v in views.values()))
    return {name: views[name] for _, name, _, _ in schema}


def install():
    from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.mooncake_connector import (
        MooncakeConnectorWorker as Worker,
    )
    from vllm.v1.core import kv_cache_planning as planning
    from vllm.v1.hisparse.coordinator import HiSparseCoordinator
    from .qwen4_hisparse_eager import _is_qsa

    register = Worker.register_kv_caches
    if getattr(register, '_qsa_pd', False):
        return
    original = planning.get_hisparse_kv_cache_groups
    send = Worker._send_blocks
    finish = HiSparseCoordinator.finish_host_import
    decode = os.environ['DAS_QWEN4_HISPARSE_PD'] == 'decode'

    @wraps(original)
    def groups(vllm_config, kv_cache_spec):
        if _is_qsa(vllm_config):
            return source_groups(vllm_config, kv_cache_spec)
        return original(vllm_config, kv_cache_spec)

    @wraps(register)
    def register_qsa(worker, kv_caches):
        cfg = worker.vllm_config
        if not _is_qsa(cfg):
            return register(worker, kv_caches)
        check_transport(cfg)
        if (cfg.cache_config.get_resolved_kv_cache_layout().name != 'BLNHC'
                or worker._physical_blocks_per_logical_kv_block != 1):
            raise ValueError('QSA PD requires BLNHC logical pages with no kernel split')
        registered = None
        if decode:
            source = worker.kv_cache_config.transfer_groups[0].layer_names[0]
            layer = cfg.compilation_config.static_forward_context[source]
            registered = layer.hisparse_cache.runtime.registered_host_pool
            if registered is None or registered.data_ptr() % 4096:
                raise ValueError('QSA PD requires the aligned pinned pool')
        views = transfer_views(worker.kv_cache_config, kv_caches, worker._layer_specs, decode, registered)
        return register(worker, views)

    @wraps(send)
    def send_qsa(worker, remote_session, src_ptrs, dst_ptrs, lengths):
        rc = send(worker, remote_session, src_ptrs, dst_ptrs, lengths)
        if _is_qsa(worker.vllm_config):
            logger.info('QSA PD transfer rc=%d bytes=%d descriptors=%d', rc, sum(lengths), len(lengths))
        return rc

    @wraps(finish)
    def finish_qsa(coordinator, request_id, *, failed):
        n = coordinator._pending_imports.get(request_id)
        result = finish(coordinator, request_id, failed=failed)
        if n is not None:
            logger.info('QSA PD import tokens=%d failed=%s', n, failed)
        return result

    register_qsa._qsa_pd = True
    Worker.register_kv_caches = register_qsa
    if decode:
        HiSparseCoordinator.finish_host_import = finish_qsa
    else:
        Worker._send_blocks = send_qsa
        planning.get_hisparse_kv_cache_groups = groups
