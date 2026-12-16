# SPDX-License-Identifier: Apache-2.0
"""Opt-in Qwen4-35B TP1 HiSparse bridge (eager or uniform FULL decode)."""
from copy import copy
from dataclasses import replace
from functools import wraps
import os

from vllm.logger import init_logger

from .qwen4_hisparse_plan import Plan, Role, build_groups

logger = init_logger('vllm.hcu.qwen4.hisparse')


def _is_qsa(cfg):
    model = getattr(cfg, 'model_config', None)
    return getattr(getattr(model, 'hf_config', None), 'architectures', None) in (
        ['Qwen4ExpForConditionalGeneration'], ['Qwen4ExpForCausalLM'])


def _requested(cfg):
    transfer = getattr(cfg, 'kv_transfer_config', None)
    if getattr(transfer, 'kv_connector', None) == 'HiSparseConnector':
        return True
    if os.getenv('DAS_QWEN4_HISPARSE_PD') == 'decode':
        from .qwen4_hisparse_pd import receiver
        return receiver(transfer)
    return False


def _ours(cfg):
    return _requested(cfg) and _is_qsa(cfg) and cfg.attention_config.hisparse_config is not None


def _validate(cfg, *, planning=True):
    from vllm.config import CUDAGraphMode
    from vllm.config.kv_transfer import hisparse_host_pool_gib
    from vllm.v1.kv_cache_layout import KVCacheLayout

    model = cfg.model_config
    pc = cfg.parallel_config
    sc = cfg.scheduler_config
    text = model.hf_text_config
    graph = os.getenv('DAS_QWEN4_HISPARSE_GRAPH') == '1'
    expected = CUDAGraphMode.FULL_DECODE_ONLY if graph else CUDAGraphMode.NONE
    apc = os.getenv('DAS_QWEN4_HISPARSE_PAGE_APC') == '1'
    if graph and os.getenv('DAS_QWEN4_HISPARSE_AUDIT') == '1':
        raise ValueError('synchronous QSA audits are not graph safe')
    partial = os.getenv('DAS_QWEN4_HISPARSE_PARTIAL_APC') == '1'
    if partial and not apc:
        raise ValueError('partial APC requires explicit APC validation')
    if apc and (graph or cfg.speculative_config is not None
                or cfg.cache_config.prefix_match_unit != (32 if partial else None)
                or cfg.cache_config.enable_mamba_shared_prefix_checkpoint != partial):
        raise ValueError('QSA APC requires eager non-speculative matching and consistent checkpoints')
    verify = os.getenv('DAS_QWEN4_HISPARSE_VERIFY') == '1'
    spec = cfg.speculative_config
    if verify:
        from ..qwen4_dmtp import _is_qwen4_dmtp_draft_config
        native = spec is not None and spec.method == 'mtp' and spec.num_speculative_tokens in (1,3)
        dmtp = (spec is not None and spec.method == 'dflash' and spec.num_speculative_tokens == 3
                and os.getenv('VLLM_HCU_QWEN4_DMTP') == '1'
                and spec.draft_model_config is not None
                and _is_qwen4_dmtp_draft_config(spec.draft_model_config.hf_config))
        if not (native or dmtp) or (graph and not dmtp):
            raise ValueError('requires Native MTP k=1/3 eager or Qwen4 DMTP k=3 verification')
    if (not _ours(cfg) or not cfg.use_v2_model_runner or model.enforce_eager == graph
            or cfg.compilation_config.cudagraph_mode != expected
            or (not verify and spec is not None) or cfg.cache_config.enable_prefix_caching != apc
            or cfg.cache_config.cache_dtype != 'fp8_e5m2' or sc.disable_hybrid_kv_cache_manager
            or not sc.scheduler_reserve_full_isl or not cfg.attention_config.hisparse_config.eager_host_mirror
            or (planning and cfg.cache_config.get_resolved_kv_cache_layout() != KVCacheLayout.BLNHC)
            or (pc.tensor_parallel_size, pc.pipeline_parallel_size, pc.data_parallel_size,
                pc.decode_context_parallel_size, pc.prefill_context_parallel_size) not in ((1,1,1,1,1),(1,1,2,1,1))
            or (pc.data_parallel_size == 2 and not pc.enable_expert_parallel)
            or cfg.kv_transfer_config.kv_role != 'kv_both'
            or not 0 < hisparse_host_pool_gib(cfg.kv_transfer_config) <= 8
            or (text.indexer_budget, text.indexer_compress_ratio, text.indexer_head_dim,
                text.num_key_value_heads, text.num_attention_heads, text.head_dim) != (2048,4,128,2,16,256)):
        raise ValueError('Qwen4 HiSparse requires TP1 MRv2 with matching graph mode, HMA, full ISL, BLNHC E5M2, '
                         'bounded private Host pool, matching page APC, and explicitly gated verification')


def _classify(specs):
    from vllm.v1.kv_cache_interface import (
        CircularBufferSpec, FullAttentionSpec, HiSparseHotSpec, HiSparseResidentSpec,
        MLAAttentionSpec, MambaSpec,
    )
    roles = {}
    for name, spec in specs.items():
        if isinstance(spec, (HiSparseHotSpec, HiSparseResidentSpec)):
            continue
        if type(spec) is FullAttentionSpec and name.endswith('.attn'):
            roles[name] = Role.MAIN
        elif type(spec) is MLAAttentionSpec and name.endswith('.indexer.compressed_key_cache'):
            roles[name] = Role.INDEX
        elif isinstance(spec, CircularBufferSpec) and name.endswith('.indexer.raw_key_cache'):
            roles[name] = Role.RING
        elif isinstance(spec, MambaSpec):
            roles[name] = Role.PLE if spec.tp_replicated else Role.GDN
        else:
            raise ValueError(f'unsupported Qwen4 cache: {name}, {spec!r}')
    if Role.MAIN not in roles.values():
        raise ValueError('missing Qwen4 QSA main cache')
    return roles


def _groups(cfg, specs):
    # get_kv_cache_spec is called before Core resolves layout across ranks.
    # Require an explicit request here and recheck Core's result at allocation.
    if os.getenv('DAS_QWEN4_HISPARSE_PD') == 'decode':
        specs = dict(sorted(specs.items()))
    pending = cfg.cache_config.kv_cache_layout is None
    if pending and os.environ.get('VLLM_KV_CACHE_LAYOUT') != 'BLNHC':
        raise ValueError('Qwen4 HiSparse requires explicit VLLM_KV_CACHE_LAYOUT=BLNHC')
    _validate(cfg, planning=not pending)
    from vllm.v1.kv_cache_interface import KVCacheGroupSpec
    # Draft attention retains its own fully GPU-resident cache, and never
    # aliases target's logical selection or physical resolver workspace.
    draft = {n:s for n,s in specs.items() if s.is_draft}
    if draft and cfg.speculative_config is None:
        raise ValueError('unexpected draft cache without speculative model')
    roles = _classify({n:s for n,s in specs.items() if n not in draft})
    # The MP worker aligns its block size to GDN after model loading. The
    # scheduler process may still have the original block size in CacheConfig.
    # Use the actual returned layer specs; do not mutate the shared config.
    pages = {specs[n].block_size for n,role in roles.items() if role in (Role.MAIN,Role.INDEX)}
    if len(pages) != 1:
        raise ValueError(f'inconsistent compressed/main scheduler page sizes: {pages}')
    (page,) = pages
    if os.getenv('DAS_QWEN4_HISPARSE_PARTIAL_APC') == '1' and page % 32:
        raise ValueError('partial APC requires a QSA page divisible by 32')
    if cfg.cache_config.block_size != page:
        cfg = copy(cfg)
        cfg.cache_config = copy(cfg.cache_config)
        cfg.cache_config.block_size = page
    groups, runtime, hot = build_groups(cfg, {n: specs[n] for n in roles}, roles, before_layout=pending)
    for name, spec in draft.items():
        groups.append(KVCacheGroupSpec([name], spec))
    if draft:
        logger.info('QSA independent draft groups: %s',list(draft))
    return groups, runtime, hot, roles


def _allocate(config, device, sizes, cfg, layers, tables):
    from vllm.v1.hisparse import binding, runtime
    from vllm.v1.hisparse.layout import get_hisparse_host_pool_bytes
    from vllm.v1.kv_cache_interface import HiSparseHotSpec
    from .qwen4_hisparse_binding import bind, create_runtime
    from .qwen4_hisparse_io import QsaLayerIO
    _validate(cfg)
    groups = config.kv_cache_groups
    names = groups[0].layer_names
    requests = cfg.scheduler_config.max_num_seqs
    page = cfg.cache_config.block_size
    runtime_config = runtime.ResolvedHiSparseConfig.from_vllm_config(cfg, 2051, page)
    hot = (runtime_config.device_buffer_size + page - 1) // page
    host = config.hisparse_host_num_blocks * config.hisparse_host_block_stride
    gpu = max(t.size for t in config.kv_cache_tensors if not t.host_resident)
    if (host > get_hisparse_host_pool_bytes(cfg) or sizes[0] != page
            or config.num_blocks <= 1 + len(names)*hot*requests
            or sum(isinstance(g.kv_cache_spec, HiSparseHotSpec) for g in groups) != len(names)):
        raise ValueError('invalid QSA Host/GPU planner capacity or split kernel page')
    plan = Plan(config, runtime_config, host, gpu, hot, {n:Role.MAIN for n in names}, 1, requests)
    for name in names:
        layer = layers[name]
        layer.hisparse_cache = runtime.HiSparseCacheHandle(create_runtime(plan,device,requests))
        if layer.is_draft_layer:
            raise ValueError('draft layer was assigned to the target Host pool')
    pool = runtime.get_hisparse_host_pool(cfg,config)
    try:
        caches = binding.allocate_hisparse_kv_caches(
            config,device,cfg.cache_config.get_resolved_kv_cache_layout(),sizes,pool)
        handles = bind(plan,layers,caches,tables,pool)
        runtime.initialize_hisparse_runtime_buffers(handles,max_num_reqs=requests)
        for name in names:
            layer = layers[name]
            layer._hcu_qsa_offload = QsaLayerIO(layer.hisparse_cache)
        if os.getenv('DAS_QWEN4_HISPARSE_AUDIT') == '1':
            if not cfg.model_config.enforce_eager:
                raise ValueError('QSA row verification is eager-only')
            layers[names[0]]._hcu_qsa_offload.audit_steps = 64
        logger.info('QSA bound layers=%d page=%d host=%d gpu=%d blocks=%d',
                    len(names),page,host,gpu,config.num_blocks)
        return caches
    except Exception:
        if pool.registered is not None:
            runtime.release_pinned_state([], [pool.registered])
        runtime.drop_hisparse_host_pool(cfg)
        raise


def install():
    from vllm.config import VllmConfig
    from vllm.config.attention import HiSparseConfig
    from vllm.distributed.kv_transfer.kv_connector.v1.hisparse.connector import HiSparseConnector
    from vllm.distributed.kv_transfer.kv_connector.v1.hisparse.worker import HiSparseConnectorWorker
    from vllm.engine.arg_utils import EngineArgs
    from vllm.v1.core import kv_cache_planning as planning
    from vllm.v1.worker.gpu import attn_utils
    from vllm.v1.kv_cache_interface import HiSparseHotSpec, HiSparseResidentSpec

    original = EngineArgs.create_engine_config
    if getattr(original, '_q4_eager_bridge', False):
        return
    from vllm.v1.worker.gpu.kv_connector import ActiveKVConnector
    from vllm.models.qwen4_exp.amd.qsa import Qwen4ExpQSAAttention
    set_disabled = ActiveKVConnector.set_disabled
    run_qsa = Qwen4ExpQSAAttention._run_qsa
    post_init = VllmConfig.__post_init__
    layout = HiSparseConnector.get_required_kvcache_layout
    resolve = attn_utils.resolve_hisparse_specs
    init = attn_utils.init_hisparse_kv_cache
    group_fn = planning.get_hisparse_kv_cache_groups
    prepare = HiSparseConnectorWorker.prepare_forward
    mirror = HiSparseConnectorWorker._finish_mirror_phase

    @wraps(original)
    def create(args, *a, **kw):
        if not _requested(args):
            return original(args,*a,**kw)
        # Only an explicit HCU probe may defer the NVIDIA/DSA checks. All
        # remaining conditions are checked against the actual resolved model.
        local = copy(args)
        local.kv_transfer_config = None
        requested = args.attention_config.hisparse_config or HiSparseConfig()
        local.attention_config = replace(args.attention_config,hisparse_config=None)
        config = original(local,*a,**kw)
        if not _is_qsa(config):
            raise ValueError('DAS_QWEN4_HISPARSE_EAGER is only for Qwen4Exp')
        config.kv_transfer_config = args.kv_transfer_config
        config.attention_config = replace(config.attention_config,hisparse_config=requested)
        _validate(config, planning=False)
        logger.info('Qwen4 HiSparse enabled mode=%s', config.compilation_config.cudagraph_mode)
        return config

    @wraps(post_init)
    def handshake(cfg, *a, **kw):
        # v0.33 explicitly reruns post-init on the engine handshake. Keep
        # validating the HCU configuration there, not only in the CLI parent.
        if not _ours(cfg):
            return post_init(cfg,*a,**kw)
        _validate(cfg,planning=cfg.cache_config.kv_cache_layout is not None)
        attention, transfer = cfg.attention_config, cfg.kv_transfer_config
        cfg.attention_config = replace(attention,hisparse_config=None)
        cfg.kv_transfer_config = None
        try:
            result = post_init(cfg,*a,**kw)
        finally:
            cfg.kv_transfer_config = transfer
            cfg.attention_config = attention
        _validate(cfg,planning=cfg.cache_config.kv_cache_layout is not None)
        return result

    def select_layout(cls, vllm_config):
        if _requested(vllm_config) and _is_qsa(vllm_config):
            return 'BLNHC'
        return layout(vllm_config)

    @wraps(resolve)
    def select_specs(vllm_config, kv_cache_spec, attn_layers):
        if not _ours(vllm_config):
            return resolve(vllm_config, kv_cache_spec, attn_layers)
        logger.info('QSA layer specs: %s', {type(v).__name__: (k,repr(v)) for k,v in kv_cache_spec.items()})
        groups, _, _, roles = _groups(vllm_config,kv_cache_spec)
        for name,role in roles.items():
            if role == Role.MAIN:
                layer = attn_layers[name]
                if (layer.indexer.raw_key_cache.prefix != name.removesuffix('.attn')+'.indexer.raw_key_cache'
                        or layer.indexer.compressed_key_cache.prefix != name.removesuffix('.attn')+'.indexer.compressed_key_cache'):
                    raise RuntimeError('QSA side-cache ownership changed')
        return kv_cache_spec | {n:g.kv_cache_spec for g in groups for n in g.layer_names
                                if isinstance(g.kv_cache_spec, (HiSparseResidentSpec,HiSparseHotSpec))}

    @wraps(group_fn)
    def groups(vllm_config, kv_cache_spec):
        if not _ours(vllm_config):
            return group_fn(vllm_config,kv_cache_spec)
        return _groups(vllm_config,kv_cache_spec)[0]

    @wraps(init)
    def allocate(kv_cache_config,device,kernel_block_sizes,vllm_config,forward_context,block_tables):
        fn = _allocate if _ours(vllm_config) else init
        return fn(kv_cache_config,device,kernel_block_sizes,vllm_config,forward_context,block_tables)

    @wraps(prepare)
    def before(worker, attn_metadata):
        if not _ours(worker.vllm_config):
            return prepare(worker,attn_metadata)
        if attn_metadata is None:
            # Eager pre_forward enters with metadata only in ForwardContext.
            from vllm.forward_context import get_forward_context
            attn_metadata = get_forward_context().attn_metadata
            if isinstance(attn_metadata,list):
                (attn_metadata,) = attn_metadata
            if attn_metadata is None:
                return
        layers = worker.vllm_config.compilation_config.static_forward_context
        for name,handle in worker._group_leaders:
            layer = layers[name]
            if layer.hisparse_cache is not handle:
                raise RuntimeError('Qwen4 connector leader binding changed')
            layer._hcu_qsa_offload.prepare(attn_metadata[layer.indexer.raw_key_cache.prefix])

    @wraps(mirror)
    def finish_mirror(worker, ready_event=None):
        if not _ours(worker.vllm_config):
            return mirror(worker,ready_event)
        # Optional validation outside capture only. Avoid synchronizing a
        # normal serving step, even if the offload bridge itself is requested.
        if os.getenv('DAS_QWEN4_HISPARSE_RECEIPTS') != '1':
            return mirror(worker, ready_event)
        import torch
        handle = worker._group_leaders[0][1]
        n = handle.num_actual_tokens
        decode = handle.num_decode_tokens
        cold = decode > 0 and not handle.all_context_pages_resident
        verify = (n > 0 and handle.host_mirror_required and worker.is_host_writer
                  and (getattr(worker, '_q4_receipts', 0) < 128
                       or (cold and getattr(worker, '_q4_cold_receipts', 0) < 8)))
        result = mirror(worker,ready_event)
        if verify:
            worker.host_write_event.synchronize()
            src = handle.slot_mapping[:n].long()
            dst = handle.mirror_slot_mapping[:n].long()
            mask = (src >= 0) & (dst >= 0)
            src = src[mask]
            dst = dst[mask].cpu()
            page = handle.view.block_size
            rows = handle.view.cache[src // page, src % page].cpu()
            if not torch.equal(rows, handle.runtime.host_cache[dst]):
                raise RuntimeError('Qwen4 first-layer host mirror does not match resident rows')
            counts = handle.runtime.index_group.shared_topk.swap_counts[:decode]
            logger.info('QSA receipt rows=%d decoded=%d mirrored=%d misses=%d resident=%s',
                        n, decode, len(src), int(counts.sum()), handle.all_context_pages_resident)
            worker._q4_receipts = getattr(worker, '_q4_receipts', 0) + 1
            if cold:
                worker._q4_cold_receipts = getattr(worker, '_q4_cold_receipts', 0) + 1
        return result

    if os.getenv('DAS_QWEN4_HISPARSE_GRAPH') == '1':
        from vllm.v1.worker.gpu import cudagraph_utils as graphs
        capture = graphs.prepare_inputs_to_capture

        @wraps(capture)
        def capture_inputs(num_reqs, num_tokens, model_state, *args, **kwargs):
            state = capture(num_reqs, num_tokens, model_state, *args, **kwargs)
            config = model_state.vllm_config
            if _ours(config):
                meta, _ = state
                found = 0
                for layer in config.compilation_config.static_forward_context.values():
                    io = getattr(layer, '_hcu_qsa_offload', None)
                    if io is not None:
                        side = meta[layer.indexer.raw_key_cache.prefix]
                        spec = config.speculative_config
                        rows = 1 if spec is None else 1 + spec.num_speculative_tokens
                        if (side.num_prefill_tokens or side.decode_query_len != rows
                                or num_tokens != num_reqs * rows):
                            raise ValueError('QSA capture must match the uniform verification width')
                        io.prepare(side)
                        # These synthetic rows have no Host destinations. Core
                        # calls both warm-up and capture with runtime mode NONE;
                        # a multi-row handle otherwise submits a real DMA twice.
                        # The real connector re-arms this flag in prepare_forward.
                        io.handle.host_mirror_required = False
                        found += 1
                if not found:
                    raise RuntimeError('missing QSA cache at capture')
                logger.info('QSA capture metadata requests=%d tokens=%d layers=%d',
                            num_reqs, num_tokens, found)
            return state

        graphs.prepare_inputs_to_capture = capture_inputs

    @wraps(set_disabled)
    def mark_unowned(connector, disabled):
        # MRv2 disables its connector for synthetic warm-up and DP padding.
        # Preserve surrounding collectives, but do not use stale live KV slots.
        result = set_disabled(connector, disabled)
        cfg = connector.vllm_config
        if _ours(cfg):
            for layer in cfg.compilation_config.static_forward_context.values():
                io = getattr(layer, '_hcu_qsa_offload', None)
                if io is not None:
                    io.unowned = disabled
                    if disabled:
                        # FULL graph replay skips Python. Force padded request
                        # identities until the connector publishes the next batch.
                        io.handle.runtime.request_state_indices.fill_(-1)
        return result

    @wraps(run_qsa)
    def owned_qsa(layer, hidden_states, positions, query, key, value, output, qkv=None, gate=None):
        if getattr(getattr(layer, '_hcu_qsa_offload', None), 'unowned', False):
            output.zero_()
            if gate is not None:
                gate.zero_()
            return None
        return run_qsa(layer,hidden_states,positions,query,key,value,output,qkv,gate)

    if os.getenv('DAS_QWEN4_HISPARSE_VERIFY') == '1':
        from vllm.models.qwen4_exp.amd import mtp
        make_draft = mtp._make_draft_vllm_config

        @wraps(make_draft)
        def draft_gpu_only(vllm_config, mtp_start_layer_idx):
            if not _requested(vllm_config):
                return make_draft(vllm_config, mtp_start_layer_idx)
            # Draft layers are explicitly planned as GPU-only. Do not pass
            # the target's connector to the draft config's own post-init.
            local = copy(vllm_config)
            local.kv_transfer_config = None
            local.attention_config = replace(local.attention_config,hisparse_config=None)
            return make_draft(local, mtp_start_layer_idx)

        mtp._make_draft_vllm_config = draft_gpu_only
        if os.getenv('VLLM_HCU_QWEN4_DMTP') == '1':
            from vllm.v1.worker.gpu.spec_decode.dflash import speculator
            load_dflash = speculator.load_dflash_model

            @wraps(load_dflash)
            def draft_ring_only(target_model, vllm_config):
                if not _ours(vllm_config):
                    return load_dflash(target_model, vllm_config)
                local = copy(vllm_config)
                local.kv_transfer_config = None
                local.attention_config = replace(local.attention_config,hisparse_config=None)
                return load_dflash(target_model,local)

            speculator.load_dflash_model = draft_ring_only

    ActiveKVConnector.set_disabled = mark_unowned
    Qwen4ExpQSAAttention._run_qsa = owned_qsa
    create._q4_eager_bridge = True
    HiSparseConnector.get_required_kvcache_layout = classmethod(select_layout)
    attn_utils.resolve_hisparse_specs = select_specs
    attn_utils.init_hisparse_kv_cache = allocate
    planning.get_hisparse_kv_cache_groups = groups
    HiSparseConnectorWorker.prepare_forward = before
    HiSparseConnectorWorker._finish_mirror_phase = finish_mirror
    VllmConfig.__post_init__ = handshake
    EngineArgs.create_engine_config = create
    logger.info('Qwen4 experimental eager bridge installed')
