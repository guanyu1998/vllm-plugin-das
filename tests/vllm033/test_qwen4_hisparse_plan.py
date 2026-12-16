# SPDX-License-Identifier: Apache-2.0
import os
from types import SimpleNamespace as NS

import pytest
import torch

from hcu_vllm_das.attention.qwen4_hisparse_plan import Role, build_plan
from vllm.config import CUDAGraphMode
from vllm.config.attention import HiSparseConfig
from vllm.v1.kv_cache_interface import (
    CircularBufferSpec, FullAttentionSpec, MLAAttentionSpec, MambaSpec,
)
from vllm.v1.kv_cache_layout import KVCacheLayout


def example(k=3):
    cfg = NS(use_v2_model_runner=True,
             model_config=NS(max_model_len=262144),
             parallel_config=NS(tensor_parallel_size=1, pipeline_parallel_size=1,
                                decode_context_parallel_size=1, prefill_context_parallel_size=1,
                                data_parallel_size=2),
             cache_config=NS(get_resolved_kv_cache_layout=lambda:KVCacheLayout.BLNHC,
                             cache_dtype='fp8_e5m2', block_size=2144, num_gpu_blocks_override=None,
                             prefix_cache_retention_interval=None),
             speculative_config=NS(num_speculative_tokens=k, parallel_drafting=False) if k else None,
             attention_config=NS(hisparse_config=HiSparseConfig()),
             compilation_config=NS(cudagraph_mode=CUDAGraphMode.NONE),
             scheduler_config=NS(scheduler_reserve_full_isl=True,disable_hybrid_kv_cache_manager=False,
                                 max_num_seqs=4))
    specs = {
        'a':FullAttentionSpec(block_size=2144,num_kv_heads=2,head_size=256,dtype=torch.uint8),
        'a.indexer.compressed_key_cache':MLAAttentionSpec(block_size=2144,num_kv_heads=1,
                                                          head_size=128,tokens_per_state=4,dtype=torch.bfloat16),
        'a.indexer.raw_key_cache':CircularBufferSpec(block_size=8 if k else 4,num_kv_heads=1,
                                                     head_size=132,head_size_v=0,dtype=torch.bfloat16),
        'gdn':MambaSpec(block_size=2144,shapes=((32,128,128),),dtypes=(torch.float32,)),
        'ple':MambaSpec(block_size=2144,shapes=((4,128),),dtypes=(torch.bfloat16,),tp_replicated=True),
    }
    roles = dict(zip(specs,Role,strict=True))
    return cfg,specs,roles


def plan(cfg,specs,roles):
    return build_plan(cfg,specs,roles,gpu_bytes=512<<20,host_bytes=512<<20)


@pytest.mark.parametrize('k',[0,1,3])
def test_mixed(k):
    cfg,specs,roles=example(k)
    p=plan(cfg,specs,roles)
    assert p.runtime.max_union_rows==2051*(1+k)
    assert p.hot_blocks_per_request==(2051*(2+k)+2143)//2144
    assert p.host_bytes==p.host_bytes_per_rank*2
    assert p.host_bytes_per_rank<=512<<20 and p.gpu_bytes_per_rank<=512<<20
    assert len(p.config.kv_cache_groups)==7
    assert [t.layers for t in p.config.kv_cache_tensors if t.host_resident]==[['a']]
    gpu={l for t in p.config.kv_cache_tensors if not t.host_resident for l in t.layers}
    assert gpu==(set(specs)-{'a'}) | {'a.hisparse_resident','a.hisparse_hot'}
    print('k',k,'union',p.runtime.max_union_rows,'host single rank',p.host_bytes_per_rank,
          'host pages',p.config.hisparse_host_num_blocks,'gpu pages',p.config.num_blocks,
          'gpu bytes',p.gpu_bytes_per_rank,'hot blocks',p.hot_blocks_per_request)


def test_disabled():
    cfg,specs,roles=example()
    assert plan(cfg,specs,{}) is None
    cfg.attention_config.hisparse_config=None
    assert plan(cfg,specs,roles) is None


@pytest.mark.parametrize('case',['tp','dcp','layout','role','gdn','union','mr','hma','reserve','full','host','gpu','override'])
def test_refuse(case):
    cfg,specs,roles=example()
    if case=='tp':cfg.parallel_config.tensor_parallel_size=2
    if case=='dcp':cfg.parallel_config.decode_context_parallel_size=2
    if case=='layout':cfg.cache_config.get_resolved_kv_cache_layout=lambda:KVCacheLayout.BLHNC
    if case=='role':roles.pop('a')
    if case=='gdn':roles['gdn']=Role.PLE
    if case=='union':cfg.attention_config.hisparse_config=HiSparseConfig(device_buffer_size=8203)
    if case=='mr':cfg.use_v2_model_runner=False
    if case=='hma':cfg.scheduler_config.disable_hybrid_kv_cache_manager=True
    if case=='reserve':cfg.scheduler_config.scheduler_reserve_full_isl=False
    if case=='full':cfg.compilation_config.cudagraph_mode=CUDAGraphMode.FULL
    if case=='override':cfg.cache_config.num_gpu_blocks_override=999999
    with pytest.raises(ValueError):
        build_plan(cfg,specs,roles,host_bytes=1 if case=='host' else 512<<20,
                   gpu_bytes=1 if case=='gpu' else 512<<20)


def test_reject_layout_and_range():
    from hcu_vllm_das.attention.qwen4_hisparse_binding import host_rows
    cache=torch.empty((3,8,2,512),dtype=torch.uint8)
    logical=cache.transpose(1,2)
    assert host_rows(logical,8,cache).data_ptr()==cache.data_ptr()
    with pytest.raises(ValueError):host_rows(logical.contiguous(),8,cache)
    with pytest.raises(ValueError):host_rows(logical,8,cache[1:])


@pytest.mark.skipif(os.getenv('VLLM033_HCU_TEST')!='1',reason='needs HCU')
def test_allocate_bind_write():
    from hcu_vllm_das.attention.e5m2_cache import reshape_and_cache_e5m2
    from hcu_vllm_das.attention.qwen4_hisparse_binding import bind,write_target
    from vllm.v1.hisparse.binding import allocate_hisparse_kv_caches
    from vllm.v1.hisparse import runtime as core
    cfg,specs,roles=example(0)
    p=build_plan(cfg,specs,roles,gpu_bytes=128<<20,host_bytes=288<<20)
    p.check_device(0)
    plan(*example(3)).check_device(0)
    device=torch.device('cuda:0')
    page=cfg.cache_config.block_size
    pool=core.HiSparseHostPool(cfg,p.config)
    def ids(data):return torch.tensor(data,dtype=torch.int32,device=device)
    sizes=[g.kv_cache_spec.block_size for g in p.config.kv_cache_groups]
    try:
        caches=allocate_hisparse_kv_caches(p.config,device,KVCacheLayout.BLNHC,sizes,pool)
        print('views',[(k,tuple(v.shape),tuple(v.stride())) for k,v in caches.items()])
        assert caches['a'].device.type=='cpu'
        assert len({x.untyped_storage().data_ptr() for x in caches.values() if x.is_cuda})==1
        assert caches['a.hisparse_hot'].untyped_storage().nbytes()==p.gpu_bytes_per_rank
        rt=core.HiSparseRuntime(p.runtime,1,1024,torch.uint8,device)
        handle=core.HiSparseCacheHandle(rt)
        layers={'a':NS(hisparse_cache=handle,is_draft_layer=False)}
        tables=NS(input_block_tables=[ids([[1,2]]) for g in sizes],slot_mappings=[ids([page*2-1,page*2,-1]).long() for g in sizes])
        tables.input_block_tables[3]=ids([[3,4]])
        handles=bind(p,layers,caches,tables,pool)
        assert handles==[handle] and rt.host_cache.data_ptr()==caches['a'].data_ptr()
        handle.num_actual_tokens=3
        k,v,slots=write_target(handle,3)
        scale=torch.tensor(1.,device=device)
        keys=torch.tensor([[1,2],[3,4],[5,6]],device=device,dtype=torch.bfloat16)[:,:,None].expand(3,2,256).contiguous()
        reshape_and_cache_e5m2(keys,-keys,k,v,slots,scale,scale)
        expected=torch.cat((keys,-keys),dim=2).to(torch.float8_e5m2).view(torch.uint8).view(3,1024)
        resident=handle.view.cache
        rows=torch.stack((resident[1,-1],resident[2,0]))
        assert torch.equal(rows,expected[:2]) and not resident[0].any()
        print('allocated gpu',resident.untyped_storage().nbytes(),'host',rt.host_cache.nbytes,'stride',resident.stride())
        assert rt.host_cache.nbytes>resident.untyped_storage().nbytes()
        rt.request_state_indices=ids([0]); known=rt.index_group.device_global_indices
        known.fill_(-1);known[0,:2]=ids([page*2-1,page*2])
        rt.invalidate_written_slots(slots,ids([0,0,0]))
        assert (known[0,:2]==-1).all()
        # Test the host and resident providers on different pages. This copy is
        # the probe's explicit mirror, not the service's asynchronous callback.
        host=caches['a'];host[1:3].copy_(resident[1:3])
        staging=core.build_hisparse_prefill_staging_plan(ids([[1,2]]),ids([page+1]),page,2)
        staged=rt.gather_prefill_cache(host,staging)
        assert torch.equal(staged[staging.block_table[0,0],-1],expected[0])
        assert torch.equal(staged[staging.block_table[0,1],0],expected[1])
        staging.ensure_gpu_sources(ids([[1,0]]),ids([0]),page)
        host[1,-1].zero_()
        mixed=rt.gather_prefill_cache(host,staging,resident)
        assert torch.equal(mixed[staging.block_table[0,0],-1],expected[0])
        assert torch.equal(mixed[staging.block_table[0,1],0],expected[1])
        from hcu_vllm_das.attention.qwen4_hisparse import QsaPhysicalReader
        reader=QsaPhysicalReader(rt.hot,1,2,'fp8_e5m2')
        handle.block_table[0,0]=1
        query=torch.zeros(1,16,256,dtype=torch.bfloat16,device=device)
        out=torch.empty_like(query)
        logical=ids([[page-1,page]+[-1]*2049])
        meta=NS(num_actual_tokens=1,num_decode_tokens=1,num_reqs=1,max_query_len=1,
                req_id_per_token=ids([0]),block_size=page,query_start_loc=ids([0,1]))
        for copies in (1,0,1):
            if copies and rt.index_group.device_global_indices.eq(2*page).any():
                rt.invalidate_written_slots(slots[1:2],ids([0]))
                host[2,0].copy_(expected[1].cpu())
            handle.prepare_group_for_batch(meta)
            reader.decode(handle,query,logical,meta,out,scale,scale)
            torch.cuda.synchronize()
            assert rt.index_group.shared_topk.swap_counts.item()==copies
            expected_v=-torch.tensor([2.,3.],device=device,dtype=query.dtype).repeat_interleave(8)
            torch.testing.assert_close(out[0],expected_v[:,None].expand_as(out[0]),atol=0,rtol=0)
            print('resident+host copies',copies)
    finally:
        if pool.registered is not None:
            pinned=[pool.registered]
            core.release_pinned_state([],pinned)
            assert not pinned


@pytest.mark.skipif(os.getenv('VLLM033_HCU_TEST')!='1',reason='needs HCU')
@pytest.mark.parametrize('k',[0,1,3])
def test_union_graph(k):
    _run_union_graph(k, 0)


def _run_union_graph(k, rank):
    from hcu_vllm_das.attention.qwen4_hisparse_binding import create_runtime,resolve_rows
    from hcu_vllm_das.attention.qwen4_hisparse import QsaPhysicalReader
    from vllm.v1.hisparse import runtime as core
    p=plan(*example(k))
    original=core._check_residency_shared_memory
    device = torch.device('cuda', rank)
    sign = -1 if rank else 1
    rt=create_runtime(p,device,2)
    assert core._check_residency_shared_memory is original
    handle=core.HiSparseCacheHandle(rt)
    def ids(a):return torch.tensor(a,dtype=torch.int32,device=device)
    width=k+1
    n=2*width
    page=2144
    union=2051*width
    pages=(union+page-1)//page
    pool=torch.zeros((1+pages*2)*page,1024,dtype=torch.uint8,pin_memory=True)
    for i in range(n):
        start=(1+i//width*pages)*page+i%width*2051
        pool[start:start+2051].view(torch.float8_e5m2).fill_(sign*(i+1))
    rt.bind_source_cache(pool)
    hot_pages=p.hot_blocks_per_request
    blocks=1+hot_pages*2
    gpu=torch.zeros(blocks*page*1024,dtype=torch.uint8,device=device)
    strides=dict(byte_offset=0,block_stride=page*1024,num_blocks=blocks,block_size=page)
    rt.bind_hot_cache(gpu,block_table=ids(range(1,blocks)).view(2,-1),**strides)
    rt.request_state_indices=ids([0,1])
    handle.bind_cache(gpu,block_table=ids([[0]*pages]*2),slot_mapping=ids([-1]*n).long(),**strides)
    handle.source_block_table=ids(range(1,pages*2+1)).view(2,-1)
    req=ids(range(2)).repeat_interleave(width)
    logical=ids(range(union)).view(width,2051).repeat(2,1)
    valid=ids([n])
    meta=NS(num_actual_tokens=n,num_decode_tokens=n,num_reqs=2,max_query_len=width,req_id_per_token=req)
    reader=QsaPhysicalReader(rt.hot,n,2,'fp8_e5m2')
    q=torch.zeros(n,16,256,dtype=torch.bfloat16,device=device)
    out=torch.empty_like(q); scale=torch.tensor(1.,device=device)
    def invoke():
        handle.prepare_group_for_batch(meta)
        physical,counts=resolve_rows(handle,logical,req,valid)
        reader.read(q,physical,out,scale,scale)
        return counts
    with torch.cuda.stream(torch.cuda.Stream()):
        torch.cuda.synchronize()
        counts=invoke()
        assert counts.tolist()==[2051]*n
        assert rt.index_group.shared_topk.swap_counts.sum().item()==n*2051
        assert handle.decode_batch==(k==0)
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph,stream=torch.cuda.current_stream()):
            counts=invoke()
        for live,miss in [(n,0),(n-width,0),(n,0)]:
            valid.fill_(live);graph.replay();torch.cuda.synchronize()
            assert counts.tolist()==[2051]*live+[0]*(n-live)
            assert rt.index_group.shared_topk.swap_counts.sum().item()==miss
            expected=sign*ids(range(1,live+1)).to(q.dtype)[:,None,None].expand_as(out[:live])
            torch.testing.assert_close(out[:live],expected,atol=.01,rtol=.01)
        rt.reset_hot_state();graph.replay();torch.cuda.synchronize()
        assert rt.index_group.shared_topk.swap_counts.sum().item()==n*2051
        print('rank',rank,'verify width',width,'graph swap',n*2051,'-> 0 -> reset ->',n*2051)
        # Emulate slot ownership after verification. Only rejected suffixes
        # are overwritten. A replay must not read their old hot copies.
        logical[:, 1:].fill_(-1)
        host_rows = [(1 + i // width * pages) * page + i % width * 2051 for i in range(n)]
        expected = [sign * (i+1) for i in range(n)]
        for step, keep in enumerate(((width,width), (width//2,1), (0,0))):
            changed = [i for i in range(n) if i % width >= keep[i//width]]
            if changed:
                slots = ids([host_rows[i] for i in changed]).long()
                rt.invalidate_written_slots(slots, ids([i//width for i in changed]))
                for i in changed:
                    expected[i] = sign * (12 + 4*step)
                    pool[host_rows[i]].view(torch.float8_e5m2).fill_(expected[i])
            for copies in (len(changed),0):
                graph.replay()
                torch.cuda.synchronize()
                assert rt.index_group.shared_topk.swap_counts.sum().item() == copies
                assert counts.tolist() == [1]*n
                target = ids(expected).to(q.dtype)[:,None,None].expand_as(out)
                torch.testing.assert_close(out, target, atol=0, rtol=0)
            print('rank',rank,'width',width,'keep',keep,'refresh',len(changed),'then 0')
        return out[0,0,0].float().clone()


@pytest.mark.skipif(os.getenv('VLLM033_HCU_TEST') != '1', reason='needs HCU')
@pytest.mark.parametrize('resident', [True, False])
@torch.inference_mode()
def test_qsa_provider_mixed(resident):
    from flash_attn import sparse_gqa_paged_attn_fp8_func
    from hcu_vllm_das.attention import qwen4_qsa as provider
    from hcu_vllm_das.attention.qwen4_hisparse_binding import create_runtime
    from hcu_vllm_das.attention.qwen4_hisparse_io import QsaLayerIO
    from vllm.forward_context import override_forward_context
    from vllm.v1.hisparse.runtime import HiSparseCacheHandle

    provider.install()
    device = torch.device('cuda:0')
    page = 2144
    rt = create_runtime(plan(*example(0)), device, 2)
    handle = HiSparseCacheHandle(rt)

    def ids(seq):
        return torch.tensor(seq, device=device, dtype=torch.int32)

    host = torch.zeros((5, page, 1024), dtype=torch.uint8, pin_memory=True)
    gpu = torch.zeros((9, page, 1024), dtype=torch.uint8, device=device)
    rt.bind_source_cache(host.view(-1, 1024))
    opts = dict(byte_offset=0, block_stride=page*1024, num_blocks=9, block_size=page)
    rt.bind_hot_cache(gpu.flatten(), block_table=ids([[5,6],[7,8]]), **opts)
    rt.request_state_indices = ids([1,0])
    # The first token of each request is on an earlier page. Physical IDs
    # differ between the two pools. Request state order is also reversed.
    handle.bind_cache(gpu.flatten(), block_table=ids([[3 if resident else 0,4],[0,2]]),
                      slot_mapping=ids([2*page,4*page,4*page+1]).long(), **opts)
    handle.source_block_table = ids([[3,4],[1,2]])
    handle.mirror_slot_mapping = ids([4*page,2*page,2*page+1]).long()
    handle.all_context_pages_resident = resident
    host[3,0].view(torch.float8_e5m2).fill_(2)
    host[1,0].view(torch.float8_e5m2).fill_(4)
    if resident:
        gpu[3,0].copy_(host[1,0])
    io = QsaLayerIO(handle)
    side = NS(num_actual_tokens=3, num_decode_tokens=1, num_prefill_tokens=2,
              num_decodes=1, num_prefills=1, max_query_len=2, decode_query_len=1,
              token_to_req=ids([0,1,1]), seq_lens=ids([page+1,page+2]),
              query_start_loc=ids([0,1,3]))
    with pytest.raises(ValueError):
        io.prepare(NS(**(vars(side) | {'decode_query_len': 4})))
    with pytest.raises(ValueError):
        io.target(3)
    io.prepare(side)
    writes = []
    handle.submit_layer_mirror = lambda: writes.append(True)
    scale = torch.tensor(1.,device=device)
    indices = ids([[0,page], [0,page], [0,page+1]])
    logical = torch.nn.functional.pad(indices,(0,2049),value=-1)
    layer = NS(_hcu_qsa_offload=io, _k_scale=scale, _v_scale=scale, topk_indices_buffer=logical)
    impl = NS(_hcu_qsa_reader=sparse_gqa_paged_attn_fp8_func, kv_cache_dtype='fp8_e5m2',
              head_size=256, alibi_slopes=None, sinks=None, sliding_window=(-1,-1))
    cls = provider.qsa.Qwen4ExpQSAFlashAttentionImpl
    keys = torch.zeros(3,2,256,dtype=torch.bfloat16,device=device)
    values = ids([6,8,12]).to(keys.dtype)[:,None,None].expand_as(keys).contiguous()
    with override_forward_context(NS(cudagraph_runtime_mode=CUDAGraphMode.NONE)):
        cls.do_kv_cache_update(impl,layer,keys,values,host,handle.mirror_slot_mapping)
    assert writes == [True]  # Submission only; do not emulate DMA by copying the pool.
    query = torch.zeros(4,16,256,device=device,dtype=torch.bfloat16)
    output = torch.full_like(query,float('nan'))
    for misses in [1,0]:
        io.prepare(side)
        actual = cls.forward_qsa(impl,layer,query,None,None,host,side,output,side.token_to_req)
        assert actual is output
        expected = ids([4,6,8,0]).to(query.dtype)[:,None,None].expand_as(query)
        torch.testing.assert_close(output,expected,atol=0,rtol=0)
        assert rt.index_group.shared_topk.swap_counts[0].item() == misses
    print('QSA provider mixed; resident prefill',resident,'decode misses 1 -> 0')
