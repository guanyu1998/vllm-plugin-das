# SPDX-License-Identifier: Apache-2.0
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
