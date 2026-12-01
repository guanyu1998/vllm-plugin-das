# SPDX-License-Identifier: Apache-2.0
"""Qwen4 PCP: local HC/MoE/QSA queries, ordered GDN and compression updates.

Cache addresses and request rows stay global. Only query rows are localized;
in particular a PCP chunk boundary is never a QSA compression boundary or a
new GDN sequence. Decode remains replicated, as required by the PCP manager.
"""

from __future__ import annotations

import copy
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from functools import lru_cache
from types import MethodType

import torch

from vllm.logger import init_logger
from vllm_hcu.model_executor.layers.attention.pcp import (
    logical_pcp_metadata_scope, replicated_mtp_batch_scope,
)

logger = init_logger("vllm.hcu.qwen4.pcp")


@dataclass
class Qwen4PCPBatch:
    manager: object
    local_batch: object
    indices: torch.Tensor
    positions: torch.Tensor | None = None

    @property
    def global_batch(self):
        return self.manager._global_batch

    @property
    def is_decode(self):
        return not self.manager._global_has_prefill

    def gather(self, tensor):
        # Pure decode has the same request-ordered tokens on every PCP rank.
        # Mixed prefill/decode must still restore the complete causal order.
        if self.is_decode:
            return tensor[:self.global_batch.num_tokens].contiguous()
        return self.manager.restore_hidden_states(tensor.contiguous())

    def localize(self, tensor):
        return tensor.index_select(0, self.indices)


_BATCH: ContextVar[Qwen4PCPBatch | None] = ContextVar("qwen4_pcp_batch", default=None)


@contextmanager
def qwen4_pcp_step_scope():
    token = _BATCH.set(None)
    try:
        yield
    finally:
        _BATCH.reset(token)


def bind_qwen4_pcp_batch(manager, local_batch):
    width = local_batch.num_tokens_after_padding
    start = manager.pcp_rank * manager._padded_num_tokens
    indices = manager._padded_gather_idx[start:start + width]
    _BATCH.set(Qwen4PCPBatch(manager, local_batch, indices))


@lru_cache(None)
def full_cache_backend(base):
    class Qwen4FullCacheBackend(base):
        @classmethod
        def supports_pcp(cls):
            return True

    return Qwen4FullCacheBackend


def _prepare_attn(self, input_batch, cudagraph_mode, block_tables, slot_mappings,
                  attn_groups, kv_cache_config, for_capture=False, ubatch_idx=0):
    batch = _BATCH.get()
    if batch is not None:
        input_batch = batch.global_batch
        block_tables, slot_mappings = batch.manager.prepare_global_attn()
    # All backends consume ordinary request-ordered full-cache metadata. QSA
    # makes a separate query-only view immediately before its score/reader.
    with replicated_mtp_batch_scope(), logical_pcp_metadata_scope(1):
        return self._qwen4_pcp_prepare_attn(
            input_batch, cudagraph_mode, block_tables, slot_mappings,
            attn_groups, kv_cache_config, for_capture, ubatch_idx,
        )


def _preprocess_state(self, input_batch, block_tables, kv_cache_config,
                      num_computed_tokens):
    batch = _BATCH.get()
    if batch is not None:
        input_batch = batch.global_batch
        block_tables, _ = batch.manager.prepare_global_attn()
    return self._qwen4_pcp_preprocess_state(
        input_batch, block_tables, kv_cache_config, num_computed_tokens,
    )


def _prepare_inputs(self, input_batch, req_states):
    batch = _BATCH.get()
    if batch is None:
        return self._qwen4_pcp_prepare_inputs(input_batch, req_states)
    inputs = self._qwen4_pcp_prepare_inputs(batch.global_batch, req_states)
    positions = inputs.get("positions", batch.global_batch.positions)
    batch.positions = positions[..., :batch.global_batch.num_tokens]
    inputs["positions"] = positions.index_select(-1, batch.indices)
    return inputs


def _gdn_forward(self, hidden_states):
    batch = _BATCH.get()
    if batch is None:
        return self._qwen4_pcp_forward(hidden_states)
    if getattr(self, "_qwen4_pcp_prefix_scan", False):
        from vllm_hcu.model_executor.layers.qwen4_gdn_prefix_scan import try_forward

        output = try_forward(self, hidden_states, batch)
        if output is not None:
            return output
    full_hidden = batch.gather(hidden_states)
    output = self._qwen4_pcp_forward(full_hidden)
    if getattr(self, "_qwen4_pcp_head_sharded", False):
        if batch.is_decode:
            output = batch.manager._pcp_group.all_reduce(output)
            return batch.localize(output)
        # Permute into each PCP rank's two causal chunks before scattering.
        # Padding rows are ignored downstream; request states are never padded.
        scatter_input = output.index_select(0, batch.manager._padded_gather_idx)
        return batch.manager._pcp_group.reduce_scatter(scatter_input, dim=0)
    return batch.localize(output)


def _ple_forward(self, hidden_states, input_ids, query_start_loc, ngram_context):
    batch = _BATCH.get()
    if batch is None:
        return self._qwen4_pcp_forward(
            hidden_states, input_ids, query_start_loc, ngram_context,
        )
    output = self._qwen4_pcp_forward(
        batch.gather(hidden_states), batch.global_batch.input_ids,
        query_start_loc, ngram_context,
    )
    return batch.localize(output)


def _ple_prefetch(self, input_ids, query_start_loc, ngram_context):
    batch = _BATCH.get()
    if batch is not None:
        input_ids = batch.global_batch.input_ids
    return self._qwen4_pcp_start_prefetch_impl(
        input_ids, query_start_loc, ngram_context,
    )


def query_metadata(metadata, batch):
    """Retain global request/cache addressing while selecting local queries."""
    result = copy.copy(metadata)
    result.num_actual_tokens = batch.indices.numel()
    for name in ("token_to_req", "logical_positions", "visible_blocks"):
        setattr(result, name, batch.localize(getattr(metadata, name)))
    return result


def _replicated_qsa_forward(self, positions, hidden_states):
    """Reference alternative for measuring the QSA partition boundary."""
    batch = _BATCH.get()
    if batch is None:
        return self._qwen4_pcp_forward(positions, hidden_states)
    output = self._qwen4_pcp_forward(batch.positions, batch.gather(hidden_states))
    return batch.localize(output)


def _run_qsa(self, hidden_states, positions, query, key, value, output):
    batch = _BATCH.get()
    if batch is None:
        return self._qwen4_pcp_run_qsa(
            hidden_states, positions, query, key, value, output,
        )
    from vllm.forward_context import get_forward_context

    metadata = get_forward_context().attn_metadata
    if not isinstance(metadata, dict):
        output.zero_()
        return
    raw = metadata[self.indexer.raw_key_cache.prefix]
    compressed = metadata[self.indexer.compressed_key_cache.prefix]
    main = metadata[self.layer_name]
    q, token_k = self.indexer.project_qk(hidden_states, positions)
    full_k = batch.gather(token_k)
    global_positions = batch.positions
    if global_positions is None:
        raise RuntimeError("Qwen4 PCP global positions were not prepared")
    self.indexer._update_and_compress(full_k, global_positions, raw, compressed)
    local_compressed = query_metadata(compressed, batch)
    width = query.shape[0]
    self.indexer._select(q, local_compressed, self.topk_indices_buffer[:width])

    # The two KV heads are small relative to Q and the HC state: gather K/V
    # together, keep queries local, and retain the native quantized cache writer.
    full_kv = batch.gather(torch.cat((key, value), dim=-1))
    full_key, full_value = full_kv.chunk(2, dim=-1)
    self.impl.do_kv_cache_update(
        self, full_key.contiguous(), full_value.contiguous(), self.kv_cache,
        main.slot_mapping,
    )
    local_main = copy.copy(main)
    local_main.num_actual_tokens = width
    self.impl.forward_qsa(
        self, query, key, value, self.kv_cache, local_main, output,
        token_to_req=local_compressed.token_to_req,
    )


def _wrap(instance, name, wrapper):
    saved = "_qwen4_pcp_" + name.lstrip("_")
    if not hasattr(instance, saved):
        setattr(instance, saved, getattr(instance, name))
        setattr(instance, name, MethodType(wrapper, instance))


def _install_backend(layer):
    backend = full_cache_backend(layer.get_attn_backend())
    layer.get_attn_backend = MethodType(lambda self: backend, layer)


def install_qwen4_pcp(runner):
    from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import QwenGatedDeltaNetAttention
    from vllm.models.qwen4_exp.amd.qsa import Qwen4ExpQSAAttention
    from vllm.models.qwen4_exp.common.qsa_cache import QSAKeyStateCache, QSACompressedKeyCache
    from vllm_hcu.v1.qwen4_pcp_config import qwen4_gdn_head_size, qwen4_gdn_mode, qwen4_qsa_mode

    head_size = qwen4_gdn_head_size(runner.vllm_config)
    gdn_mode = qwen4_gdn_mode(runner.vllm_config)
    qsa_mode = qwen4_qsa_mode(runner.vllm_config)
    if head_size > 1:
        from vllm.models.qwen4_exp.amd.model import Qwen4ExpForCausalLM

        cls = Qwen4ExpForCausalLM
        if not getattr(cls, "_qwen4_pcp_head_shapes", False):
            original_shape = cls.get_gdn_mamba_state_shape_from_config.__func__

            def state_shape(owner, config):
                size = qwen4_gdn_head_size(config)
                if size == 1:
                    return original_shape(owner, config)
                local = copy.copy(config)
                local.parallel_config = copy.copy(config.parallel_config)
                local.parallel_config.tensor_parallel_size = size
                return original_shape(owner, local)

            cls.get_gdn_mamba_state_shape_from_config = classmethod(state_shape)
            cls._qwen4_pcp_head_shapes = True

    state = runner.model_state
    _wrap(state, "prepare_attn", _prepare_attn)
    _wrap(state, "preprocess_state", _preprocess_state)
    _wrap(state, "prepare_inputs", _prepare_inputs)
    counts = [0, 0, 0]
    for layer in runner.model.modules():
        if isinstance(layer, QwenGatedDeltaNetAttention):
            layer._qwen4_pcp_prefix_scan = gdn_mode == "prefix_scan"
            _install_backend(layer)
            _wrap(layer, "forward", _gdn_forward)
            counts[0] += 1
        elif isinstance(layer, Qwen4ExpQSAAttention):
            if qsa_mode == "local":
                _wrap(layer, "_run_qsa", _run_qsa)
            else:
                _wrap(layer, "forward", _replicated_qsa_forward)
            counts[1] += 1
        elif isinstance(layer, (QSAKeyStateCache, QSACompressedKeyCache)):
            _install_backend(layer)
        if getattr(layer, "ple", None) is not None:
            _wrap(layer.ple, "forward", _ple_forward)
            ngram = layer.ple.ple_embedding
            if hasattr(ngram, "_start_prefetch_impl"):
                _wrap(ngram, "_start_prefetch_impl", _ple_prefetch)
            counts[2] += 1
            # PLE short-convolution owners are registered separately.
            for child in layer.ple.modules():
                if hasattr(child, "get_attn_backend"):
                    _install_backend(child)
    if not all(counts[:2]):
        raise RuntimeError(f"Qwen4 PCP expected GDN and QSA layers, got {counts}")
    # Draft execution already receives a replicated, request-ordered batch.
    # Mark its side caches as full-cache PCP backends, without installing the
    # target's query localization or gathering its already-global HC residual.
    draft = getattr(getattr(runner, "speculator", None), "model", None)
    if draft is not None:
        for layer in draft.modules():
            if isinstance(layer, (QSAKeyStateCache, QSACompressedKeyCache)):
                _install_backend(layer)
    logger.info("Qwen4 PCP: %d GDN (%s), %d QSA (%s queries), %d ordered PLE; HC/MoE token sharded",
                counts[0], gdn_mode, counts[1], qsa_mode, counts[2])
