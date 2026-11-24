# SPDX-License-Identifier: Apache-2.0
"""Qwen4 PCP token ownership and state order, independent of GPU kernels."""

from types import SimpleNamespace

import pytest
import torch

from tests.runtime_patch.test_glm52_pcp_manager import (
    _InMemoryBlockTables, _InMemoryPCPGroup, _make_batch, _make_config,
)
from vllm_hcu.v1 import qwen4_pcp as qpcp
from vllm_hcu.v1.pcp_manager import HcuPCPManager


@pytest.mark.parametrize("pcp_size", [2, 4, 8])
@pytest.mark.parametrize("query_len", [1, 3, 7, 16, 31])
def test_qwen4_round_trip_preserves_causal_rows_and_padding(pcp_size, query_len):
    config = _make_config(pcp_size, architecture="Qwen4ExpForCausalLM", use_mla=False)
    config.parallel_config.tensor_parallel_size = 1
    config.model_config.hf_text_config = SimpleNamespace(indexer_n_heads=4)
    # Include a cached prefix, a second request, and replicated decode.
    batch = _make_batch([
        ("cached", list(range(100, 100 + query_len)), 9 + query_len, True),
        ("new", [200, 201, 202], 3, True),
        ("decode", [300], 27, False),
    ])
    managers, local, groups = [], [], []
    for rank in range(pcp_size):
        group = _InMemoryPCPGroup(rank, pcp_size)
        manager = HcuPCPManager(config, torch.device("cpu"), None,
                                _InMemoryBlockTables(), pcp_group=group)
        local_batch = manager.partition_batch(batch)
        groups.append(group)
        managers.append(manager)
        local.append(local_batch.input_ids.float().unsqueeze(1))
    for group in groups:
        group.gathered = local
    for manager, rows in zip(managers, local):
        restored = manager.restore_hidden_states(rows)
        torch.testing.assert_close(restored[:, 0], batch.input_ids.float())
        # A GDN recurrence executed in restored order is independent of layout.
        torch.testing.assert_close(restored.cumsum(0), batch.input_ids.float().unsqueeze(1).cumsum(0))
        assert manager.build_plan() is None


def test_query_view_keeps_global_requests_and_compression_addresses():
    metadata = SimpleNamespace(
        num_actual_tokens=9,
        token_to_req=torch.tensor([0, 0, 0, 0, 0, 1, 1, 1, 1]),
        logical_positions=torch.tensor([9, 10, 11, 12, 13, 0, 1, 2, 3]),
        visible_blocks=torch.tensor([2, 2, 3, 3, 3, 0, 0, 0, 1]),
        block_table=torch.tensor([[5, 7], [2, 3]]),
        slot_mapping=torch.arange(9) + 100,
        seq_lens=torch.tensor([14, 4]),
    )
    batch = qpcp.Qwen4PCPBatch(None, None, torch.tensor([0, 1, 7, 8, 0]))
    local = qpcp.query_metadata(metadata, batch)
    assert local.block_table is metadata.block_table
    assert local.slot_mapping is metadata.slot_mapping
    assert local.seq_lens is metadata.seq_lens
    assert metadata.num_actual_tokens == 9
    assert local.num_actual_tokens == 5
    assert local.logical_positions.tolist() == [9, 10, 2, 3, 9]
    assert local.token_to_req.tolist() == [0, 0, 1, 1, 0]


def test_step_context_is_restored_after_failure():
    assert qpcp._BATCH.get() is None
    with pytest.raises(ValueError), qpcp.qwen4_pcp_step_scope():
        qpcp._BATCH.set(object())
        raise ValueError("failed forward")
    assert qpcp._BATCH.get() is None


def test_ple_prefetch_uses_complete_ordered_input():
    global_ids = torch.tensor([11, 12, 13, 14, 15])
    local_ids = torch.tensor([11, 15])
    seen = []
    ngram = SimpleNamespace(_qwen4_pcp_start_prefetch_impl=lambda *args: seen.append(args))
    batch = qpcp.Qwen4PCPBatch(
        SimpleNamespace(_global_batch=SimpleNamespace(input_ids=global_ids)),
        None, torch.tensor([0, 4]),
    )
    qloc = torch.tensor([0, 5])
    context = torch.tensor([[4, 7]])
    with qpcp.qwen4_pcp_step_scope():
        qpcp._BATCH.set(batch)
        qpcp._ple_prefetch(ngram, local_ids, qloc, context)
    assert seen[0][0] is global_ids
    assert seen[0][1] is qloc
    assert seen[0][2] is context


@pytest.mark.parametrize("pcp_size", [2, 4, 8])
def test_pure_decode_is_replicated_without_gather(pcp_size):
    config = _make_config(pcp_size, architecture="Qwen4ExpForCausalLM", use_mla=False)
    batch = _make_batch([
        ("first", [101], 97, False),
        ("second", [202], 21, False),
        ("third", [303], 256, False),
    ])
    for rank in range(pcp_size):
        manager = HcuPCPManager(
            config, torch.device("cpu"), None, _InMemoryBlockTables(),
            pcp_group=_InMemoryPCPGroup(rank, pcp_size),
        )
        local = manager.partition_batch(batch, padded_num_tokens=8)
        with qpcp.qwen4_pcp_step_scope():
            qpcp.bind_qwen4_pcp_batch(manager, local)
            context = qpcp._BATCH.get()
            restored = context.gather(local.input_ids.float().unsqueeze(1))
            torch.testing.assert_close(restored[:, 0], batch.input_ids.float())
            assert restored.shape[0] == batch.num_tokens
            assert context.is_decode


def test_replicated_qsa_reference_uses_global_positions_and_hidden_rows():
    full = torch.arange(18).reshape(6, 3).float()
    indices = torch.tensor([0, 5, 0])
    positions = torch.tensor([11, 12, 13, 14, 15, 16])
    seen = []

    def native_forward(pos, hidden):
        seen.append((pos, hidden))
        return hidden + pos.unsqueeze(1)

    manager = SimpleNamespace(
        _global_has_prefill=True,
        restore_hidden_states=lambda hidden: full,
    )
    batch = qpcp.Qwen4PCPBatch(manager, None, indices, positions)
    layer = SimpleNamespace(_qwen4_pcp_forward=native_forward)
    with qpcp.qwen4_pcp_step_scope():
        qpcp._BATCH.set(batch)
        result = qpcp._replicated_qsa_forward(layer, positions[indices], full[indices])
    assert seen[0][0] is positions
    assert seen[0][1] is full
    torch.testing.assert_close(result, (full + positions.unsqueeze(1))[indices])
