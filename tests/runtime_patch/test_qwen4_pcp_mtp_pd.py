# SPDX-License-Identifier: Apache-2.0
"""Reconstruct real packed state bytes across PCP widths and MTP decisions."""
from types import SimpleNamespace

import pytest
import torch

from vllm_hcu.model_executor.layers.attention.pcp import replicated_mtp_batch_scope
from vllm_hcu.v1.qwen4_pcp_config import is_qwen4_pcp, validate_qwen4_pcp
from vllm_hcu.v1.qwen4_pcp_mtp import install_qwen4_pcp_mtp, sync_qwen4_pcp_sampler_output
from vllm_hcu.v1.qwen4_pcp_pd import gdn_transfer_segments
from tests.runtime_patch.test_hcu_mooncake_contract import mooncake, _worker, _metadata


def _state(parts, rank, dim_first):
    # Distinct Q/K/V values catch an incorrect slice of the concatenated conv.
    conv = torch.arange(5 * 56, dtype=torch.float32).reshape(5, 56).bfloat16()
    chunks = conv.split([16, 16, 24], dim=1)
    conv = torch.cat([chunk.chunk(parts, dim=1)[rank] for chunk in chunks], dim=1)
    if dim_first:
        conv = conv.T.contiguous()
    recurrent = torch.arange(8 * 3 * 2, dtype=torch.float32).reshape(8, 3, 2)
    recurrent = recurrent.chunk(parts)[rank].contiguous()
    packed = torch.cat([conv.contiguous().view(torch.uint8).flatten(),
                        recurrent.view(torch.uint8).flatten()])
    return packed, (list(conv.shape), conv.element_size(),
                    list(recurrent.shape), recurrent.element_size())


@pytest.mark.parametrize("source_size,destination_size", [(2, 1), (4, 1), (8, 1),
                                                         (4, 2), (2, 4), (1, 4)])
@pytest.mark.parametrize("dim_first", [True, False])
def test_head_state_round_trip_preserves_every_byte(source_size, destination_size, dim_first):
    for destination_rank in range(destination_size):
        expected, destination_layout = _state(destination_size, destination_rank, dim_first)
        result = torch.full((len(expected) + 37,), 255, dtype=torch.uint8)
        writes = torch.zeros_like(result, dtype=torch.int32)
        for source_rank in range(source_size):
            source, source_layout = _state(source_size, source_rank, dim_first)
            segments = gdn_transfer_segments(
                source_layout, destination_layout, source_size, source_rank,
                destination_size, destination_rank, 16, 24,
            )
            for so, do, length in segments:
                result[do:do+length].copy_(source[so:so+length])
                writes[do:do+length] += 1
        torch.testing.assert_close(result[:len(expected)], expected)
        assert writes[:len(expected)].eq(1).all(), "head ranges overlap or leave holes"
        assert writes[len(expected):].eq(0).all(), "page padding was overwritten"


def test_mtp_window_mismatch_is_rejected_before_copy():
    _, source = _state(4, 0, False)
    _, destination = _state(1, 0, False)
    destination[0][0] += 3
    with pytest.raises(ValueError, match="matching P/D MTP"):
        gdn_transfer_segments(source, destination, 4, 0, 1, 0, 16, 24)


def test_connector_rdma_descriptors_reassemble_heads_and_send_replicas_once(mooncake):
    import asyncio
    import ctypes
    import msgspec
    from vllm.v1.kv_cache_interface import FullAttentionSpec, MambaSpec

    expected, destination_layout = _state(1, 0, False)
    # Different P/D strides, null state slots, group IDs and physical block IDs.
    destination = torch.full((5, len(expected) + 37), 255, dtype=torch.uint8)
    destination_qsa = torch.full((5, 32), 255, dtype=torch.uint8)
    gdn_name, qsa_name = "model.layers.0.linear_attn", "model.layers.1.self_attn"
    destination_regions = [
        mooncake.TransferRegion(gdn_name, 0, destination.data_ptr(), destination.stride(0),
                                len(expected), 1, 5),
        mooncake.TransferRegion(qsa_name, 1, destination_qsa.data_ptr(), 32, 8, 0, 5),
    ]
    source_qsa = torch.arange(3 * 24, dtype=torch.uint8).reshape(3, 24)
    replica_descriptors = 0
    for rank in range(4):
        packed, layout = _state(4, rank, False)
        source = torch.full((3, len(packed) + 19), 99, dtype=torch.uint8)
        source[2, :len(packed)].copy_(packed)
        worker = _worker(mooncake, blocks_first=True, tp_size=1)
        worker.pcp_rank = rank
        worker._qwen4_gdn_head_size = 4
        worker._qwen4_gdn_layouts = {gdn_name: layout}
        worker.model_config = SimpleNamespace(hf_text_config=SimpleNamespace(
            linear_num_key_heads=8, linear_key_head_dim=2,
            linear_num_value_heads=8, linear_value_head_dim=3))
        worker.kv_cache_config = SimpleNamespace(kv_cache_groups=[
            SimpleNamespace(kv_cache_spec=FullAttentionSpec(
                block_size=16, num_kv_heads=1, head_size=2, dtype=torch.float16)),
            SimpleNamespace(kv_cache_spec=MambaSpec(
                block_size=16, shapes=(tuple(layout[0]), tuple(layout[2])),
                dtypes=(torch.bfloat16, torch.float32))),
        ])
        source_regions = [
            mooncake.TransferRegion(gdn_name, 0, source.data_ptr(), source.stride(0),
                                    len(packed), 1, 3),
            mooncake.TransferRegion(qsa_name, 1, source_qsa.data_ptr(), 24, 8, 0, 3),
        ]
        metadata = _metadata(mooncake, remote_tp_size=1,
            req_blocks={"request": ("transfer", [[4], [0, 3]])},
            qwen4_gdn_layouts={gdn_name: destination_layout})
        metadata = msgspec.msgpack.decode(msgspec.msgpack.encode(metadata),
                                         type=mooncake.MooncakeXferMetadata)
        local, remote = worker._qwen4_head_transfer_regions(
            metadata, source_regions, destination_regions)
        replica_descriptors += sum(region.layer_name == qsa_name for region in local)
        send = SimpleNamespace(local_block_ids=[[1], [0, 2]])
        src, dst, sizes, errors, message = asyncio.run(worker._build_transfer_params(
            [("request", send)], metadata, local, remote))
        assert not errors and message is None
        for source_ptr, destination_ptr, size in zip(src, dst, sizes):
            ctypes.memmove(destination_ptr, source_ptr, size)
    assert replica_descriptors == 1
    torch.testing.assert_close(destination[3, :len(expected)], expected)
    assert destination[3, len(expected):].eq(255).all()
    assert destination[[0, 1, 2, 4]].eq(255).all()
    torch.testing.assert_close(destination_qsa[4, :8], source_qsa[1, :8])
    assert destination_qsa[4, 8:].eq(255).all()


def test_verification_commits_tokens_and_rollback_counts_in_existing_buffers():
    payloads = []

    class Group:
        def broadcast(self, payload, src):
            assert src == 0
            if not payloads:
                payloads.append(payload.clone())
            return payloads[0].clone()

    runner = SimpleNamespace(_qwen4_pcp_mtp_group=Group())
    source = (SimpleNamespace(sampled_token_ids=torch.tensor([[11, 12, 99], [20, 99, 99]])),
              torch.tensor([2, 1], dtype=torch.int32), torch.tensor([2, 3], dtype=torch.int32))
    other = (SimpleNamespace(sampled_token_ids=torch.full((2, 3), 77)),
             torch.tensor([3, 3], dtype=torch.int32), torch.tensor([1, 1], dtype=torch.int32))
    aliases = [other[0].sampled_token_ids, other[1], other[2]]
    # Outside replicated MTP the hook must not synchronize or mask anything.
    assert sync_qwen4_pcp_sampler_output(runner, other) is other
    assert not payloads
    with replicated_mtp_batch_scope():
        sync_qwen4_pcp_sampler_output(runner, source)
        sync_qwen4_pcp_sampler_output(runner, other)
    assert other[0].sampled_token_ids is aliases[0]
    assert other[1] is aliases[1] and other[2] is aliases[2]
    assert other[0].sampled_token_ids.tolist() == [[11, 12, -1], [20, -1, -1]]
    assert other[1].tolist() == [2, 1] and other[2].tolist() == [2, 3]
    assert other[0].num_sampled is other[1] and other[0].num_rejected is other[2]


def test_each_draft_step_uses_the_authoritative_token_before_its_next_forward(monkeypatch):
    import vllm.distributed

    calls = []
    group = SimpleNamespace(world_size=4, broadcast=lambda tokens, src: (
        calls.append(tokens.clone()) or torch.tensor([11])))
    monkeypatch.setattr(vllm.distributed, "get_pcp_group", lambda: group)
    runner = SimpleNamespace(
        vllm_config=SimpleNamespace(
            model_config=SimpleNamespace(architectures=["Qwen4ExpForCausalLM"]),
            parallel_config=SimpleNamespace(prefill_context_parallel_size=4)),
        speculator=SimpleNamespace(sample_draft=lambda: torch.tensor([7])),
    )
    install_qwen4_pcp_mtp(runner)
    installed = runner.speculator.sample_draft
    install_qwen4_pcp_mtp(runner)
    assert runner.speculator.sample_draft is installed
    assert installed().item() == 7 and not calls
    with replicated_mtp_batch_scope():
        for _ in range(3):
            assert installed().item() == 11
    assert len(calls) == 3


def test_decode_waits_for_all_producer_head_owners(mooncake):
    import asyncio

    async def run():
        worker = _worker(mooncake, blocks_first=True, tp_size=1)
        worker.pp_size = 1
        worker._tp_size = {"engine": 1}
        worker._remote_agents = {"engine": {rank: {0: f"worker-{rank}"} for rank in range(4)}}
        worker._remote_pcp_info = {"engine": (4, False)}
        worker._remote_qwen4_head_sharded = {"engine": True}
        contacted = []

        async def receive(addr, metas):
            contacted.append(addr)

        worker.receive_kv_from_single_worker = receive
        pull = mooncake.PullReqMeta("request", "transfer", [[1]], "engine", "bootstrap")
        worker.receive_kv("engine", {"request": pull})
        await asyncio.sleep(0)
        assert sorted(contacted) == [f"worker-{rank}" for rank in range(4)]
        assert pull.pull_tasks_count == 4
        for rank in range(4):
            worker.process_pulling_result(mooncake.MooncakeXferResponse(
                status=mooncake.MooncakeXferResponseStatus.FINISH, ok_reqs=["request"]),
                {"request": pull})
            assert bool(worker.finished_recving_reqs) == (rank == 3)
        assert worker.finished_recving_reqs == {"request"}

    asyncio.run(run())


@pytest.mark.parametrize("architecture", ["Qwen4ExpForCausalLM", "Qwen4ExpMTP"])
def test_qwen4_mtp_and_mooncake_admission(architecture):
    config = SimpleNamespace(
        use_v2_model_runner=True,
        model_config=SimpleNamespace(architectures=[architecture], enforce_eager=True,
                                     is_multimodal_model=False,
                                     hf_text_config=SimpleNamespace(indexer_n_heads=4,
                                         linear_num_key_heads=16, linear_num_value_heads=48)),
        parallel_config=SimpleNamespace(prefill_context_parallel_size=4,
            tensor_parallel_size=1, pipeline_parallel_size=1,
            decode_context_parallel_size=1, enable_expert_parallel=True, enable_eplb=False),
        speculative_config=SimpleNamespace(method="mtp", draft_sample_method="greedy"),
        lora_config=None, kv_transfer_config=SimpleNamespace(kv_connector="MooncakeConnector"),
        additional_config={},
    )
    assert is_qwen4_pcp(config)
    validate_qwen4_pcp(config)
    assert config.additional_config["qwen4_pcp_gdn_mode"] == "head"
    config.speculative_config.draft_sample_method = "probabilistic"
    with pytest.raises(ValueError, match="greedy draft"):
        validate_qwen4_pcp(config)
