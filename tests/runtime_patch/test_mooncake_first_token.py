# SPDX-License-Identifier: Apache-2.0
"""First-token handoff contracts, using real vLLM request/output classes."""

import asyncio
import importlib
import json
from types import SimpleNamespace

import httpx
import pytest
from vllm.sampling_params import RequestOutputKind, SamplingParams
from vllm.v1.engine import EngineCoreRequest, FinishReason
from vllm.v1.request import Request, RequestStatus

from vllm_hcu import mooncake_first_token_proxy as bridge
from vllm_hcu.first_token import FIRST_TOKEN_KEY
from vllm_hcu.patch.platform.framework_opt import (
    patch_completion_first_token,
    patch_output_processor,
)


def params(*, producer=False, release=False):
    return {
        "transfer_id": "xfer-test",
        "do_remote_prefill": not producer,
        "do_remote_decode": producer,
        FIRST_TOKEN_KEY: (
            {"version": 1}
            if producer
            else {
                "version": 1,
                "prompt_tokens": 3,
                "token_id": 1,
                **({"release_only": True} if release else {}),
            }
        ),
    }


def request(kv_params, *, max_tokens=4):
    return Request(
        "r",
        [0, 2, 0],
        SamplingParams(
            max_tokens=max_tokens,
            extra_args={"kv_transfer_params": kv_params},
        ),
        None,
    )


@pytest.fixture
def connector(monkeypatch):
    monkeypatch.setenv("VLLM_USE_V2_MODEL_RUNNER", "1")
    module = importlib.import_module(
        "vllm_hcu.distributed.kv_transfer.kv_connector.v1.mooncake.mooncake_connector"
    )
    obj = object.__new__(module.MooncakeConnectorScheduler)
    obj._has_mamba = True
    obj.is_kv_producer = False
    obj.is_kv_consumer = True
    obj._is_hma_required = False
    obj._reqs_need_send = {}
    obj._reqs_need_recv = {}
    obj._reqs_not_processed = set()
    return obj


def test_gdn_producer_computes_full_prompt_and_legacy_still_truncates(connector):
    new = request(params(producer=True), max_tokens=1)
    connector.on_new_request(new)
    assert new.prompt_token_ids == [0, 2, 0]
    assert new.num_prompt_tokens == 3
    old = request({"do_remote_decode": True}, max_tokens=1)
    connector.on_new_request(old)
    assert old.prompt_token_ids == [0, 2]
    assert old.num_prompt_tokens == 2


def test_decoder_preserves_prompt_boundary_and_does_not_rewind(connector):
    req = request(params())
    connector.on_new_request(req)
    connector.on_new_request(req)  # idempotent admission
    assert list(req.output_token_ids) == [1]
    assert req.prompt_token_ids == [0, 2, 0]
    assert list(req.all_token_ids) == [0, 2, 0, 1]
    assert connector.get_num_new_matched_tokens(req, 0) == (3, True)
    assert connector.get_num_new_matched_tokens(req, 2) == (1, True)

    # Exercise the actual upstream rewind condition, not a replica of it.
    from vllm.v1.core.sched.output import NewRequestData
    from vllm.v1.core.sched.scheduler import Scheduler

    req.num_computed_tokens = 3
    scheduler = SimpleNamespace(
        connector=connector,
        finished_recving_kv_req_ids={"r"},
        failed_recving_kv_req_ids=set(),
        kv_cache_manager=SimpleNamespace(cache_blocks=lambda *a: None),
    )
    Scheduler._update_waiting_for_remote_kv(scheduler, req)
    assert req.num_computed_tokens == 3  # h(N), next input is y1
    data = NewRequestData.from_request(req, ([7],), list(req.all_token_ids))
    assert data.prompt_len == 3
    assert data.prefill_token_ids == [0, 2, 0, 1]
    assert connector.get_num_new_matched_tokens(
        request({"do_remote_prefill": True}), 0
    ) == (2, True)


def test_seed_counts_against_output_budget(connector):
    from vllm.v1.core.sched.utils import check_stop

    req = request(params(), max_tokens=2)
    connector.on_new_request(req)
    req.append_output_token_ids(2)
    assert check_stop(req, 100)
    assert req.status == RequestStatus.FINISHED_LENGTH_CAPPED
    assert req.num_output_tokens == 2


@pytest.mark.parametrize("terminal", [False, True])
def test_producer_acknowledges_token_and_terminal_cache_is_freed(connector, terminal):
    connector.is_kv_consumer = False
    connector.is_kv_producer = True
    req = request(params(producer=True), max_tokens=1)
    req.append_output_token_ids(1)
    req.num_computed_tokens = 3
    req.status = (
        RequestStatus.FINISHED_STOPPED
        if terminal
        else RequestStatus.FINISHED_LENGTH_CAPPED
    )
    retained, ack = connector.request_finished(req, ([7], [8]))
    assert retained is not terminal
    assert ack[FIRST_TOKEN_KEY] == {
        "version": 1,
        "prompt_tokens": 3,
        "token_id": 1,
        "terminal": terminal,
    }
    assert ("r" in connector._reqs_need_send) is not terminal


def test_release_uses_abort_before_allocation_notification(connector):
    req = request(params(release=True), max_tokens=1)
    connector.on_new_request(req)
    assert req.abort_immediately
    assert not req.output_token_ids
    req.status = RequestStatus.FINISHED_ABORTED
    assert connector.request_finished(req, ()) == (False, None)
    assert connector._reqs_need_recv["r"] == (req, [])


def test_release_ack_does_not_reenter_scheduler_after_request_is_freed(connector):
    from vllm.v1.core.sched.scheduler import Scheduler

    module = importlib.import_module(type(connector).__module__)
    kv_params = params(release=True)
    kv_params.update(
        remote_engine_id="p-engine",
        remote_bootstrap_addr="http://127.0.0.1:18998",
    )
    req = request(kv_params, max_tokens=1)
    connector.on_new_request(req)
    assert req.abort_immediately
    req.status = RequestStatus.FINISHED_ABORTED
    # Returning False makes the real scheduler immediately delete this request.
    assert connector.request_finished(req, ()) == (False, None)
    metadata = connector.build_connector_meta(SimpleNamespace())
    pull = metadata.reqs_to_recv["p-engine"][req.request_id]
    assert pull.local_block_ids == []
    pull.pull_tasks_count = 2

    worker = object.__new__(module.MooncakeConnectorWorker)
    worker.shutdown = lambda: None
    worker.is_kv_producer = False
    worker._abandoned_pull_reqs = {}
    worker._kv_load_error = None
    worker.finished_recving_reqs = set()
    worker.note_finished_requests({req.request_id})
    scheduler = SimpleNamespace(
        connector=None, requests={}, finished_recving_kv_req_ids=set()
    )
    response = module.MooncakeXferResponse(
        status=module.MooncakeXferResponseStatus.FINISH,
        ok_reqs=[req.request_id],
    )
    for _ in range(2):
        worker.process_pulling_result(response, {req.request_id: pull})
        # Exercise the exact callback/assertion from the 1P1D decode crash.
        Scheduler._update_from_kv_xfer_finished(
            scheduler,
            SimpleNamespace(
                finished_recving=asyncio.run(worker.fetch_finished_recving_reqs()),
                finished_sending=None,
            ),
        )
    assert pull.pull_tasks_count == 0
    assert worker._kv_load_error is None


def test_rejected_request_cleanup_ignores_original_seed_length(connector):
    # AsyncLLM.notify_kv_transfer_request_rejected uses a dummy one-token
    # prompt and the original transfer metadata, with abort_immediately=True.
    req = request(params(), max_tokens=1)
    req.prompt_token_ids = [0]
    req.num_prompt_tokens = 1
    req.abort_immediately = True
    connector.on_new_request(req)
    assert not req.output_token_ids
    assert connector.request_finished(req, ()) == (False, None)
    assert connector._reqs_need_recv["r"][1] == []


def test_v1_runner_rejects_seed(connector, monkeypatch):
    monkeypatch.setenv("VLLM_USE_V2_MODEL_RUNNER", "0")
    with pytest.raises(ValueError, match="V2"):
        connector.on_new_request(request(params()))


@pytest.fixture
def tokenizer():
    from tokenizers import Tokenizer, decoders, models
    from transformers import TokenizersBackend

    tok = Tokenizer(models.BPE({"p": 0, "A": 1, "B": 2, "Ã": 3, "©": 4}, []))
    tok.decoder = decoders.ByteLevel()
    return TokenizersBackend(tokenizer_object=tok)


def test_real_output_processor_emits_only_decoder_suffix(tokenizer, monkeypatch):
    monkeypatch.setenv("VLLM_USE_V2_MODEL_RUNNER", "1")
    module = importlib.import_module(patch_output_processor.TARGET_MODULE)
    patch_output_processor.apply_to_module(module)
    proc = module.OutputProcessor(tokenizer, log_stats=False)
    sampling = SamplingParams(
        max_tokens=4,
        output_kind=RequestOutputKind.DELTA,
        extra_args={"kv_transfer_params": params()},
    )
    req = EngineCoreRequest(
        request_id="r",
        external_req_id="r",
        prompt_token_ids=[0, 2, 0],
        mm_features=None,
        sampling_params=sampling,
        pooling_params=None,
        arrival_time=0,
        lora_request=None,
        cache_salt=None,
        data_parallel_rank=None,
    )
    proc.add_request(req, None)
    state = proc.request_states["r"]
    assert state.detokenizer.output_token_ids == [1]
    state.detokenizer.update([2], False)
    out = state.make_request_output([2], None, FinishReason.LENGTH, None)
    assert out.outputs[0].text == "B"
    assert out.outputs[0].token_ids == [2]
    assert out.prompt_token_ids == [0, 2, 0]


def test_partial_utf8_seed_is_retained_until_next_token(tokenizer):
    from vllm.v1.engine.detokenizer import IncrementalDetokenizer

    from vllm_hcu.first_token import seed_output_state

    req = SimpleNamespace(
        request_id="r",
        prompt_token_ids=[0],
        sampling_params=SamplingParams(max_tokens=3),
    )
    detok = IncrementalDetokenizer.from_new_request(tokenizer, req)
    state = SimpleNamespace(detokenizer=detok)
    seed_output_state(state, 3)  # first byte of é, emits no text
    detok.update([4], False)
    assert detok.get_next_output_text(finished=True, delta=True) == "é"


def test_completion_patch_acknowledges_only_handoff_and_is_idempotent():
    from types import ModuleType

    async def run():
        class Serving:
            async def completion_stream_generator(
                self, request, engine_inputs, result_generator
            ):
                yield 'data: {"choices":[{"text":"B"}]}\n\n'
                yield 'data: {"choices":[],"usage":{}}\n\n'
                yield "data: [DONE]\n\n"

        module = ModuleType(patch_completion_first_token.TARGET_MODULE)
        module.OpenAIServingCompletion = Serving
        assert patch_completion_first_token.apply_to_module(module)
        assert not patch_completion_first_token.apply_to_module(module)
        output = [
            c
            async for c in Serving().completion_stream_generator(
                SimpleNamespace(kv_transfer_params=params()), [], None
            )
        ]
        assert json.loads(output[0][6:])[FIRST_TOKEN_KEY] == {
            "version": 1,
            "token_id": 1,
            "prompt_tokens": 3,
        }
        assert FIRST_TOKEN_KEY not in output[1]
        output = [
            c
            async for c in Serving().completion_stream_generator(
                SimpleNamespace(kv_transfer_params=None), [], None
            )
        ]
        assert FIRST_TOKEN_KEY not in output[0]

    asyncio.run(run())


def test_real_completion_callback_matches_upstream_signature():
    # Protect the real integration boundary in addition to the small SSE fake.
    module = importlib.import_module(patch_completion_first_token.TARGET_MODULE)
    patch_completion_first_token.apply_to_module(module)
    assert not patch_completion_first_token.apply_to_module(module)


def _prefill_result(*, terminal=False):
    return {
        "id": "cmpl-p",
        "created": 10,
        "model": "m",
        "choices": [
            {
                "index": 0,
                "text": "A",
                "token_ids": [1],
                "prompt_token_ids": [0, 2, 0],
                "finish_reason": "stop" if terminal else "length",
            }
        ],
        "usage": {"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4},
        "kv_transfer_params": {
            FIRST_TOKEN_KEY: {
                "version": 1,
                "prompt_tokens": 3,
                "token_id": 1,
                "terminal": terminal,
            }
        },
    }


def _decode_chunks():
    return (
        'data: {"id":"cmpl-d","created":99,"model":"m",'
        '"hcu_first_token":{"version":1,"token_id":1,"prompt_tokens":3},"choices":'
        '[{"index":0,"text":"B","token_ids":[2],"prompt_token_ids":[0,2,0],'
        '"finish_reason":"length"}]}\n\n'
        'data: {"choices":[],"usage":{"prompt_tokens":3,"completion_tokens":1,"total_tokens":4}}\n\n'
        "data: [DONE]\n\n"
    )


@pytest.mark.parametrize("first_text", ["A", ""])
@pytest.mark.parametrize("return_token_ids", [False, True])
def test_proxy_first_token_precedes_any_decoder_io_and_usage_includes_seed(
    first_text, return_token_ids
):
    async def run():
        calls = []

        async def backend(req):
            body = json.loads(req.content)
            calls.append((req.url.host, body))
            if req.url.host == "p":
                assert body["max_tokens"] == 1 and body["stream"] is False
                result = _prefill_result()
                result["choices"][0]["text"] = first_text
                return httpx.Response(200, json=result)
            assert body["max_tokens"] == 2
            assert body["prompt"] == [0, 2, 0]
            assert body["kv_transfer_params"][FIRST_TOKEN_KEY]["token_id"] == 1
            return httpx.Response(200, text=_decode_chunks())

        async with httpx.AsyncClient(transport=httpx.MockTransport(backend)) as client:
            p = {
                "client": client,
                "bootstrap_addr": "http://p:8998",
                "dp_engine_id": {0: "p0"},
            }

            # Absolute URLs let one mock client serve both roles.
            class Client:
                def __init__(self, host):
                    self.host = host

                def post(self, endpoint, **kwargs):
                    return client.post(self.host + endpoint, **kwargs)

                def stream(self, method, endpoint, **kwargs):
                    return client.stream(method, self.host + endpoint, **kwargs)

            p["client"] = Client("http://p")
            gen = bridge.stream_first_token(
                p,
                0,
                {"client": Client("http://d")},
                "/v1/completions",
                {
                    "model": "m",
                    "prompt": "test",
                    "stream": True,
                    "max_tokens": 2,
                    "return_token_ids": return_token_ids,
                    "stream_options": {"include_usage": True},
                },
                "test",
            )
            first = json.loads((await anext(gen))[6:])
            assert first["choices"][0]["text"] == first_text
            assert first[FIRST_TOKEN_KEY] == {
                "version": 1,
                "token_id": 1,
                "prompt_tokens": 3,
            }
            assert ("prompt_token_ids" in first["choices"][0]) is return_token_ids
            assert ("token_ids" in first["choices"][0]) is return_token_ids
            assert first["choices"][0]["finish_reason"] is None
            assert [host for host, _ in calls] == ["p"]
            rest = [chunk async for chunk in gen]
            second = json.loads(rest[0][6:])
            assert second["id"] == first["id"]
            assert FIRST_TOKEN_KEY not in second
            assert second["choices"][0]["text"] == "B"
            assert "prompt_token_ids" not in second["choices"][0]
            usage = json.loads(rest[1][6:])["usage"]
            assert usage == {
                "prompt_tokens": 3,
                "completion_tokens": 2,
                "total_tokens": 5,
            }
            assert rest[2] == "data: [DONE]\n\n"

    asyncio.run(run())


@pytest.mark.parametrize(
    "terminal,max_tokens,release", [(True, 4, False), (False, 1, True)]
)
def test_terminal_first_token_skips_decode_and_releases_when_needed(
    terminal, max_tokens, release
):
    async def run():
        releases = []

        async def backend(req):
            if req.url.host == "p":
                return httpx.Response(200, json=_prefill_result(terminal=terminal))
            body = json.loads(req.content)
            assert body["kv_transfer_params"][FIRST_TOKEN_KEY]["release_only"] is True
            releases.append(body)
            return httpx.Response(400, json={"error": "aborted"})

        transport = httpx.MockTransport(backend)
        async with (
            httpx.AsyncClient(base_url="http://p", transport=transport) as pclient,
            httpx.AsyncClient(base_url="http://d", transport=transport) as dclient,
        ):
            p = {
                "client": pclient,
                "bootstrap_addr": "http://p:8998",
                "dp_engine_id": {0: "p0"},
            }
            chunks = [
                c
                async for c in bridge.stream_first_token(
                    p,
                    0,
                    {"client": dclient},
                    "/v1/completions",
                    {
                        "model": "m",
                        "prompt": "p",
                        "stream": True,
                        "max_tokens": max_tokens,
                        "stream_options": {"include_usage": True},
                    },
                    "test",
                )
            ]
            assert json.loads(chunks[0][6:])["choices"][0]["finish_reason"] == (
                "stop" if terminal else "length"
            )
            assert json.loads(chunks[0][6:])[FIRST_TOKEN_KEY]["token_id"] == 1
            assert FIRST_TOKEN_KEY not in json.loads(chunks[1][6:])
            assert json.loads(chunks[1][6:])["usage"]["completion_tokens"] == 1
            assert chunks[2] == "data: [DONE]\n\n"
            await asyncio.gather(*bridge._cleanup_tasks)
            assert bool(releases) is release

    asyncio.run(run())


def test_cancel_before_prefill_finishes_eventually_releases_cache():
    async def run():
        started = asyncio.Event()
        finish = asyncio.Event()
        released = asyncio.Event()

        async def backend(req):
            if req.url.host == "p":
                started.set()
                await finish.wait()
                return httpx.Response(200, json=_prefill_result())
            released.set()
            return httpx.Response(400)

        transport = httpx.MockTransport(backend)
        async with (
            httpx.AsyncClient(base_url="http://p", transport=transport) as pclient,
            httpx.AsyncClient(base_url="http://d", transport=transport) as dclient,
        ):
            p = {
                "client": pclient,
                "bootstrap_addr": "http://p:8998",
                "dp_engine_id": {0: "p0"},
            }
            gen = bridge.stream_first_token(
                p,
                0,
                {"client": dclient},
                "/v1/completions",
                {
                    "model": "m",
                    "prompt": "p",
                    "stream": True,
                    "max_tokens": 4,
                },
                "test",
            )
            pending = asyncio.create_task(anext(gen))
            await started.wait()
            pending.cancel()
            with pytest.raises(asyncio.CancelledError):
                await pending
            finish.set()
            await asyncio.wait_for(released.wait(), timeout=2)
            await asyncio.gather(*bridge._cleanup_tasks)

    asyncio.run(run())


@pytest.mark.parametrize("old_side", ["p", "d"])
def test_mixed_versions_fail_explicitly_without_forwarding_invalid_suffix(old_side):
    async def run():
        async def backend(req):
            body = json.loads(req.content)
            if req.url.host == "p":
                result = _prefill_result()
                if old_side == "p":
                    result.pop("kv_transfer_params")
                return httpx.Response(200, json=result)
            if body["kv_transfer_params"][FIRST_TOKEN_KEY].get("release_only"):
                return httpx.Response(400)
            return httpx.Response(
                200,
                text=_decode_chunks().replace(
                    '"hcu_first_token":{"version":1,"token_id":1,"prompt_tokens":3},',
                    "",
                ),
            )

        transport = httpx.MockTransport(backend)
        async with (
            httpx.AsyncClient(base_url="http://p", transport=transport) as pclient,
            httpx.AsyncClient(base_url="http://d", transport=transport) as dclient,
        ):
            p = {
                "client": pclient,
                "bootstrap_addr": "http://p:8998",
                "dp_engine_id": {0: "p0"},
            }
            chunks = [
                c
                async for c in bridge.stream_first_token(
                    p,
                    0,
                    {"client": dclient},
                    "/v1/completions",
                    {
                        "model": "m",
                        "prompt": "p",
                        "stream": True,
                        "max_tokens": 4,
                    },
                    "test",
                )
            ]
            assert "error" in json.loads(chunks[-2][6:])
            assert '"text": "B"' not in "".join(chunks)
            await asyncio.gather(*bridge._cleanup_tasks)

    asyncio.run(run())


@pytest.mark.parametrize(
    "change",
    [
        {"stop": ["END"]},
        {"logprobs": 0},
        {"n": 2},
        {"echo": True},
        {"prompt": ["a", "b"]},
        {"stream": False},
        {"min_tokens": 2},
        {"structured_outputs": {"json": {}}},
        {"session_id": "s"},
    ],
)
def test_complex_requests_keep_legacy_path(change, monkeypatch):
    monkeypatch.setenv("VLLM_HCU_MOONCAKE_FIRST_TOKEN", "1")
    data = {"stream": True, "prompt": "p", "max_tokens": 4}
    assert bridge.eligible("/v1/completions", data)
    assert not bridge.eligible("/v1/completions", dict(data, **change))
    assert not bridge.eligible("/v1/chat/completions", data)
