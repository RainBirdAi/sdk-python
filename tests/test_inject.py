"""Inject batching: ``_ops.inject_batches`` and how both sessions use it.

Bodies are encoded once by the SDK (``_http.encode_json``) and sent as those exact bytes, at most
``MAX_INJECT_BYTES`` each, one request at a time. A call checks every fact first, so it either
sends all of its batches or none.
"""

from __future__ import annotations

import json
import math
import types
from typing import Any

import anyio
import httpx
import pytest

import rainbird_ai
from rainbird_ai import (
    MAX_INJECT_BYTES,
    AsyncRainbird,
    InvalidFactError,
    RainbirdConfigurationError,
    Session,
    _ops,
)
from rainbird_ai._http import encode_json
from tests.conftest import API_KEY, BASE_URL, KM_ID, FakeRainbird

FACT = {"subject": "Tom", "relationship": "speaks", "object": "German", "certainty": 100}


def _facts(requests: list[Any]) -> list[list[dict[str, Any]]]:
    return [json.loads(r.content) for r in requests]


class TestInjectBatches:
    def test_default_limit_is_100_kb_and_exported(self) -> None:
        assert MAX_INJECT_BYTES == _ops.MAX_INJECT_BYTES == 100_000
        assert "MAX_INJECT_BYTES" in rainbird_ai.__all__

    def test_one_request_per_batch_with_the_exact_bytes(self) -> None:
        requests = _ops.inject_batches("sid", [FACT, FACT])
        assert len(requests) == 1
        request = requests[0]
        assert (request.method, request.path, request.json) == ("POST", "sid/inject", None)
        assert request.content == encode_json([FACT, FACT])
        assert dict(request.headers) == {"Content-Type": "application/json"}

    def test_a_body_of_exactly_the_limit_fits(self, monkeypatch: pytest.MonkeyPatch) -> None:
        facts = [FACT] * 3
        exact = len(encode_json(facts))
        monkeypatch.setattr(_ops, "MAX_INJECT_BYTES", exact)
        assert _facts(_ops.inject_batches("s", facts)) == [facts]
        monkeypatch.setattr(_ops, "MAX_INJECT_BYTES", exact - 1)
        assert [len(b) for b in _facts(_ops.inject_batches("s", facts))] == [2, 1]

    def test_every_body_fits_order_is_kept_and_packing_is_greedy(self) -> None:
        facts = [{**FACT, "subject": f"P{i}", "object": "x" * (i % 300)} for i in range(2000)]
        requests = _ops.inject_batches("s", facts)
        assert len(requests) > 1
        assert all(len(r.content) <= MAX_INJECT_BYTES for r in requests)
        batches = _facts(requests)
        assert [f for b in batches for f in b] == facts
        for batch, following in zip(batches, batches[1:], strict=False):
            assert len(encode_json([*batch, following[0]])) > MAX_INJECT_BYTES

    def test_sizes_count_utf8_bytes(self, monkeypatch: pytest.MonkeyPatch) -> None:
        fact = {**FACT, "object": "é" * 10}  # 10 characters, 20 bytes
        monkeypatch.setattr(_ops, "MAX_INJECT_BYTES", len(encode_json([fact, fact])) - 1)
        assert len(_ops.inject_batches("s", [fact, fact])) == 2

    def test_batch_size_caps_the_count(self) -> None:
        assert [len(b) for b in _facts(_ops.inject_batches("s", [FACT] * 7, batch_size=3))] == [
            3,
            3,
            1,
        ]

    @pytest.mark.parametrize("bad", [0, -2, 2.5, True, "3"])
    def test_batch_size_must_be_an_int_of_one_or_more(self, bad: Any) -> None:
        with pytest.raises(RainbirdConfigurationError, match="batch_size"):
            _ops.inject_batches("s", [FACT], batch_size=bad)

    def test_a_fact_too_big_for_any_request_is_refused_up_front(self) -> None:
        big = {**FACT, "object": "x" * MAX_INJECT_BYTES}
        with pytest.raises(InvalidFactError, match="fact 2 is"):
            _ops.inject_batches("s", [FACT, FACT, big])

    @pytest.mark.parametrize("value", [math.nan, math.inf, object()])
    def test_a_fact_json_cannot_carry_is_an_invalid_fact(self, value: object) -> None:
        with pytest.raises(InvalidFactError, match="fact 1 cannot be sent as JSON"):
            _ops.inject_batches("s", [FACT, {**FACT, "metadata": {"score": value}}])


class TestMetadataMustBePlainJson:
    @pytest.mark.parametrize("value", [math.nan, math.inf, object(), {1, 2}])
    def test_refused_before_any_request(
        self, client: rainbird_ai.Rainbird, fake: FakeRainbird, value: object
    ) -> None:
        session = client.start(KM_ID)
        with pytest.raises(InvalidFactError, match="metadata must be plain JSON"):
            session.inject({**FACT, "metadata": {"score": value}})
        assert fake.calls("/inject") == []

    def test_plain_metadata_is_forwarded(
        self, client: rainbird_ai.Rainbird, fake: FakeRainbird
    ) -> None:
        session: Session = client.start(KM_ID)
        session.inject({**FACT, "metadata": {"source": "user", "tags": ["a"], "n": 1.5}})
        assert fake.last.json[0]["metadata"] == {"source": "user", "tags": ["a"], "n": 1.5}

    def test_any_mapping_is_accepted(
        self, client: rainbird_ai.Rainbird, fake: FakeRainbird
    ) -> None:
        session = client.start(KM_ID)
        session.inject({**FACT, "metadata": types.MappingProxyType({"source": "user"})})
        assert fake.last.json[0]["metadata"] == {"source": "user"}


class TestDecideChecksFactSizeBeforeStarting:
    BIG = ("Tom", "note", "x" * (MAX_INJECT_BYTES + 1))

    def test_sync(self, client: rainbird_ai.Rainbird, fake: FakeRainbird) -> None:
        with pytest.raises(InvalidFactError, match="fact 0 is"):
            client.decide("speaks", km_id=KM_ID, subject="Tom", facts=[self.BIG])
        assert fake.requests == []  # no session was started

    @pytest.mark.anyio
    async def test_async(self, aclient: AsyncRainbird, fake: FakeRainbird) -> None:
        with pytest.raises(InvalidFactError, match="fact 0 is"):
            await aclient.decide("speaks", km_id=KM_ID, subject="Tom", facts=[self.BIG])
        assert fake.requests == []


@pytest.mark.anyio
class TestConcurrentAsyncInjects:
    async def test_concurrent_injects_on_one_session_do_not_interleave(
        self, fake: FakeRainbird
    ) -> None:
        async def handler(request: httpx.Request) -> httpx.Response:
            await anyio.sleep(0)  # yield, so unserialised batches would interleave
            return fake.handle(request)

        http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        rb = AsyncRainbird(api_key=API_KEY, base_url=BASE_URL, http_client=http)
        session = await rb.start(KM_ID)
        big = "x" * 900
        first = [(f"A{i}", "rel", big) for i in range(300)]  # about 3 batches each
        second = [(f"B{i}", "rel", big) for i in range(300)]
        async with anyio.create_task_group() as tg:
            tg.start_soon(session.inject, first)
            tg.start_soon(session.inject, second)
        await http.aclose()

        bodies = [c.json for c in fake.calls("/inject")]
        assert len(bodies) >= 6
        owners = [{f["subject"][0] for f in body} for body in bodies]
        assert all(len(o) == 1 for o in owners)
        order = [o.pop() for o in owners]
        assert order == sorted(order) or order == sorted(order, reverse=True)  # AAA BBB, no ABAB


class TestFormerBatchConstant:
    def test_max_inject_batch_still_imports_but_warns(self) -> None:
        with pytest.warns(DeprecationWarning, match="MAX_INJECT_BATCH is deprecated") as record:
            from rainbird_ai.client import MAX_INJECT_BATCH
        assert MAX_INJECT_BATCH == 250
        assert record[0].filename == __file__

    def test_unknown_attributes_still_raise(self) -> None:
        import rainbird_ai.client as client_module

        with pytest.raises(AttributeError):
            _ = client_module.NOT_A_NAME  # type: ignore[attr-defined]
