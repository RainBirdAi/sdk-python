"""Full evidence trees (``?full=true``) and ``filter=`` on ``GET /analysis/file``.

``evidence(..., full=True)`` returns the nested tree. ``evidence_tree()`` builds its list from one
``?full=true`` request and fetches only what that response does not expand, so its result is the
same as a node-by-node walk; it falls back to that walk on 413, on a tree too deep to parse and
on an engine that ignores ``full``.
"""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

from rainbird_ai import (
    AsyncRainbird,
    Evidence,
    PermissionDeniedError,
    Rainbird,
    RainbirdConfigurationError,
    RainbirdTimeoutError,
    RequestTooLargeError,
    UnexpectedResponseError,
    _ops,
)
from rainbird_ai._http import Repeated, clean_params
from rainbird_ai.models import Condition, ExpressionCondition
from tests.conftest import (
    API_KEY,
    BASE_URL,
    EVIDENCE_LEAVES,
    EVIDENCE_ROOT,
    KM_ID,
    MAP_SOURCE,
    RBLANG,
    FakeRainbird,
)

ROOT = EVIDENCE_ROOT["factID"]
IF_FACT, AF_FACT = list(EVIDENCE_LEAVES)


def node(fact_id: str, *children: str, expression_facts: tuple[str, ...] = ()) -> dict[str, Any]:
    """An evidence node whose rule has one relationship condition per child."""
    body: dict[str, Any] = {
        "factID": fact_id,
        "source": "rule" if children or expression_facts else "injection",
        "fact": {
            "subject": {"type": "person", "value": "Tom", "dataType": "string"},
            "relationship": {"type": f"rel {fact_id}"},
            "object": {"type": "thing", "value": fact_id, "dataType": "string"},
            "certainty": 100,
        },
    }
    if children or expression_facts:
        conditions: list[dict[str, Any]] = [
            {"factID": child, "relationship": "r", "subject": "Tom", "object": child}
            for child in children
        ]
        if expression_facts:
            conditions.append(
                {
                    "expression": {
                        "text": "count(...) > 0",
                        "value": "true",
                        "functions": {
                            "count(...)": {"facts": [{"factID": f} for f in expression_facts]}
                        },
                    },
                    "wasMet": True,
                }
            )
        body["rule"] = {"bindings": {"S": "Tom"}, "conditions": conditions}
    return body


def evidence_calls(fake: FakeRainbird) -> list[tuple[str, str]]:
    return [(c.path.split("/")[3], c.query) for c in fake.calls("/analysis/evidence/")]


@pytest.fixture
def session(client: Rainbird):  # type: ignore[no-untyped-def]
    return client.start(KM_ID)


# --------------------------------------------------------------------------- evidence(full=True)


class TestFullEvidence:
    def test_sends_full_true_and_nests_the_conditions(
        self, session: Any, fake: FakeRainbird
    ) -> None:
        root = session.evidence(ROOT, full=True)
        assert evidence_calls(fake) == [(ROOT, "full=true")]
        lives_in, language, expression = root.rule.conditions
        assert isinstance(lives_in, Condition) and isinstance(lives_in.evidence, Evidence)
        assert (
            lives_in.evidence.fact_id == IF_FACT
            and lives_in.evidence.raw == EVIDENCE_LEAVES[IF_FACT]
        )
        assert language.evidence is not None and language.evidence.fact_id == AF_FACT
        assert not lives_in.repeated and lives_in.evidence_error is None
        assert "evidence" not in expression.raw  # expression conditions are left as they are
        assert root.raw["rule"]["conditions"][0]["evidence"] == EVIDENCE_LEAVES[IF_FACT]

    def test_repeated_missing_and_engine_made_facts(self, session: Any, fake: FakeRainbird) -> None:
        fake.evidence.update(
            {
                "R": node("R", "A", "B", "WA:XX:1", "MISSING"),
                "A": node("A", "B"),
                "B": node("B"),
                "WA:XX:1": node("WA:XX:1"),
            }
        )
        root = session.evidence("R", full=True)
        a, b, engine_made, missing = root.rule.conditions
        assert a.evidence is not None and a.evidence.rule is not None
        assert a.evidence.rule.conditions[0].evidence.fact_id == "B"  # depth first: B under A
        assert b.repeated is True and b.evidence is None  # shown once, under A
        assert (engine_made.evidence, engine_made.repeated, engine_made.evidence_error) == (
            None,
            False,
            None,
        )
        assert missing.evidence_error == "fact not found"

    def test_function_facts_carry_their_nested_evidence(
        self, session: Any, fake: FakeRainbird
    ) -> None:
        fake.evidence.update(
            {"R": node("R", expression_facts=("E",)), "E": node("E", "E1"), "E1": node("E1")}
        )
        fake.evidence["R"]["rule"]["conditions"].append(
            {"factID": "E", "relationship": "r", "subject": "Tom", "object": "E"}
        )
        expression, later = session.evidence("R", full=True).rule.conditions
        assert isinstance(expression, ExpressionCondition)
        nested = expression.fact_evidence["E"]  # E is expanded under the function...
        assert nested.fact_id == "E" and nested.rule is not None
        assert nested.rule.conditions[0].evidence.fact_id == "E1"
        assert later.repeated is True and later.evidence is None  # ...so this one is "repeated"

    def test_plain_conditions_have_no_nested_evidence_and_a_short_repr(self, session: Any) -> None:
        condition = session.evidence(ROOT).rule.conditions[0]
        assert (condition.evidence, condition.repeated, condition.evidence_error) == (
            None,
            False,
            None,
        )
        nested = session.evidence(ROOT, full=True).rule.conditions[0]
        assert "evidence=" not in repr(nested) and "WA:IF" in repr(nested)

    def test_too_large_is_request_too_large(self, session: Any, fake: FakeRainbird) -> None:
        fake.full_evidence_too_large = True
        with pytest.raises(RequestTooLargeError, match="too large"):
            session.evidence(ROOT, full=True)

    def test_sends_the_evidence_key(self, session: Any, fake: FakeRainbird) -> None:
        fake.require_evidence_key = "secret"
        assert session.evidence(ROOT, full=True, evidence_key="secret").fact_id == ROOT
        assert fake.last.headers["x-evidence-key"] == "secret"


# --------------------------------------------------------------------------- evidence_tree()


class TestEvidenceTreeUsesOneRequest:
    def test_same_list_as_the_node_by_node_walk(self, session: Any, fake: FakeRainbird) -> None:
        fake.evidence.update(
            {
                "R": node("R", "A", "B"),
                "A": node("A", "B", "C"),
                "B": node("B", "A"),
                "C": node("C"),
            }
        )
        tree = session.evidence_tree("R")
        assert evidence_calls(fake) == [("R", "full=true")]
        walked = session.evidence_tree("R", full=False)
        assert tree == walked
        assert [n.fact_id for n in tree] == ["R", "A", "B", "C"]
        # every node has the single-fact shape, without the nested keys
        assert [n.raw for n in tree] == [fake.evidence[f] for f in ("R", "A", "B", "C")]

    def test_facts_the_full_response_does_not_expand_are_fetched_alone(
        self, session: Any, fake: FakeRainbird
    ) -> None:
        fake.nest_function_facts = False  # engines before 4.125.0 nest conditions only
        fake.evidence.update(
            {
                "R": node("R", "A", "WA:XX:1", expression_facts=("E",)),
                "A": node("A"),
                "WA:XX:1": node("WA:XX:1"),
                "E": node("E"),
            }
        )
        tree = session.evidence_tree("R")
        assert [n.fact_id for n in tree] == ["R", "A", "WA:XX:1", "E"]
        assert evidence_calls(fake) == [("R", "full=true"), ("WA:XX:1", ""), ("E", "")]
        assert tree == session.evidence_tree("R", full=False)

    def test_function_facts_nested_by_the_engine_need_no_extra_request(
        self, session: Any, fake: FakeRainbird
    ) -> None:
        # Engine 4.125.0+ nests evidence under expression-function facts too (RB-8463). E is met
        # first inside count(...) and carries its subtree there; the later condition on E is
        # only "repeated".
        fake.evidence.update(
            {
                "R": node("R", expression_facts=("E",)),
                "E": node("E", "E1"),
                "E1": node("E1", "E2"),
                "E2": node("E2"),
            }
        )
        fake.evidence["R"]["rule"]["conditions"].append(
            {"factID": "E", "relationship": "r", "subject": "Tom", "object": "E"}
        )
        tree = session.evidence_tree("R")
        assert [n.fact_id for n in tree] == ["R", "E", "E1", "E2"]
        assert evidence_calls(fake) == [("R", "full=true")]  # one request for the whole tree
        assert [n.raw for n in tree] == [fake.evidence[f] for f in ("R", "E", "E1", "E2")]
        assert tree == session.evidence_tree("R", full=False)

    def test_falls_back_to_the_walk_on_a_server_error(
        self, session: Any, fake: FakeRainbird, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr("time.sleep", lambda _: None)  # skip the retry back-off
        for _ in range(3):  # the first try and both retries of the full request
            fake.fail_next(500, {"err": ["engine failed"]})
        tree = session.evidence_tree(ROOT)
        assert [n.fact_id for n in tree] == [ROOT, IF_FACT, AF_FACT]
        assert evidence_calls(fake)[-3:] == [(ROOT, ""), (IF_FACT, ""), (AF_FACT, "")]

    def test_falls_back_to_the_walk_on_a_timeout(
        self, session: Any, fake: FakeRainbird, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        real_send = type(session)._send

        def send(self: Any, request: Any, *args: Any) -> Any:
            if (request.params or {}).get("full"):  # the ?full=true request
                raise RainbirdTimeoutError("read timed out", method="GET", url="x")
            return real_send(self, request, *args)

        monkeypatch.setattr(type(session), "_send", send)
        tree = session.evidence_tree(ROOT)
        assert [n.fact_id for n in tree] == [ROOT, IF_FACT, AF_FACT]
        assert evidence_calls(fake) == [(ROOT, ""), (IF_FACT, ""), (AF_FACT, "")]

    def test_a_root_the_server_names_differently_appears_once(
        self, session: Any, fake: FakeRainbird
    ) -> None:
        # "alias" answers with factID "R", and R's child points back at "R".
        fake.evidence.update({"alias": node("R", "A"), "R": node("R", "A"), "A": node("A", "R")})
        for full in (True, False):
            assert [n.fact_id for n in session.evidence_tree("alias", full=full)] == ["R", "A"]

    def test_falls_back_to_the_walk_on_413(self, session: Any, fake: FakeRainbird) -> None:
        fake.full_evidence_too_large = True
        tree = session.evidence_tree(ROOT)
        assert [n.fact_id for n in tree] == [ROOT, IF_FACT, AF_FACT]
        assert evidence_calls(fake) == [
            (ROOT, "full=true"),
            (ROOT, ""),
            (IF_FACT, ""),
            (AF_FACT, ""),
        ]

    def test_an_engine_that_ignores_full_still_gives_the_whole_tree(
        self, session: Any, fake: FakeRainbird
    ) -> None:
        fake.supports_full_evidence = False  # answers the root only, like engines before 4.123.0
        tree = session.evidence_tree(ROOT)
        assert [n.fact_id for n in tree] == [ROOT, IF_FACT, AF_FACT]
        assert evidence_calls(fake) == [(ROOT, "full=true"), (IF_FACT, ""), (AF_FACT, "")]

    def test_other_errors_are_not_swallowed(self, session: Any, fake: FakeRainbird) -> None:
        fake.require_evidence_key = "secret"
        with pytest.raises(PermissionDeniedError):
            session.evidence_tree(ROOT)
        assert evidence_calls(fake) == [(ROOT, "full=true")]

    def test_max_depth_and_the_iterator_walk_node_by_node(
        self, session: Any, fake: FakeRainbird
    ) -> None:
        assert [n.fact_id for n in session.evidence_tree(ROOT, max_depth=0)] == [ROOT]
        assert [n.fact_id for n in session.iter_evidence_tree(ROOT)] == [ROOT, IF_FACT, AF_FACT]
        assert all(query == "" for _, query in evidence_calls(fake))

    def test_evidence_key_reaches_the_full_request(self, session: Any, fake: FakeRainbird) -> None:
        fake.require_evidence_key = "secret"
        assert len(session.evidence_tree(ROOT, evidence_key="secret")) == 3
        assert fake.last.headers["x-evidence-key"] == "secret"


class TestDeepTrees:
    DEPTH = 400  # each fact adds four JSON nesting levels: deeper than Python's parser allows

    def _client(self) -> tuple[Rainbird, list[str]]:
        nodes = {f"F{i}": node(f"F{i}", f"F{i + 1}") for i in range(self.DEPTH - 1)}
        nodes[f"F{self.DEPTH - 1}"] = node(f"F{self.DEPTH - 1}")
        calls: list[str] = []

        def nested_text(i: int) -> str:
            opening, closing = [], []
            for k in range(i, self.DEPTH):
                head = json.dumps({key: v for key, v in nodes[f"F{k}"].items() if key != "rule"})[
                    :-1
                ]
                if k < self.DEPTH - 1:
                    child = f"F{k + 1}"
                    opening.append(
                        head
                        + ', "rule": {"conditions": [{"factID": "'
                        + child
                        + '", "relationship": "r",'
                        + ' "subject": "Tom", "object": "'
                        + child
                        + '", "evidence": '
                    )
                    closing.append("}]}}")
                else:
                    opening.append(head + "}")
            return "".join(opening) + "".join(reversed(closing))

        def handler(request: httpx.Request) -> httpx.Response:
            fact_id = request.url.path.split("/")[3]
            calls.append(fact_id + ("?full" if request.url.params.get("full") else ""))
            if request.url.params.get("full") == "true":
                return httpx.Response(
                    200,
                    content=nested_text(int(fact_id[1:])).encode(),
                    headers={"content-type": "application/json"},
                )
            return httpx.Response(200, json=nodes[fact_id])

        http = httpx.Client(transport=httpx.MockTransport(handler))
        return Rainbird(api_key=API_KEY, base_url=BASE_URL, http_client=http), calls

    def test_full_evidence_too_deep_to_parse_is_an_sdk_error(self) -> None:
        rb, _ = self._client()
        with pytest.raises(UnexpectedResponseError, match="nested too deeply"):
            rb.evidence("sid", "F0", full=True)

    def test_evidence_tree_handles_a_400_fact_chain(self) -> None:
        rb, calls = self._client()
        tree = rb.resume("sid").evidence_tree("F0")
        assert [n.fact_id for n in tree] == [f"F{i}" for i in range(self.DEPTH)]
        # The index is built without recursion, so where the JSON parses (Python 3.12+ allows
        # deeper nesting) this is one request; where it does not (3.11), the walk takes over.
        assert calls[0] == "F0?full" and len(calls) in (1, self.DEPTH + 1)

    def test_evidence_tree_walks_when_the_body_is_too_deep_to_parse(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        real_json = httpx.Response.json

        def deep_json(response: httpx.Response, **kwargs: Any) -> Any:
            if response.request.url.params.get("full") == "true":
                raise RecursionError("maximum recursion depth exceeded")
            return real_json(response, **kwargs)

        monkeypatch.setattr(httpx.Response, "json", deep_json)
        rb, calls = self._client()
        with pytest.raises(UnexpectedResponseError, match="nested too deeply to parse"):
            rb.evidence("sid", "F0", full=True)
        calls.clear()
        tree = rb.resume("sid").evidence_tree("F0")
        assert len(tree) == self.DEPTH
        assert calls[0] == "F0?full" and len(calls) == self.DEPTH + 1

    def test_evidence_tree_walks_when_the_index_is_too_deep_to_build(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def too_deep(*args: Any, **kwargs: Any) -> Any:
            raise RecursionError("maximum recursion depth exceeded")

        monkeypatch.setattr(_ops, "_full_evidence_index", too_deep)
        rb, calls = self._client()
        tree = rb.resume("sid").evidence_tree("F0")  # no bare RecursionError escapes
        assert len(tree) == self.DEPTH
        assert calls[0] == "F0?full" and len(calls) == self.DEPTH + 1


@pytest.mark.anyio
class TestAsync:
    async def test_full_and_tree(self, aclient: AsyncRainbird, fake: FakeRainbird) -> None:
        session = await aclient.start(KM_ID)
        root = await session.evidence(ROOT, full=True)
        assert root.rule.conditions[0].evidence.fact_id == IF_FACT
        tree = await session.evidence_tree(ROOT)
        assert [n.fact_id for n in tree] == [ROOT, IF_FACT, AF_FACT]
        assert evidence_calls(fake) == [(ROOT, "full=true"), (ROOT, "full=true")]
        assert tree == await session.evidence_tree(ROOT, full=False)

    async def test_falls_back_on_413(self, aclient: AsyncRainbird, fake: FakeRainbird) -> None:
        session = await aclient.start(KM_ID)
        fake.full_evidence_too_large = True
        tree = await session.evidence_tree(ROOT)
        assert [n.fact_id for n in tree] == [ROOT, IF_FACT, AF_FACT]
        assert len(evidence_calls(fake)) == 4

    async def test_map_source_filter(self, aclient: AsyncRainbird, fake: FakeRainbird) -> None:
        source = await aclient.get_map_source(KM_ID, filter=["raelog", "concepts"])
        assert fake.last.query == "filter=rblang&filter=concepts"
        assert source.raelog == RBLANG and source.relationships == []


# --------------------------------------------------------------------------- filter=


class TestMapSourceFilter:
    def test_raelog_only(self, client: Rainbird, fake: FakeRainbird) -> None:
        source = client.get_map_source(KM_ID, filter="raelog")
        assert fake.last.query == "filter=rblang"
        assert source.raelog == RBLANG
        assert (source.concepts, source.relationships) == ([], [])
        assert source.raw == {"rblang": RBLANG}

    def test_parts_without_the_source_parse_as_an_empty_source(
        self, client: Rainbird, fake: FakeRainbird
    ) -> None:
        source = client.get_map_source(KM_ID, filter=["concepts", "relationships"])
        assert fake.last.query == "filter=concepts&filter=relationships"
        assert source.raelog == ""
        assert source.concepts == MAP_SOURCE["concepts"]
        assert source.relationships == MAP_SOURCE["rels"]

    def test_names_are_normalised_and_deduplicated(
        self, client: Rainbird, fake: FakeRainbird
    ) -> None:
        client.get_map_source(KM_ID, filter=[" RBLang", "raelog", "Concepts"], version="auto")
        assert fake.last.query == "version=auto&filter=rblang&filter=concepts"

    @pytest.mark.parametrize("bad", ["rels", "xml", 3, [], ["concepts", None]])
    def test_unknown_parts_are_refused_before_any_request(
        self, client: Rainbird, fake: FakeRainbird, bad: Any
    ) -> None:
        before = len(fake.requests)
        with pytest.raises(RainbirdConfigurationError, match="filter"):
            client.get_map_source(KM_ID, filter=bad)
        assert len(fake.requests) == before

    def test_an_error_body_still_raises(self, client: Rainbird, fake: FakeRainbird) -> None:
        fake.fail_next(200, {"err": ["Knowledge map is private"]})
        with pytest.raises(UnexpectedResponseError, match="private"):
            client.get_map_source(KM_ID, filter="concepts")

    def test_repeated_params_are_kept_as_a_list(self) -> None:
        assert clean_params({"filter": Repeated(["a", "b"]), "relationships": ["x", "y"]}) == {
            "filter": ["a", "b"],
            "relationships": "x,y",
        }
