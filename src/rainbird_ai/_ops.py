"""Operation builders: one function per API endpoint.

Each builder returns a :class:`~rainbird_ai._http.Request` describing the HTTP
call and how to parse its response. The sync and async clients only differ in
how they *send* these requests, so every endpoint's URL, headers, body and
parsing live here exactly once.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable, Mapping
from typing import Any, TypeVar

import httpx

from ._answers import coerce_value
from ._http import (
    NL_VERSION,
    Repeated,
    Request,
    _request_of,
    clean_key,
    encode_json,
    extract_error_messages,
    json_body,
    path_segment,
    text_body,
)
from .errors import (
    InvalidFactError,
    KnowledgeMapError,
    MapCompileError,
    NaturalLanguageError,
    RainbirdConfigurationError,
    UnexpectedResponseError,
)
from .models import (
    CreateMapResult,
    Evidence,
    ExplainResponse,
    InjectResponse,
    InteractionEvent,
    InteractResponse,
    KnowledgeMapSource,
    KnowledgeMapVersion,
    MapVersion,
    QueryResponse,
    ReadmeAdded,
    SessionFacts,
    StartResponse,
    TestRun,
    TestRunStarted,
    TestSuite,
    TestSuiteCreated,
    ValidationResult,
    _full_evidence_index,
    parse_query_response,
)

T = TypeVar("T")

# /nl/*, /maps and the map-management endpoints (/maps/{kmID}/..., /runs, /validate).
_V1_HEADERS = {"Version": NL_VERSION}
# Default HTTP timeout for calls that compile a map. The server allows 5 minutes for very large
# maps, so wait a little longer and let its own reply (or timeout error) arrive first.
COMPILE_TIMEOUT = 320.0


def _decision(response: httpx.Response) -> QueryResponse:
    body = json_body(response)
    try:
        return parse_query_response(body)
    except UnexpectedResponseError as exc:
        # Re-raise with the HTTP status and any error text the body carries (e.g. {"err": [...]}).
        errors = extract_error_messages(body)
        message = errors[0] if errors else exc.message
        raise UnexpectedResponseError(message, body=body, status_code=response.status_code) from exc


def _object(response: httpx.Response) -> dict[str, Any]:
    data = json_body(response)
    if not isinstance(data, dict):
        raise UnexpectedResponseError(
            f"expected a JSON object, got {type(data).__name__}",
            body=data,
            status_code=response.status_code,
        )
    return data


def _require(value: Any, name: str) -> str:
    if value is None or not str(value).strip():
        raise RainbirdConfigurationError(f"{name} must not be empty")
    return str(value)


# --------------------------------------------------------------------------- decisions


def start(
    km_id: str,
    *,
    use_draft: bool | None = None,
    version: int | None = None,
    context_id: str | None = None,
) -> Request[StartResponse]:
    if use_draft is not None and version is not None:
        raise RainbirdConfigurationError("use_draft and version cannot be used together")
    if version is not None and (
        not isinstance(version, int) or isinstance(version, bool) or version < 1
    ):
        raise RainbirdConfigurationError(f"version must be a positive integer, got {version!r}")

    def parse(response: httpx.Response) -> StartResponse:
        data = _object(response)
        try:
            return StartResponse.from_dict(data)
        except ValueError as exc:
            raise UnexpectedResponseError(
                str(exc), body=data, status_code=response.status_code
            ) from exc

    return Request(
        method="GET",
        path=f"start/{path_segment(km_id, 'km_id')}",
        params={"useDraft": use_draft, "version": version, "contextid": context_id},
        parse=parse,
    )


MAX_INJECT_BYTES = 100_000
"""Largest ``POST /{sessionID}/inject`` body the SDK sends, in bytes.

Rainbird documents a 100 KB limit per inject request (about 1,000 short facts) and asks for
batches to be sent one at a time, because parallel injects into one session overwrite each other.
"""


def _pack(pieces: list[bytes], max_bytes: int, max_count: int | None) -> list[bytes]:
    """Greedily join encoded facts into JSON array bodies of at most ``max_bytes`` each."""
    bodies: list[bytes] = []
    batch: list[bytes] = []
    size = 2  # "[" and "]"
    for piece in pieces:
        grown = size + len(piece) + (1 if batch else 0)  # a "," before every fact but the first
        if batch and (grown > max_bytes or (max_count is not None and len(batch) >= max_count)):
            bodies.append(b"[" + b",".join(batch) + b"]")
            batch, grown = [], 2 + len(piece)
        batch.append(piece)
        size = grown
    if batch:
        bodies.append(b"[" + b",".join(batch) + b"]")
    return bodies


def encode_inject_facts(facts: list[dict[str, Any]]) -> list[bytes]:
    """Encode each normalised fact as JSON and check it fits in one inject request on its own.

    Raises :class:`~rainbird_ai.InvalidFactError` for a fact that JSON cannot carry or that is
    over :data:`MAX_INJECT_BYTES` by itself. ``inject_batches`` uses it, and so do ``decide()``
    and the CLI to refuse such facts before a session is started.
    """
    pieces: list[bytes] = []
    for index, fact in enumerate(facts):
        try:
            piece = encode_json(fact)
        except (TypeError, ValueError) as exc:
            raise InvalidFactError(f"fact {index} cannot be sent as JSON: {exc}") from None
        if len(piece) + 2 > MAX_INJECT_BYTES:
            raise InvalidFactError(
                f"fact {index} is {len(piece):,} bytes as JSON, more than the {MAX_INJECT_BYTES:,}"
                " bytes an inject request may carry; nothing was sent"
            )
        pieces.append(piece)
    return pieces


def inject_batches(
    session_id: str, facts: list[dict[str, Any]], *, batch_size: int | None = None
) -> list[Request[InjectResponse]]:
    """``POST /{sessionID}/inject`` requests for ``facts``, in order, to be sent one at a time.

    Each body is the facts' JSON array, encoded once here (so its size is exact) and at most
    :data:`MAX_INJECT_BYTES` long; ``batch_size`` also caps the facts per request. Every fact is
    checked before a request exists, so a fact that cannot be encoded, or one that alone exceeds
    the limit, raises :class:`~rainbird_ai.InvalidFactError` and nothing is sent; a
    ``batch_size`` that is not an int of 1 or more raises
    :class:`~rainbird_ai.RainbirdConfigurationError`. Only these local checks are all or
    nothing: if the server refuses a later batch, the earlier ones have already been applied.
    """
    if batch_size is not None and (
        isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1
    ):
        raise RainbirdConfigurationError(
            f"batch_size must be an int of 1 or more, got {batch_size!r}"
        )
    pieces = encode_inject_facts(facts)
    path = f"{path_segment(session_id, 'session_id')}/inject"
    return [
        Request(
            method="POST",
            path=path,
            content=body,
            headers={"Content-Type": "application/json"},
            parse=lambda r: InjectResponse.from_dict(_object(r)),
        )
        for body in _pack(pieces, MAX_INJECT_BYTES, batch_size)
    ]


def query_body(relationship: str, *, subject: Any = None, object: Any = None) -> dict[str, Any]:
    """The ``POST /query`` body, with subject and object coerced like fact values.

    A ``date`` is sent as ``"YYYY-MM-DD"``; an unsupported value (``NaN``, a dict, ...)
    raises :class:`~rainbird_ai.errors.InvalidAnswerError` before any request is made.
    """
    body: dict[str, Any] = {"relationship": _require(relationship, "relationship")}
    if subject is not None and subject != "":
        body["subject"] = coerce_value(subject)
    if object is not None and object != "":
        body["object"] = coerce_value(object)
    return body


def query(
    session_id: str,
    relationship: str,
    *,
    subject: Any = None,
    object: Any = None,
) -> Request[QueryResponse]:
    return Request(
        method="POST",
        path=f"{path_segment(session_id, 'session_id')}/query",
        json=query_body(relationship, subject=subject, object=object),
        parse=_decision,
    )


def respond(session_id: str, answers: list[dict[str, Any]]) -> Request[QueryResponse]:
    return Request(
        method="POST",
        path=f"{path_segment(session_id, 'session_id')}/response",
        json={"answers": answers},
        parse=_decision,
    )


def undo(session_id: str) -> Request[QueryResponse]:
    return Request(
        method="POST",
        path=f"{path_segment(session_id, 'session_id')}/undo",
        json={},
        parse=_decision,
    )


# --------------------------------------------------------------------------- evidence & analysis


def _evidence_request(
    fact_id: str,
    session_id: str,
    evidence_key: str | None,
    full: bool,
    parse: Callable[[httpx.Response], T],
) -> Request[T]:
    key = clean_key(evidence_key)
    return Request(
        method="GET",
        path=(
            f"analysis/evidence/{path_segment(fact_id, 'fact_id')}/"
            f"{path_segment(session_id, 'session_id')}"
        ),
        params={"full": True} if full else None,
        headers={"x-evidence-key": key} if key else {},
        parse=parse,
    )


def evidence(
    fact_id: str, session_id: str, evidence_key: str | None = None, *, full: bool = False
) -> Request[Evidence]:
    """``GET /analysis/evidence/{factID}/{sessionID}``: one fact's evidence.

    ``full=True`` sends ``?full=true`` (engine 4.123.0 and later): the whole tree comes back
    nested in the conditions (:class:`~rainbird_ai.models.Condition` ``evidence``/``repeated``/
    ``evidence_error``). Over 8 MiB the server answers 413
    (:class:`~rainbird_ai.RequestTooLargeError`); a tree too deep to parse raises
    :class:`~rainbird_ai.UnexpectedResponseError`.
    """

    def parse(response: httpx.Response) -> Evidence:
        data = _object(response)
        try:
            return Evidence.from_dict(data)
        except RecursionError:
            raise UnexpectedResponseError(
                "the evidence tree is nested too deeply to build; walk it with evidence_tree()",
                status_code=response.status_code,
            ) from None

    return _evidence_request(fact_id, session_id, evidence_key, full, parse)


def evidence_index(
    fact_id: str, session_id: str, evidence_key: str | None = None
) -> Request[dict[str, Evidence]]:
    """``?full=true`` for :meth:`~rainbird_ai.Session.evidence_tree`: every fact in the tree,
    keyed by fact ID, each in its single-fact shape (see ``models._full_evidence_index``).

    A tree too deep to build raises :class:`~rainbird_ai.UnexpectedResponseError`, never a bare
    ``RecursionError``, so ``evidence_tree()`` falls back to walking it node by node."""

    def parse(response: httpx.Response) -> dict[str, Evidence]:
        data = _object(response)
        try:
            return _full_evidence_index(data, requested_id=str(fact_id))
        except RecursionError:
            raise UnexpectedResponseError(
                "the evidence tree is nested too deeply to build",
                status_code=response.status_code,
            ) from None

    return _evidence_request(fact_id, session_id, evidence_key, True, parse)


def interactions_json(
    session_id: str, interaction_key: str | None = None
) -> Request[list[InteractionEvent]]:
    key = clean_key(interaction_key)
    headers = {"x-interaction-key": key} if key else {}

    def parse(response: httpx.Response) -> list[InteractionEvent]:
        data = json_body(response)
        if isinstance(data, dict):
            if "event" in data:  # a single event object
                data = [data]
            else:
                for key in ("values", "events", "interactions"):
                    if isinstance(data.get(key), list):
                        data = data[key]
                        break
                else:
                    hints = extract_error_messages(data)
                    raise UnexpectedResponseError(
                        "; ".join(hints) if hints else "expected a list of interaction events",
                        body=data,
                        status_code=response.status_code,
                    )
        if not isinstance(data, list):
            raise UnexpectedResponseError(
                "expected a list of interaction events", body=data, status_code=response.status_code
            )
        return [InteractionEvent.from_dict(item) for item in data if isinstance(item, dict)]

    return Request(
        method="GET",
        path=f"analysis/interactions/{path_segment(session_id, 'session_id')}",
        params={"format": "json"},
        headers=headers,
        parse=parse,
    )


def interactions_csv(session_id: str, interaction_key: str | None = None) -> Request[str]:
    key = clean_key(interaction_key)
    headers = {"x-interaction-key": key} if key else {}
    return Request(
        method="GET",
        path=f"analysis/interactions/{path_segment(session_id, 'session_id')}",
        params={"format": "csv"},
        headers=headers,
        accept="text/csv, text/plain, */*",
        parse=lambda r: r.text,
    )


def session_version(session_id: str) -> Request[KnowledgeMapVersion]:
    return Request(
        method="GET",
        path=f"analysis/session/{path_segment(session_id, 'session_id')}",
        params={"filter": "version"},
        parse=lambda r: KnowledgeMapVersion.from_dict(_object(r)),
    )


def session_facts(
    session_id: str, relationships: str | Iterable[str] | None = None
) -> Request[SessionFacts]:
    if isinstance(relationships, str):
        rels: list[str] | None = [relationships]
    elif relationships is None:
        rels = None
    else:
        rels = [str(r) for r in relationships]
    return Request(
        method="GET",
        path=f"analysis/session/{path_segment(session_id, 'session_id')}",
        params={"filter": "facts", "relationships": rels or None},
        parse=lambda r: SessionFacts.from_dict(_object(r)),
    )


# ------------------------------------------------------------------ natural language (beta)


def interact(session_id: str, user_prompt: str) -> Request[InteractResponse]:
    body = {
        "sessionID": _require(session_id, "session_id"),
        "userPrompt": _require(user_prompt, "user_prompt"),
    }
    return Request(
        method="POST",
        path="nl/interact",
        json=body,
        headers=_V1_HEADERS,
        parse=lambda r: InteractResponse.from_dict(_object(r)),
    )


def explain(
    session_id: str,
    fact_id: str,
    *,
    language: str = "en",
    instructions: str | None = None,
) -> Request[ExplainResponse]:
    body: dict[str, Any] = {
        "language": language or "en",
        "sessionID": _require(session_id, "session_id"),
        "factID": _require(fact_id, "fact_id"),
    }
    if instructions:
        body["instructions"] = instructions

    def parse(response: httpx.Response) -> ExplainResponse:
        result = ExplainResponse.from_dict(_object(response))
        if result.explanation is None and result.error is not None:
            raise NaturalLanguageError(
                result.error.message or "explain returned an error",
                code=result.error.code,
                suggested_chat_response=result.error.suggested_chat_response,
                status_code=result.error.status_code,
                body=result.raw,
            )
        return result

    return Request(method="POST", path="nl/explain", json=body, headers=_V1_HEADERS, parse=parse)


# --------------------------------------------------------------------------- platform


def version() -> Request[str]:
    def parse(response: httpx.Response) -> str:
        text = text_body(response)
        candidate: str | None = text
        if text and text[0] in "{[":
            # A JSON body must carry the version under a known key; never echo raw JSON back.
            candidate = None
            try:
                data = response.json()
            except ValueError:
                data = None
            if isinstance(data, dict):
                for key in ("version", "engine", "semver"):
                    if key in data:
                        found = data[key]
                        if isinstance(found, str) and found.strip():
                            candidate = found
                        elif isinstance(found, (int, float)) and not isinstance(found, bool):
                            candidate = str(found)
                        break
        if candidate is not None:
            candidate = candidate.strip().strip('"')
        looks_like_version = (
            bool(candidate)
            and len(candidate or "") <= 64
            and "<" not in (candidate or "")
            and not any(ch.isspace() for ch in candidate or "")
        )
        if not looks_like_version or candidate is None:
            raise UnexpectedResponseError(
                f"expected an engine version from GET /version but got: {text[:200]!r}",
                body=text,
                status_code=response.status_code,
            )
        return candidate

    return Request(
        method="GET", path="version", accept="text/plain, application/json, */*", parse=parse
    )


# ------------------------------------------------------------------------------- knowledge maps


def map_version_param(version: int | str | None) -> str | None:
    """The ``version`` query value for ``GET /analysis/file``: ``auto``, ``draft`` or a number.

    ``None`` leaves it out (the server then returns the draft). Words are matched without regard
    to case, and a string of ASCII digits (``"3"``, from a config file say) counts as a number;
    anything else raises :class:`~rainbird_ai.RainbirdConfigurationError`.
    """
    if version is None:
        return None
    if isinstance(version, bool):
        raise RainbirdConfigurationError("version must be 'auto', 'draft' or a version number")
    if isinstance(version, int):
        if version < 0:
            raise RainbirdConfigurationError("version must not be negative (0 is the draft)")
        return str(version)
    if isinstance(version, str):
        word = version.strip().lower()
        if word in {"auto", "draft"}:
            return word
        if word.isascii() and word.isdigit():
            return str(int(word))
    raise RainbirdConfigurationError(
        f"version must be 'auto', 'draft' or a version number, not {version!r}"
    )


# filter= values of GET /analysis/file/{kmID}; "raelog" is accepted for the API's "rblang".
_MAP_PARTS = {"concepts": "concepts", "relationships": "relationships", "rblang": "rblang"}
_MAP_PARTS["raelog"] = "rblang"
_MAP_KEYS = ("rblang", "raelog", "concepts", "rels", "relationships")


def map_filter_param(parts: str | Iterable[str] | None) -> Repeated | None:
    """The ``filter`` query values for ``GET /analysis/file``, in order and without repeats.

    ``parts`` is one of ``"concepts"``, ``"relationships"``, ``"raelog"`` (sent as the API's
    ``rblang``) or ``"rblang"``, or several of them; ``None`` asks for everything. Anything else
    raises :class:`~rainbird_ai.RainbirdConfigurationError`, because the server silently ignores
    unknown values and would answer with an empty body.
    """
    if parts is None:
        return None
    try:
        items = [parts] if isinstance(parts, str) else list(parts)
    except TypeError:
        raise RainbirdConfigurationError(
            f"filter must be a part name or a list of them, not {parts!r}"
        ) from None
    values: list[str] = []
    for item in items:
        part = _MAP_PARTS.get(str(item).strip().lower()) if isinstance(item, str) else None
        if part is None:
            raise RainbirdConfigurationError(
                f"filter must be 'concepts', 'relationships' or 'raelog', not {item!r}"
            )
        if part not in values:
            values.append(part)
    if not values:
        raise RainbirdConfigurationError("filter must name at least one part, or be None")
    return Repeated(values)


def map_source(
    km_id: str,
    version: int | str | None = None,
    filter: str | Iterable[str] | None = None,
) -> Request[KnowledgeMapSource]:
    """``GET /analysis/file/{kmID}``: Raelog source of a map (in the OpenAPI spec since 2026-11).

    ``version`` selects ``auto`` (the live version, else the draft), ``draft``/``0`` or a
    numbered version (404 if the map has no such version); see :func:`map_version_param`.
    ``filter`` returns only some parts (``filter=rblang`` skips the saved Studio data); see
    :func:`map_filter_param`. A part that was not selected, or is empty (the API omits empty
    Raelog), parses as empty. The API still names the source ``rblang``; a ``raelog`` key is
    accepted too, in case the platform renames it.
    """
    segment = path_segment(km_id, "km_id")
    version_param = map_version_param(version)
    filter_param = map_filter_param(filter)

    def parse(response: httpx.Response) -> KnowledgeMapSource:
        data = _object(response)
        errors = extract_error_messages(data)
        if errors and not any(key in data for key in _MAP_KEYS):  # e.g. a 200 {"err": [...]}
            raise UnexpectedResponseError(
                "; ".join(errors), body=data, status_code=response.status_code
            )
        return KnowledgeMapSource.from_dict(data, km_id=str(km_id))

    params: dict[str, Any] = {}
    if version_param is not None:
        params["version"] = version_param
    if filter_param is not None:
        params["filter"] = filter_param
    return Request(
        method="GET", path=f"analysis/file/{segment}", params=params or None, parse=parse
    )


def create_map(
    name: str,
    raelog: str,
    description: str | None = None,
    *,
    evidence_security: bool | None = None,
) -> Request[CreateMapResult]:
    """``POST /maps``: create a knowledge map from Raelog. Not in the public OpenAPI spec.

    The body is ``{"rblang": ..., "name": ..., "description": ..., "evidenceSecurity": ...}``
    (the API still calls the Raelog source ``rblang``); ``description`` and
    ``evidenceSecurity`` are sent only when given. Left out, evidence security is on.

    When the Raelog fails to parse, Rainbird still creates and keeps the map and answers HTTP
    201 with its ``kmID`` and ``id`` plus an ``error`` key; the parser turns that into
    :class:`~rainbird_ai.errors.KnowledgeMapError`. Informational keys such as
    ``message`` on a successful body are not treated as errors.
    """
    clean_name = _require(name, "name")
    clean_raelog = _require(raelog, "raelog")
    if evidence_security is not None and not isinstance(evidence_security, bool):
        # The server reads a JSON boolean; "false" or 0 would fail there, not here.
        raise RainbirdConfigurationError(
            f"evidence_security must be True, False or None, got {evidence_security!r}"
        )

    def parse(response: httpx.Response) -> CreateMapResult:
        data = _object(response)
        # Only truthy error payloads count: {"error": false}, 0, "", [], {} and null are success.
        error_fields = {key: data[key] for key in ("err", "errors", "error") if data.get(key)}
        errors = extract_error_messages(error_fields) if error_fields else []
        if errors:
            km_id = data.get("kmID") or data.get("kmId")
            raise KnowledgeMapError(
                errors[0] if len(errors) == 1 else "; ".join(errors),
                errors=errors,
                body=data,
                km_id=str(km_id) if km_id else None,
                map_id=data.get("id"),
            )
        try:
            return CreateMapResult.from_dict(data, name=clean_name, description=description)
        except ValueError as exc:
            hints = extract_error_messages(data)
            raise UnexpectedResponseError(
                hints[0] if hints else str(exc), body=data, status_code=response.status_code
            ) from exc

    body: dict[str, Any] = {"rblang": clean_raelog, "name": clean_name}
    if description is not None:
        body["description"] = description
    if evidence_security is not None:
        body["evidenceSecurity"] = evidence_security
    return Request(method="POST", path="maps", json=body, headers=_V1_HEADERS, parse=parse)


# ------------------------------------- map tests, readme and validation (not in the OpenAPI spec)

# Lists of facts inside a test step, keyed by (step part, field): Inject, Respond, Expect Result.
_SUITE_FACT_LISTS = (("then", "inject"), ("then", "with"), ("expect", "results"))


def _missing(data: dict[str, Any], key: str, response: httpx.Response) -> UnexpectedResponseError:
    errors = extract_error_messages(data)
    return UnexpectedResponseError(
        "; ".join(errors) if errors else f"response did not include {key!r}",
        body=data,
        status_code=response.status_code,
    )


def suite_payload(tests: Any) -> list[Any]:
    """Check a test suite for ``POST /maps/{kmID}/tests`` and return it as a JSON-ready list.

    Accepts a list of test objects, a :class:`~rainbird_ai.TestSuite` or a ``{"tests": [...]}``
    body (what ``get_tests()`` returns), so a suite can be copied between maps. Only the outer
    shape is checked here, leaving the rest to the server, plus one mistake the server cannot
    see: a fact giving ``certainty`` instead of ``cf``, which the test runner ignores (it then
    uses certainty 100) and so is rejected with :class:`~rainbird_ai.InvalidFactError`.
    """
    if isinstance(tests, TestSuite):
        tests = tests.tests
    elif isinstance(tests, Mapping) and "tests" in tests:
        tests = tests["tests"]
    if not isinstance(tests, (list, tuple)) or not tests:
        raise RainbirdConfigurationError("tests must be a non-empty list of test objects")
    suite: list[Any] = []
    for i, test in enumerate(tests):
        if not isinstance(test, Mapping):
            raise RainbirdConfigurationError(
                f"tests[{i}] must be an object with 'name' and 'steps', got {type(test).__name__}"
            )
        steps = test.get("steps")
        for j, step in enumerate(steps if isinstance(steps, list) else []):
            for part, key in _SUITE_FACT_LISTS:
                section = step.get(part) if isinstance(step, Mapping) else None
                facts = section.get(key) if isinstance(section, Mapping) else None
                for k, fact in enumerate(facts if isinstance(facts, list) else []):
                    if isinstance(fact, Mapping) and "certainty" in fact and "cf" not in fact:
                        raise InvalidFactError(
                            f"tests[{i}].steps[{j}].{part}.{key}[{k}] sets 'certainty'; test "
                            "suites write it as 'cf' (the test runner ignores 'certainty' and "
                            "uses 100)"
                        )
        suite.append(dict(test))
    try:
        json.dumps(suite, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise RainbirdConfigurationError(f"tests must be JSON-serialisable: {exc}") from exc
    return suite


def create_tests(km_id: str, tests: Any) -> Request[TestSuiteCreated]:
    """``POST /maps/{kmID}/tests``: save a test suite on a map that has none (409 otherwise)."""
    segment = path_segment(km_id, "km_id")
    body = {"tests": suite_payload(tests)}
    return Request(
        method="POST",
        path=f"maps/{segment}/tests",
        json=body,
        headers=_V1_HEADERS,
        parse=lambda r: TestSuiteCreated.from_dict(_object(r), km_id=str(km_id).strip()),
    )


def get_tests(km_id: str) -> Request[TestSuite]:
    """``GET /maps/{kmID}/tests``: the stored suite (404 when the map has none)."""
    segment = path_segment(km_id, "km_id")

    def parse(response: httpx.Response) -> TestSuite:
        data = _object(response)
        if not isinstance(data.get("tests"), list):
            raise _missing(data, "tests", response)
        return TestSuite.from_dict(data, km_id=str(km_id).strip())

    return Request(method="GET", path=f"maps/{segment}/tests", headers=_V1_HEADERS, parse=parse)


def start_test_run(km_id: str) -> Request[TestRunStarted]:
    """``POST /maps/{kmID}/runs`` (no body): start a run of the whole suite on the draft (202)."""
    segment = path_segment(km_id, "km_id")

    def parse(response: httpx.Response) -> TestRunStarted:
        data = _object(response)
        try:
            return TestRunStarted.from_dict(data, km_id=str(km_id).strip())
        except ValueError as exc:
            raise _missing(data, "runID", response) from exc

    return Request(method="POST", path=f"maps/{segment}/runs", headers=_V1_HEADERS, parse=parse)


def get_test_run(run_id: str) -> Request[TestRun]:
    """``GET /runs/{runID}``: status and results (404 for an unknown run or another user's)."""
    segment = path_segment(run_id, "run_id")

    def parse(response: httpx.Response) -> TestRun:
        data = _object(response)
        if data.get("status") is None:
            raise _missing(data, "status", response)
        return TestRun.from_dict(data, run_id=str(run_id).strip())

    return Request(method="GET", path=f"runs/{segment}", headers=_V1_HEADERS, parse=parse)


def add_readme(km_id: str, readme: str) -> Request[ReadmeAdded]:
    """``POST /maps/{kmID}/readme``: set the draft's Markdown readme if it has none (409 otherwise).

    Only blank text is rejected here; the server enforces the rest (at most 100,000
    characters, must not start with ``<``).
    """
    segment = path_segment(km_id, "km_id")
    body = {"readme": _require(readme, "readme")}
    return Request(
        method="POST",
        path=f"maps/{segment}/readme",
        json=body,
        headers=_V1_HEADERS,
        parse=lambda r: ReadmeAdded.from_dict(_object(r), km_id=str(km_id).strip()),
    )


def _validation(response: httpx.Response) -> ValidationResult:
    data = _object(response)
    if data.get("valid") is None:
        raise _missing(data, "valid", response)
    return ValidationResult.from_dict(data)


def _saved_draft(response: httpx.Response) -> ValidationResult:
    """Parser for ``PUT /maps/{kmID}/draft``: a 2xx must report ``valid: true``.

    The engine answers 400 for Raelog that does not compile (raised as ``MapCompileError`` by
    the transport). Should a 2xx ever say ``"valid": false``, raise the same error rather than
    return a report that callers could mistake for a saved draft.
    """
    result = _validation(response)
    if result.valid is not True:
        errors = [str(error) for error in result.errors]
        request = _request_of(response)
        raise MapCompileError(
            f"Raelog does not compile: {'; '.join(errors) or 'no error given'}",
            status_code=response.status_code,
            errors=errors,
            body=result.raw,
            method=request.method if request else None,
            url=str(request.url) if request else None,
        )
    return result


def validate_raelog(raelog: str) -> Request[ValidationResult]:
    """``POST /validate``: compile Raelog without storing it (the body key is still ``rblang``).

    Invalid Raelog is still HTTP 200 with ``"valid": false``, so the parser only requires
    the ``valid`` key and leaves the verdict to the caller.
    """
    body = {"rblang": _require(raelog, "raelog")}
    return Request(
        method="POST",
        path="validate",
        json=body,
        headers=_V1_HEADERS,
        parse=_validation,
        timeout=COMPILE_TIMEOUT,
    )


# ------------------------------------- map drafts, versions and the live version (undocumented)

# A version's description is stored in a 2,000-character column; the server refuses longer ones.
MAX_VERSION_MESSAGE = 2000


def _map_version(km_id: str) -> Callable[[httpx.Response], MapVersion]:
    """Parser for the ``{"version": N, "uuid": ...}`` bodies of the version endpoints."""
    clean_km = str(km_id).strip()

    def parse(response: httpx.Response) -> MapVersion:
        data = _object(response)
        number = data.get("version")
        if isinstance(number, bool) or not isinstance(number, int):
            raise _missing(data, "version", response)
        return MapVersion.from_dict(data, km_id=clean_km)

    return parse


def update_draft(km_id: str, raelog: str) -> Request[ValidationResult]:
    """``PUT /maps/{kmID}/draft``: replace the draft's Raelog if it compiles.

    The body is ``{"rblang": ...}``. 200 returns the compiler report (``valid`` true, plus any
    warnings); Raelog that does not compile is a 400 with the same report, which the transport
    raises as :class:`~rainbird_ai.MapCompileError` (the draft is unchanged). Compiling twice can
    take minutes on a large map, hence :data:`COMPILE_TIMEOUT`.
    """
    segment = path_segment(km_id, "km_id")
    body = {"rblang": _require(raelog, "raelog")}
    return Request(
        method="PUT",
        path=f"maps/{segment}/draft",
        json=body,
        headers=_V1_HEADERS,
        parse=_saved_draft,
        timeout=COMPILE_TIMEOUT,
    )


def create_version(km_id: str, message: str | None = None) -> Request[MapVersion]:
    """``POST /maps/{kmID}/versions``: save the draft as the next numbered version.

    The body is ``{"message": ...}`` (the version's description, at most 2,000 characters,
    checked here) or ``{}``. 201 returns ``{"version": N, "uuid": ...}``. A draft that does not
    compile is a 400 with a compiler report (:class:`~rainbird_ai.MapCompileError`) and nothing is
    saved. The draft's tests are copied onto the new version.
    """
    segment = path_segment(km_id, "km_id")
    body: dict[str, Any] = {}
    if message is not None:
        if not isinstance(message, str):
            raise RainbirdConfigurationError("message must be a string")
        if len(message) > MAX_VERSION_MESSAGE:
            raise RainbirdConfigurationError(
                f"message is longer than {MAX_VERSION_MESSAGE} characters ({len(message)})"
            )
        body["message"] = message
    return Request(
        method="POST",
        path=f"maps/{segment}/versions",
        json=body,
        headers=_V1_HEADERS,
        parse=_map_version(km_id),
        timeout=COMPILE_TIMEOUT,  # saving a version compiles the draft too
    )


def set_live(km_id: str, version: int) -> Request[MapVersion]:
    """``PUT /maps/{kmID}/live``: make saved version ``version`` the live one.

    ``version`` must be a saved version's number, 1 or more (the draft, 0, cannot go live);
    checked here. 200 returns ``{"version": N, "uuid": ...}``; repeating the call for the
    version that is already live succeeds again. An unknown number is a 404 (``Can't find
    Version``).
    """
    if isinstance(version, bool) or not isinstance(version, int):
        raise RainbirdConfigurationError("version must be a saved version's number (an int)")
    if version < 1:
        raise RainbirdConfigurationError(
            "version must be a saved version's number, 1 or more; the draft can't go live"
        )
    segment = path_segment(km_id, "km_id")
    return Request(
        method="PUT",
        path=f"maps/{segment}/live",
        json={"version": version},
        headers=_V1_HEADERS,
        parse=_map_version(km_id),
    )
