"""Typed models for Rainbird API payloads.

All response models are frozen dataclasses built from the API's JSON with
``Model.from_dict(data)``. The original JSON is always kept on ``.raw`` so
nothing the API returns is ever lost, even fields this SDK does not model.
``to_dict()`` returns a deep copy of that raw JSON, which makes every model
directly JSON-serialisable.

Input models (:class:`Fact`, :class:`Answer`) build the exact payload the API
expects via ``to_payload()``.

Field names follow Python conventions (``fact_id``) while ``raw`` keeps the
API's names (``factID``).
"""

from __future__ import annotations

import copy
import datetime as _dt
import enum
import math
import re
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any, Literal
from urllib.parse import quote

from ._compat import V1_EVIDENCE_WARNING, renamed_argument, warn_deprecated, warn_renamed
from .errors import NaturalLanguageError, RainbirdConfigurationError, UnexpectedResponseError

__all__ = [
    "EVIDENCE_VIEWER_URL",
    "Answer",
    "Concept",
    "Condition",
    "CreateMapResult",
    "Decision",
    "DecisionStatus",
    "Environment",
    "Evidence",
    "ExplainResponse",
    "ExpressionCondition",
    "Fact",
    "FactSource",
    "FactValue",
    "InjectResponse",
    "InteractResponse",
    "InteractionEvent",
    "KnowledgeMapSource",
    "KnowledgeMapVersion",
    "MapVersion",
    "NLError",
    "NLMetadata",
    "QueryResponse",
    "Question",
    "QuestionForm",
    "QuestionResponse",
    "ReadmeAdded",
    "ResultItem",
    "ResultResponse",
    "Rule",
    "SessionFact",
    "SessionFacts",
    "StartResponse",
    "TestResult",
    "TestResultStatus",
    "TestRun",
    "TestRunError",
    "TestRunStarted",
    "TestRunStatus",
    "TestRunSummary",
    "TestSuite",
    "TestSuiteCreated",
    "ValidationMessage",
    "ValidationResult",
    "parse_query_response",
    "studio_url_for",
]

JSON = dict[str, Any]


# --------------------------------------------------------------------------- helpers


def _get(data: JSON, *names: str, default: Any = None) -> Any:
    """Return the first present key among ``names`` (handles API casing variants)."""
    for name in names:
        if name in data:
            return data[name]
    lowered = {k.lower(): v for k, v in data.items() if isinstance(k, str)}
    for name in names:
        if name.lower() in lowered:
            return lowered[name.lower()]
    return default


def _parse_datetime(value: Any) -> _dt.datetime | None:
    """Parse ISO-8601 strings (with ``Z``) or epoch milliseconds into aware datetimes.

    Anything unparseable (garbage text, booleans, NaN, out-of-range numbers) yields
    ``None`` rather than raising, so one odd field never breaks a whole model.
    """
    if value is None or value == "" or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        if not math.isfinite(value):
            return None
        seconds = value / 1000 if abs(value) > 1e11 else value
        try:
            return _dt.datetime.fromtimestamp(seconds, tz=_dt.UTC)
        except (OverflowError, OSError, ValueError):
            return None
    if isinstance(value, str):
        text = value.strip()
        if text.endswith(("Z", "z")):
            text = text[:-1] + "+00:00"
        try:
            # 3.11+ accepts any number of fractional digits (Rainbird sends up to 9) and
            # truncates them to microseconds.
            parsed = _dt.datetime.fromisoformat(text)
        except ValueError:
            return None
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=_dt.UTC)
        return parsed
    return None


def _as_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    return [value]


def _as_dict(value: Any) -> JSON:
    return value if isinstance(value, dict) else {}


def _as_bool(value: Any, default: bool = False) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"true", "1", "yes"}
    if value is None:
        return default
    return bool(value)


def _as_number(value: Any) -> int | float | None:
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, (int, float)):
        return value
    if isinstance(value, str):
        try:
            return int(value)
        except ValueError:
            try:
                return float(value)
            except ValueError:
                return None
    return None


def _part(value: Any) -> str:
    """Render one side of a triple for ``__str__``; an unknown side (``None``/``""``) is ``?``."""
    return "?" if value is None or value == "" else str(value)


class _RawMixin:
    raw: JSON

    def to_dict(self) -> JSON:
        """Deep copy of the original API JSON for this object."""
        return copy.deepcopy(self.raw)


# --------------------------------------------------------------------------- enums


class Environment(str, enum.Enum):
    """Well-known Rainbird API hosts.

    Private deployments use ``https://<client>-api.rainbird.ai``; pass that string
    directly as ``base_url``.
    """

    COMMUNITY = "https://api.rainbird.ai"
    ENTERPRISE = "https://enterprise-api.rainbird.ai"
    ENTERPRISE_SOUTH_AMERICA = "https://sa-enterprise-api.rainbird.ai"

    def __str__(self) -> str:  # so f"{Environment.COMMUNITY}" gives the URL
        return self.value

    @property
    def studio_url(self) -> str:
        """The Rainbird Studio host paired with this API host."""
        return studio_url_for(self.value)


def studio_url_for(api_url: str) -> str:
    """Derive the Studio host from an API host (``api.`` -> ``app.``, ``x-api.`` -> ``x.``)."""
    url = api_url.rstrip("/")
    if url == Environment.COMMUNITY.value:
        return "https://app.rainbird.ai"
    scheme, sep, host = url.partition("://")
    if not sep:
        scheme, host = "https", url
    if host.endswith("-api.rainbird.ai"):
        return f"{scheme}://{host[: -len('-api.rainbird.ai')]}.rainbird.ai"
    if host.startswith("api."):
        return f"{scheme}://app.{host[len('api.') :]}"
    return url


EVIDENCE_VIEWER_URL = "https://evidence.raelog.ai"
"""The Evidence Tree (v2) viewer that ``evidence_url()`` links to by default.

It is a static page: the browser loads the evidence from the API host named in the link, so it
works for every Rainbird host.
"""


def _evidence_link(
    api_url: str,
    session_id: str,
    fact_id: str,
    *,
    viewer_url: str | None = None,
    studio_url: str | None = None,
) -> str:
    """Link to the evidence for ``fact_id`` in ``session_id``, which ran on ``api_url``.

    The default is the Evidence Tree v2 viewer (``{viewer}/?id=...&api=...&sid=...``, viewer
    :data:`EVIDENCE_VIEWER_URL` unless ``viewer_url`` is given). A non-empty ``studio_url`` builds
    the retiring v1 link in Studio instead (``{studio}/evidence?id=...``) and emits a
    :class:`DeprecationWarning`; it is meant to be called straight from a public
    ``evidence_url()`` method, so the warning names that method's caller. Each value is
    URL-encoded, keeping ``:`` and ``/`` readable, so a fact ID or URL can never add or change
    query parameters.
    """
    if viewer_url and studio_url:
        raise RainbirdConfigurationError("pass viewer_url or the deprecated studio_url, not both")
    if studio_url:
        # 1 = warn_deprecated, 2 = here, 3 = the public evidence_url(), 4 = its caller.
        warn_deprecated(V1_EVIDENCE_WARNING, stacklevel=4)
    query = "&".join(
        f"{key}={quote(str(value), safe=':/')}"
        for key, value in (("id", fact_id), ("api", api_url), ("sid", session_id))
    )
    if studio_url:
        return f"{studio_url.rstrip('/')}/evidence?{query}"
    return f"{(viewer_url or EVIDENCE_VIEWER_URL).rstrip('/')}/?{query}"


class QuestionForm(str, enum.Enum):
    """How a question must be answered.

    - ``FIRST``: yes/no confirmation of a full triple ("Does Tom speak French?").
    - ``SECOND_OBJECT``: the engine knows the subject and asks for the object
      ("What language does Tom speak?"). The answer goes in ``object``.
    - ``SECOND_SUBJECT``: the engine knows the object and asks for the subject
      ("Who speaks French?"). The answer goes in ``subject``.
    """

    FIRST = "first"
    SECOND_OBJECT = "second_object"
    SECOND_SUBJECT = "second_subject"
    UNKNOWN = "unknown"

    def __str__(self) -> str:
        return self.value


class FactSource(str, enum.Enum):
    """Where a fact came from (``source`` on evidence and session facts)."""

    KNOWLEDGE_MAP = "knowledgemap"
    RULE = "rule"
    ANSWER = "answer"
    INJECTION = "injection"
    DATASOURCE = "datasource"
    SYNTHESIS = "synthesis"

    def __str__(self) -> str:
        return self.value

    @classmethod
    def parse(cls, value: Any) -> FactSource | str | None:
        if value is None:
            return None
        try:
            return cls(str(value))
        except ValueError:
            return str(value)


# --------------------------------------------------------------------------- inputs


@dataclass(frozen=True)
class Fact:
    """A subject/relationship/object triple to inject into a session.

    ``certainty`` is 0-100 (100 means certain; the API documents 1-100).
    """

    subject: str
    relationship: str
    object: Any
    certainty: int | float = 100
    metadata: JSON | None = None
    """Optional ``metadata`` sent with the fact; the API uses ``{"source": "system" | "user"}``
    to record whether the fact came from another system (the default) or from a person."""

    def to_payload(self) -> JSON:
        payload: JSON = {
            "subject": self.subject,
            "relationship": self.relationship,
            "object": self.object,
            "certainty": self.certainty,
        }
        if self.metadata is not None:
            payload["metadata"] = copy.deepcopy(self.metadata)
        return payload


@dataclass(frozen=True)
class Answer:
    """One answer to send to ``POST /{sessionID}/response``.

    - Second Form questions: fill ``subject``/``object`` (whichever was asked for).
    - First Form questions: keep the question's triple and set ``answer`` to
      ``"yes"`` or ``"no"``.
    - Skipping (only when the question has ``allowUnknown``): set
      ``unanswered=True`` and leave the unknown side as ``""``.
    """

    subject: str
    relationship: str
    object: Any
    certainty: int | float = 100
    answer: str | None = None
    unanswered: bool = False

    def to_payload(self) -> JSON:
        payload: JSON = {
            "subject": self.subject,
            "relationship": self.relationship,
            "object": self.object,
            "certainty": self.certainty,
        }
        if self.answer is not None:
            payload["answer"] = self.answer
        if self.unanswered:
            payload["unanswered"] = True
        return payload


# --------------------------------------------------------------------------- decisions


@dataclass(frozen=True)
class StartResponse(_RawMixin):
    """Response to ``GET /start/{kmID}``."""

    session_id: str
    km_version_id: str | None
    raw: JSON = field(repr=False, default_factory=dict)

    @classmethod
    def from_dict(cls, data: JSON) -> StartResponse:
        version = _as_dict(_get(data, "kmVersion"))
        session_id = _get(data, "id", "sessionID", "sid")
        if not session_id:
            raise ValueError("start response did not include a session id")
        return cls(
            session_id=str(session_id),
            km_version_id=(
                str(version["id"]) if version.get("id") is not None else _get(data, "kmVersionID")
            ),
            raw=data,
        )


@dataclass(frozen=True)
class InjectResponse(_RawMixin):
    """Response to ``POST /{sessionID}/inject`` (``{"result": "OK"}``)."""

    result: str | None
    raw: JSON = field(repr=False, default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.result is None or str(self.result).strip().upper() in {"OK", "TRUE", "SUCCESS"}

    @classmethod
    def from_dict(cls, data: JSON) -> InjectResponse:
        result = _get(data, "result", "ok", "status")
        return cls(result=None if result is None else str(result), raw=data)


@dataclass(frozen=True)
class Concept(_RawMixin):
    """A candidate answer offered with a question (``question.concepts[]``)."""

    name: str
    value: Any
    concept_type: str | None = None
    data_type: str | None = None
    invalid_response: bool = False
    fsid: int | None = None
    raw: JSON = field(repr=False, default_factory=dict)

    @classmethod
    def from_dict(cls, data: JSON) -> Concept:
        value = _get(data, "value")
        name = _get(data, "name")
        return cls(
            name=str(name if name is not None else value),
            value=value if value is not None else name,
            concept_type=_get(data, "conceptType"),
            data_type=_get(data, "type", "dataType"),
            invalid_response=_as_bool(_get(data, "invalidResponse")),
            fsid=_get(data, "fsid"),
            raw=data,
        )


@dataclass(frozen=True)
class Question(_RawMixin):
    """A question the reasoning engine needs answered before it can decide.

    Use :attr:`form` (or :attr:`is_first_form` / :attr:`asks_for_subject` /
    :attr:`asks_for_object`) to work out what to send back, and
    :attr:`options` for the candidate values in ``concepts``.
    """

    subject: str | None
    relationship: str
    object: Any
    type: str
    prompt: str
    data_type: str | None = None
    object_type: str | None = None
    plural: bool = False
    allow_cf: bool = False
    allow_unknown: bool = False
    can_add: bool = True
    known_answers: list[Any] = field(default_factory=list)
    concepts: list[Concept] = field(default_factory=list)
    object_metadata: JSON = field(default_factory=dict)
    raw: JSON = field(repr=False, default_factory=dict)

    @classmethod
    def from_dict(cls, data: JSON) -> Question:
        return cls(
            subject=_get(data, "subject"),
            relationship=str(_get(data, "relationship", default="")),
            object=_get(data, "object"),
            type=str(_get(data, "type", default="")),
            prompt=str(_get(data, "prompt", default="")),
            data_type=_get(data, "dataType"),
            object_type=_get(data, "objectType"),
            plural=_as_bool(_get(data, "plural")),
            allow_cf=_as_bool(_get(data, "allowCF", "allowCf")),
            allow_unknown=_as_bool(_get(data, "allowUnknown")),
            can_add=_as_bool(_get(data, "canAdd"), default=True),
            known_answers=list(_as_list(_get(data, "knownAnswers"))),
            concepts=[Concept.from_dict(_as_dict(c)) for c in _as_list(_get(data, "concepts"))],
            object_metadata=_as_dict(_get(data, "objectMetadata")),
            raw=data,
        )

    @property
    def form(self) -> QuestionForm:
        kind = self.type.lower()
        if "first" in kind:
            return QuestionForm.FIRST
        if "second" in kind:
            if "subject" in kind:
                return QuestionForm.SECOND_SUBJECT
            if "object" in kind:
                return QuestionForm.SECOND_OBJECT
            # Legacy engines report plain "Second Form": infer from the missing side.
            if self.subject in (None, "") and self.object not in (None, ""):
                return QuestionForm.SECOND_SUBJECT
            return QuestionForm.SECOND_OBJECT
        return QuestionForm.UNKNOWN

    @property
    def is_first_form(self) -> bool:
        """True for yes/no confirmation questions."""
        return self.form is QuestionForm.FIRST

    @property
    def is_second_form(self) -> bool:
        return self.form in (QuestionForm.SECOND_OBJECT, QuestionForm.SECOND_SUBJECT)

    @property
    def asks_for_subject(self) -> bool:
        return self.form is QuestionForm.SECOND_SUBJECT

    @property
    def asks_for_object(self) -> bool:
        return self.form is QuestionForm.SECOND_OBJECT

    @property
    def options(self) -> list[Any]:
        """Candidate values from ``concepts`` (empty for free-text/number/date questions)."""
        return [c.value for c in self.concepts if not c.invalid_response]

    @property
    def is_truth(self) -> bool:
        return (self.data_type or "").lower() == "truth"

    def __str__(self) -> str:
        if self.prompt:
            return self.prompt
        parts = [_part(self.subject), self.relationship, _part(self.object)]
        return " ".join(p for p in parts if p)


@dataclass(frozen=True)
class QuestionResponse(_RawMixin):
    """The engine needs more information: one or more questions to answer."""

    question: Question
    extra_questions: list[Question] = field(default_factory=list)
    sid: str | None = None
    raw: JSON = field(repr=False, default_factory=dict)

    is_question: Literal[True] = field(default=True, init=False, repr=False)
    is_result: Literal[False] = field(default=False, init=False, repr=False)

    @classmethod
    def from_dict(cls, data: JSON) -> QuestionResponse:
        return cls(
            question=Question.from_dict(_as_dict(_get(data, "question"))),
            extra_questions=[
                Question.from_dict(_as_dict(q)) for q in _as_list(_get(data, "extraQuestions"))
            ],
            sid=_get(data, "sid", "sessionID"),
            raw=data,
        )

    @property
    def questions(self) -> list[Question]:
        """The main question followed by any extra questions."""
        return [self.question, *self.extra_questions]

    @property
    def results(self) -> list[ResultItem]:
        """Always empty on a question response (mirrors :class:`ResultResponse`)."""
        return []


@dataclass(frozen=True)
class ResultItem(_RawMixin):
    """One decision produced by a query."""

    subject: Any
    relationship: str
    object: Any
    certainty: int | float | None
    fact_id: str | None
    relationship_type: str | None = None
    subject_metadata: JSON = field(default_factory=dict)
    object_metadata: JSON = field(default_factory=dict)
    raw: JSON = field(repr=False, default_factory=dict)

    @classmethod
    def from_dict(cls, data: JSON) -> ResultItem:
        subject = _get(data, "subject", "Subject")
        if subject is None:
            subject = _get(data, "subjectValue", "SubjectValue")
        obj = _get(data, "object", "Object")
        if obj is None:
            obj = _get(data, "objectValue", "ObjectValue")
        return cls(
            subject=subject,
            relationship=str(_get(data, "relationship", "Relationship", default="")),
            object=obj,
            certainty=_as_number(_get(data, "certainty", "Certainty")),
            fact_id=_get(data, "factID", "FactID", "factId"),
            relationship_type=_get(data, "relationshipType", "RelationshipType"),
            subject_metadata=_as_dict(_get(data, "subjectMetadata", "SubjectMetadata")),
            object_metadata=_as_dict(_get(data, "objectMetadata", "ObjectMetadata")),
            raw=data,
        )

    def __str__(self) -> str:
        cert = f" ({self.certainty}%)" if self.certainty is not None else ""
        parts = [_part(self.subject), self.relationship, _part(self.object)]
        return " ".join(p for p in parts if p) + cert


@dataclass(frozen=True)
class ResultResponse(_RawMixin):
    """The engine reached a decision. ``results`` may be empty if nothing could be inferred."""

    results: list[ResultItem]
    sid: str | None = None
    raw: JSON = field(repr=False, default_factory=dict)

    is_question: Literal[False] = field(default=False, init=False, repr=False)
    is_result: Literal[True] = field(default=True, init=False, repr=False)

    @classmethod
    def from_dict(cls, data: JSON) -> ResultResponse:
        return cls(
            results=[ResultItem.from_dict(_as_dict(r)) for r in _as_list(_get(data, "result"))],
            sid=_get(data, "sid", "sessionID"),
            raw=data,
        )

    @property
    def question(self) -> None:
        """Always ``None`` on a result response (mirrors :class:`QuestionResponse`)."""
        return None

    @property
    def best(self) -> ResultItem | None:
        """The result with the highest certainty, or ``None`` when there are no results."""
        if not self.results:
            return None
        return max(self.results, key=lambda r: r.certainty if r.certainty is not None else -1)

    @property
    def fact_ids(self) -> list[str]:
        return [r.fact_id for r in self.results if r.fact_id]

    def __len__(self) -> int:
        return len(self.results)

    def __iter__(self) -> Iterator[ResultItem]:
        return iter(self.results)


QueryResponse = QuestionResponse | ResultResponse
"""What ``query``, ``respond``, ``answer``, ``skip`` and ``undo`` return."""


def parse_query_response(data: Any) -> QueryResponse:
    """Classify a decisions-endpoint body as a question or a result.

    Raises :class:`~rainbird_ai.UnexpectedResponseError` (with the body on ``.body``) when it
    is neither, so callers can surface the raw payload instead of guessing.
    """
    if not isinstance(data, dict):
        raise UnexpectedResponseError(
            f"unexpected response body type: {type(data).__name__}", body=data
        )
    if isinstance(data.get("question"), dict):
        return QuestionResponse.from_dict(data)
    if "result" in data:
        return ResultResponse.from_dict(data)
    keys = sorted(data.keys())
    raise UnexpectedResponseError(
        f"response is neither a questionResponse nor a resultResponse (keys: {keys})", body=data
    )


# --------------------------------------------------------------------------- evidence


@dataclass(frozen=True)
class FactValue(_RawMixin):
    """One side (subject or object) of a stored fact."""

    value: Any
    concept: str | None = None
    data_type: str | None = None
    raw: JSON = field(repr=False, default_factory=dict)

    @classmethod
    def from_dict(cls, data: Any) -> FactValue:
        if not isinstance(data, dict):
            return cls(value=data, raw={"value": data})
        return cls(
            value=_get(data, "value"),
            concept=_get(data, "concept", "type"),
            data_type=_get(data, "dataType"),
            raw=data,
        )

    def __str__(self) -> str:
        return str(self.value)


@dataclass(frozen=True)
class SessionFact(_RawMixin):
    """A fact held in a session (from ``/analysis/session?filter=facts`` or evidence)."""

    subject: FactValue
    relationship: str
    object: FactValue
    certainty: int | float | None
    id: str | None = None
    source: FactSource | str | None = None
    raw: JSON = field(repr=False, default_factory=dict)

    @classmethod
    def from_dict(cls, data: JSON) -> SessionFact:
        rel = _get(data, "relationship")
        if isinstance(rel, dict):
            rel = _get(rel, "type", "name", "value")
        return cls(
            id=_get(data, "id", "factID"),
            subject=FactValue.from_dict(_get(data, "subject")),
            relationship=str(rel if rel is not None else ""),
            object=FactValue.from_dict(_get(data, "object")),
            certainty=_as_number(_get(data, "certainty")),
            source=FactSource.parse(_get(data, "source")),
            raw=data,
        )

    def __str__(self) -> str:
        cert = f" ({self.certainty}%)" if self.certainty is not None else ""
        parts = [_part(self.subject.value), self.relationship, _part(self.object.value)]
        return " ".join(p for p in parts if p) + cert


@dataclass(frozen=True)
class SessionFacts(_RawMixin):
    """Facts visible to a session, grouped by scope."""

    global_: list[SessionFact] = field(default_factory=list)
    local: list[SessionFact] = field(default_factory=list)
    context: list[SessionFact] = field(default_factory=list)
    raw: JSON = field(repr=False, default_factory=dict)

    @classmethod
    def from_dict(cls, data: JSON) -> SessionFacts:
        body = _as_dict(_get(data, "facts")) or data
        return cls(
            global_=[SessionFact.from_dict(_as_dict(f)) for f in _as_list(body.get("global"))],
            local=[SessionFact.from_dict(_as_dict(f)) for f in _as_list(body.get("local"))],
            context=[SessionFact.from_dict(_as_dict(f)) for f in _as_list(body.get("context"))],
            raw=data,
        )

    @property
    def all(self) -> list[SessionFact]:
        return [*self.global_, *self.context, *self.local]

    def __len__(self) -> int:
        return len(self.all)

    def __iter__(self) -> Iterator[SessionFact]:
        return iter(self.all)


@dataclass(frozen=True)
class KnowledgeMapVersion(_RawMixin):
    """Knowledge map + version used by a session (``/analysis/session?filter=version``).

    ``id`` is the knowledge map GUID (the value passed to ``start()``); :attr:`km_id` is the
    same value under the name the other map models and ``Session`` use.
    """

    id: str | None
    name: str | None
    version_id: str | None
    version_status: str | None
    version_created: _dt.datetime | None
    raw: JSON = field(repr=False, default_factory=dict)

    @classmethod
    def from_dict(cls, data: JSON) -> KnowledgeMapVersion:
        km = _as_dict(_get(data, "km")) or data
        return cls(
            id=_get(km, "id"),
            name=_get(km, "name"),
            version_id=_get(km, "versionID", "versionId"),
            version_status=_get(km, "versionStatus"),
            version_created=_parse_datetime(_get(km, "versionCreated")),
            raw=data,
        )

    @property
    def km_id(self) -> str | None:
        """The knowledge map GUID; an alias of :attr:`id` matching ``CreateMapResult.km_id``,
        ``KnowledgeMapSource.km_id`` and ``Session.km_id``."""
        return self.id

    @property
    def is_draft(self) -> bool:
        return (self.version_status or "").lower() == "draft"

    @property
    def version_number(self) -> int | None:
        """The explicit ``versionNumber`` when the API sends one, else ``3`` for
        ``versionStatus == "Version3"`` and ``None`` for drafts."""
        km = _as_dict(_get(self.raw, "km")) or self.raw
        explicit = _get(km, "versionNumber")
        if isinstance(explicit, bool):
            explicit = None
        if isinstance(explicit, int):
            return explicit
        if isinstance(explicit, float) and explicit.is_integer():
            return int(explicit)
        if isinstance(explicit, str) and explicit.strip().isdigit():
            return int(explicit.strip())
        status = (self.version_status or "").lower()
        digits = "".join(ch for ch in status if ch.isdigit())
        return int(digits) if status.startswith("version") and digits else None


@dataclass(frozen=True)
class Condition(_RawMixin):
    """A relationship condition of a rule, and the fact that satisfied it.

    In a full evidence tree (``evidence(..., full=True)``) a condition also carries the evidence
    of its own fact: ``evidence`` is that nested :class:`Evidence` (expanded once per tree),
    ``repeated`` is ``True`` where the fact is already expanded elsewhere in the same response
    (find it by ``fact_id``, in another condition's ``evidence`` or in an
    :class:`ExpressionCondition`'s ``fact_evidence``), and ``evidence_error`` says why there is
    none (the fact is not in the session). Conditions on engine-made facts (``WA:XX``) carry none
    of the three. ``Session.evidence_tree()`` resolves all of this into a flat list for you.
    """

    subject: Any
    relationship: str
    object: Any
    certainty: int | float | None = None
    salience: int | float | None = None
    impact: int | float | None = None
    fact_id: str | None = None
    fact_key: str | None = None
    object_type: str | None = None
    alt: str | None = None
    evidence: Evidence | None = field(default=None, repr=False)
    repeated: bool = False
    evidence_error: str | None = None
    raw: JSON = field(repr=False, default_factory=dict)

    @classmethod
    def from_dict(cls, data: JSON) -> Condition:
        nested = _get(data, "evidence")
        error = _get(data, "evidenceError")
        return cls(
            subject=_get(data, "subject"),
            relationship=str(_get(data, "relationship", default="")),
            object=_get(data, "object"),
            certainty=_as_number(_get(data, "certainty")),
            salience=_as_number(_get(data, "salience")),
            impact=_as_number(_get(data, "impact")),
            fact_id=_get(data, "factID", "factId"),
            fact_key=None if _get(data, "factKey") is None else str(_get(data, "factKey")),
            object_type=_get(data, "objectType"),
            alt=_get(data, "alt"),
            evidence=Evidence.from_dict(nested) if isinstance(nested, dict) else None,
            repeated=_as_bool(_get(data, "repeated")),
            evidence_error=None if error is None else str(error),
            raw=data,
        )


@dataclass(frozen=True)
class ExpressionCondition(_RawMixin):
    """An expression condition of a rule (``%AGE is greater than 18``) and its evaluation.

    In a full evidence tree (``evidence(..., full=True)``, engine 4.125.0 and later) the facts
    used by the expression's functions carry nested evidence too. ``fact_evidence`` maps each
    such fact ID to its :class:`Evidence`; the raw entries stay in ``functions``, where a fact
    expanded elsewhere has ``"repeated": true`` and one not in the session ``"evidenceError"``.
    """

    text: str | None
    value: str | None
    was_met: bool | None = None
    functions: JSON = field(default_factory=dict)
    salience: int | float | None = None
    impact: int | float | None = None
    alt: str | None = None
    fact_evidence: dict[str, Evidence] = field(default_factory=dict, repr=False)
    raw: JSON = field(repr=False, default_factory=dict)

    @classmethod
    def from_dict(cls, data: JSON) -> ExpressionCondition:
        expr = _as_dict(_get(data, "expression"))
        was_met = _get(data, "wasMet")
        functions = _as_dict(_get(expr, "functions"))
        fact_evidence: dict[str, Evidence] = {}
        for call in functions.values():
            for fact in _as_list(_as_dict(call).get("facts")):
                nested = _as_dict(fact).get("evidence")
                fid = _as_dict(fact).get("factID")
                if fid and isinstance(nested, dict):
                    fact_evidence.setdefault(str(fid), Evidence.from_dict(nested))
        return cls(
            text=_get(expr, "text"),
            value=_get(expr, "value"),
            was_met=None if was_met is None else _as_bool(was_met),
            functions=functions,
            salience=_as_number(_get(data, "salience")),
            impact=_as_number(_get(data, "impact")),
            alt=_get(data, "alt"),
            fact_evidence=fact_evidence,
            raw=data,
        )

    @property
    def fact_ids(self) -> list[str]:
        """Fact IDs referenced by functions evaluated in this expression."""
        ids: list[str] = []
        for call in self.functions.values():
            for fact in _as_list(_as_dict(call).get("facts")):
                fid = _as_dict(fact).get("factID")
                if fid:
                    ids.append(str(fid))
        return ids


@dataclass(frozen=True)
class Rule(_RawMixin):
    """The rule that inferred a fact: variable bindings and evaluated conditions."""

    bindings: JSON = field(default_factory=dict)
    conditions: list[Condition | ExpressionCondition] = field(default_factory=list)
    max_certainty: int | float | None = None
    raw: JSON = field(repr=False, default_factory=dict)

    @classmethod
    def from_dict(cls, data: JSON) -> Rule:
        conditions: list[Condition | ExpressionCondition] = []
        for item in _as_list(_get(data, "conditions")):
            cond = _as_dict(item)
            if "expression" in cond:
                conditions.append(ExpressionCondition.from_dict(cond))
            else:
                conditions.append(Condition.from_dict(cond))
        return cls(
            bindings=_as_dict(_get(data, "bindings")),
            conditions=conditions,
            max_certainty=_as_number(_get(data, "ruleMaxCertainty")),
            raw=data,
        )

    @property
    def relationship_conditions(self) -> list[Condition]:
        return [c for c in self.conditions if isinstance(c, Condition)]

    @property
    def expression_conditions(self) -> list[ExpressionCondition]:
        return [c for c in self.conditions if isinstance(c, ExpressionCondition)]


@dataclass(frozen=True)
class Evidence(_RawMixin):
    """Why a fact holds: its source and, for inferred facts, the rule that produced it."""

    fact_id: str
    source: FactSource | str | None
    fact: SessionFact
    time: int | float | None = None
    rule: Rule | None = None
    raw: JSON = field(repr=False, default_factory=dict)

    @classmethod
    def from_dict(cls, data: JSON) -> Evidence:
        fact_data = _as_dict(_get(data, "fact"))
        rule_data = _get(data, "rule")
        # The envelope carries the fact's id and source; copy both onto the nested fact so a
        # SessionFact from evidence looks like one from ``/analysis/session?filter=facts``.
        fact_payload = {**fact_data, "id": _get(data, "factID")}
        if fact_payload.get("source") is None and _get(data, "source") is not None:
            fact_payload["source"] = _get(data, "source")
        return cls(
            fact_id=str(_get(data, "factID", "factId", "id", default="")),
            source=FactSource.parse(_get(data, "source")),
            fact=SessionFact.from_dict(fact_payload),
            time=_as_number(_get(data, "time")),
            rule=Rule.from_dict(rule_data) if isinstance(rule_data, dict) else None,
            raw=data,
        )

    @property
    def timestamp(self) -> _dt.datetime | None:
        return _parse_datetime(self.time)

    @property
    def is_inferred(self) -> bool:
        return self.rule is not None

    @property
    def child_fact_ids(self) -> list[str]:
        """Fact IDs one level down the evidence tree (empty at a leaf)."""
        if self.rule is None:
            return []
        ids: list[str] = []
        for cond in self.rule.conditions:
            if isinstance(cond, Condition):
                if cond.fact_id:
                    ids.append(cond.fact_id)
            else:
                ids.extend(cond.fact_ids)
        seen: set[str] = set()
        unique: list[str] = []
        for fid in ids:
            if fid not in seen and fid != self.fact_id:
                seen.add(fid)
                unique.append(fid)
        return unique


@dataclass(frozen=True)
class InteractionEvent(_RawMixin):
    """One entry from the interaction log (``start``, ``query``, ``question``, ``answer``...)."""

    event: str
    created: _dt.datetime | None
    values: JSON = field(default_factory=dict)
    raw: JSON = field(repr=False, default_factory=dict)

    @classmethod
    def from_dict(cls, data: JSON) -> InteractionEvent:
        return cls(
            event=str(_get(data, "event", default="")),
            created=_parse_datetime(_get(data, "created")),
            values=_as_dict(_get(data, "values")),
            raw=data,
        )


# Keys a full evidence response (``?full=true``) adds to a fact reference: a relationship
# condition, or (engine 4.125.0+) a fact used by an expression function.
_FULL_EVIDENCE_KEYS = ("evidence", "repeated", "evidenceError")


def _strip_reference(ref: dict[str, Any], stack: list[Any]) -> dict[str, Any]:
    """``ref`` without the full-evidence keys; its nested evidence, if any, goes on ``stack``."""
    if isinstance(ref.get("evidence"), dict):
        stack.append(ref["evidence"])
    return {k: v for k, v in ref.items() if k not in _FULL_EVIDENCE_KEYS}


def _strip_condition(condition: dict[str, Any], stack: list[Any]) -> dict[str, Any]:
    """A rule condition in its single-fact shape, with the nested evidence moved to ``stack``.

    Like the engine's ``evidence.References``, this covers the condition itself and every fact
    in its expression's functions (``expression.functions[name].facts[i]``).
    """
    flat = _strip_reference(condition, stack)
    expression = flat.get("expression")
    functions = expression.get("functions") if isinstance(expression, dict) else None
    if not isinstance(expression, dict) or not isinstance(functions, dict):
        return flat
    flat_functions: dict[str, Any] = {}
    for name, function in functions.items():  # keep the response's key order
        facts = function.get("facts") if isinstance(function, dict) else None
        if isinstance(function, dict) and isinstance(facts, list):
            stripped = [_strip_reference(f, stack) if isinstance(f, dict) else f for f in facts]
            flat_functions[name] = {**function, "facts": stripped}
        else:
            flat_functions[name] = function
    return {**flat, "expression": {**expression, "functions": flat_functions}}


def _full_evidence_index(data: JSON, requested_id: str | None = None) -> dict[str, Evidence]:
    """Every fact in a full evidence response, as the node its own evidence request returns.

    Walks the nested response without recursion (it can be hundreds of facts deep). Each node is
    rebuilt with the nested ``evidence``/``repeated``/``evidenceError`` keys removed from its
    conditions and from the facts its expression functions use, which makes it equal to what
    ``GET /analysis/evidence/{factID}/{sessionID}`` returns for that fact alone. An engine that
    ignores ``full=true`` answers with the root only, so the index then holds just the root. The
    root is also stored under ``requested_id``, in case the response names it differently.
    """
    index: dict[str, Evidence] = {}
    stack: list[Any] = [data]
    while stack:
        node = stack.pop()
        if not isinstance(node, dict):
            continue
        rule = node.get("rule")
        conditions = rule.get("conditions") if isinstance(rule, dict) else None
        if isinstance(rule, dict) and isinstance(conditions, list):
            flat_conditions = [
                _strip_condition(c, stack) if isinstance(c, dict) else c for c in conditions
            ]
            node = {**node, "rule": {**rule, "conditions": flat_conditions}}
        fact_id = str(_get(node, "factID", "factId", "id", default=""))
        if fact_id and fact_id not in index:
            index[fact_id] = Evidence.from_dict(copy.deepcopy(node))
            if requested_id and requested_id not in index:  # the root comes first
                index[requested_id] = index[fact_id]
    return index


# --------------------------------------------------------------------------- natural language


@dataclass(frozen=True)
class NLError(_RawMixin):
    """Error object returned inside ``/nl/interact`` and ``/nl/explain`` bodies."""

    code: int | None
    message: str
    suggested_chat_response: str | None = None
    status_code: str | int | None = None
    raw: JSON = field(repr=False, default_factory=dict)

    @classmethod
    def from_dict(cls, data: JSON) -> NLError:
        code = _as_number(_get(data, "code"))
        return cls(
            code=int(code) if code is not None else None,
            message=str(_get(data, "message", "error", default="")),
            suggested_chat_response=_get(data, "suggestedChatResponse"),
            status_code=_get(data, "statusCode"),
            raw=data,
        )


@dataclass(frozen=True)
class NLMetadata(_RawMixin):
    """Timing and token usage reported by the natural language endpoints."""

    endpoint: str | None
    session_id: str | None
    query_submitted_at: _dt.datetime | None
    language_engine_response_ms: int | None
    prompt_tokens: int | None
    completion_tokens: int | None
    total_tokens: int | None
    api_version: str | None
    raw: JSON = field(repr=False, default_factory=dict)

    @classmethod
    def from_dict(cls, data: JSON) -> NLMetadata:
        tokens = _as_dict(_get(data, "llmTokens"))

        def _int(value: Any) -> int | None:
            num = _as_number(value)
            return int(num) if num is not None else None

        return cls(
            endpoint=_get(data, "endpoint"),
            session_id=_get(data, "sessionID"),
            query_submitted_at=_parse_datetime(_get(data, "querySubmittedAt")),
            language_engine_response_ms=_int(_get(data, "languageEngineResponseTime")),
            prompt_tokens=_int(_get(tokens, "promptTokens")),
            completion_tokens=_int(_get(tokens, "completionTokens")),
            total_tokens=_int(_get(tokens, "totalTokens")),
            api_version=_get(data, "apiVersion"),
            raw=data,
        )


@dataclass(frozen=True)
class InteractResponse(_RawMixin):
    """Response to ``POST /nl/interact`` (beta).

    ``response_type`` is ``"question"``, ``"result"`` or ``"error"``. An error is a
    legitimate outcome (for example the prompt did not contain a recognisable
    query), so it is returned rather than raised; call :meth:`raise_for_error`
    if you prefer an exception.
    """

    response_type: str
    query: JSON | None = None
    questions: list[Question] = field(default_factory=list)
    results: list[ResultItem] = field(default_factory=list)
    error: NLError | None = None
    metadata: NLMetadata | None = None
    injected_facts: list[JSON] = field(default_factory=list)
    invalid_facts: list[JSON] = field(default_factory=list)
    unmatched: list[str] = field(default_factory=list)
    raw: JSON = field(repr=False, default_factory=dict)

    @classmethod
    def from_dict(cls, data: JSON) -> InteractResponse:
        facts = _as_dict(_get(data, "facts"))
        error = _get(data, "error")
        metadata = _get(data, "metadata")
        response_type = str(_get(data, "responseType", default="") or "")
        if not response_type:
            response_type = (
                "error"
                if isinstance(error, dict)
                else "question"
                if _as_list(_get(data, "questions"))
                else "result"
                if _get(data, "results") is not None
                else "unknown"
            )
        return cls(
            response_type=response_type,
            query=_as_dict(_get(data, "query")) or None,
            questions=[Question.from_dict(_as_dict(q)) for q in _as_list(_get(data, "questions"))],
            results=[ResultItem.from_dict(_as_dict(r)) for r in _as_list(_get(data, "results"))],
            error=NLError.from_dict(error) if isinstance(error, dict) else None,
            metadata=NLMetadata.from_dict(metadata) if isinstance(metadata, dict) else None,
            injected_facts=[_as_dict(f) for f in _as_list(facts.get("injected"))],
            invalid_facts=[_as_dict(f) for f in _as_list(facts.get("invalid"))],
            unmatched=[str(u) for u in _as_list(facts.get("unmatched"))],
            raw=data,
        )

    @property
    def is_question(self) -> bool:
        return self.response_type == "question"

    @property
    def is_result(self) -> bool:
        return self.response_type == "result"

    @property
    def is_error(self) -> bool:
        return self.response_type == "error" or (
            self.error is not None and not self.questions and not self.results
        )

    @property
    def question(self) -> Question | None:
        return self.questions[0] if self.questions else None

    @property
    def prompt(self) -> str | None:
        """Text to show a user: the question prompt, or the suggested chat response on error."""
        if self.question is not None:
            return self.question.prompt
        if self.error is not None:
            return self.error.suggested_chat_response or self.error.message
        return None

    def raise_for_error(self) -> InteractResponse:
        """Raise :class:`~rainbird_ai.errors.NaturalLanguageError` on an error response."""
        if self.is_error:
            err = self.error
            raise NaturalLanguageError(
                err.message if err else "interact returned an error response",
                code=err.code if err else None,
                suggested_chat_response=err.suggested_chat_response if err else None,
                status_code=err.status_code if err else None,
                body=self.raw,
            )
        return self


@dataclass(frozen=True)
class ExplainResponse(_RawMixin):
    """Response to ``POST /nl/explain`` (beta): a natural-language explanation of a fact."""

    explanation: str | None
    error: NLError | None = None
    metadata: NLMetadata | None = None
    raw: JSON = field(repr=False, default_factory=dict)

    @classmethod
    def from_dict(cls, data: JSON) -> ExplainResponse:
        error = _get(data, "error")
        metadata = _get(data, "metadata")
        explanation = _get(data, "explanation")
        return cls(
            explanation=None if explanation is None else str(explanation),
            error=NLError.from_dict(error) if isinstance(error, dict) else None,
            metadata=NLMetadata.from_dict(metadata) if isinstance(metadata, dict) else None,
            raw=data,
        )

    def __str__(self) -> str:
        return self.explanation or ""


# ------------------------------------------------------------------------------- knowledge maps


@dataclass(frozen=True, init=False)
class KnowledgeMapSource(_RawMixin):
    """Raelog source and summary of a knowledge map (``GET /analysis/file/{kmID}``).

    ``raelog`` is the map's source (the API still calls it ``rblang``; ``raw`` keeps that key).
    The deprecated ``rblang`` spelling still works, both as an attribute and as a constructor
    keyword, with a :class:`DeprecationWarning`. ``concepts`` and ``relationships`` are saved
    Studio data and may be empty for a map created through the API. The endpoint is in the
    OpenAPI specification.
    """

    km_id: str
    raelog: str
    concepts: list[Any] = field(default_factory=list)
    relationships: list[Any] = field(default_factory=list)
    raw: JSON = field(repr=False, default_factory=dict)

    def __init__(
        self,
        km_id: str,
        raelog: str | None = None,
        concepts: list[Any] | None = None,
        relationships: list[Any] | None = None,
        raw: JSON | None = None,
        *,
        rblang: str | None = None,
    ) -> None:
        source = renamed_argument(raelog, rblang, new="raelog", old="rblang")
        if source is None:
            raise TypeError("KnowledgeMapSource() missing required argument: 'raelog'")
        object.__setattr__(self, "km_id", km_id)
        object.__setattr__(self, "raelog", source)
        object.__setattr__(self, "concepts", [] if concepts is None else concepts)
        object.__setattr__(self, "relationships", [] if relationships is None else relationships)
        object.__setattr__(self, "raw", {} if raw is None else raw)

    @property
    def rblang(self) -> str:
        """Deprecated alias of :attr:`raelog` (RBLang is now called Raelog)."""
        warn_renamed("KnowledgeMapSource.rblang", "KnowledgeMapSource.raelog")
        return self.raelog

    @classmethod
    def from_dict(cls, data: JSON, *, km_id: str = "") -> KnowledgeMapSource:
        source = _get(data, "raelog", "rblang", "rbl", "xml", default="")
        return cls(
            km_id=str(_get(data, "kmID", "kmid", "id", default=km_id) or km_id),
            raelog=str(source or ""),
            concepts=list(_as_list(_get(data, "concepts"))),
            relationships=list(_as_list(_get(data, "rels", "relationships"))),
            raw=data,
        )


@dataclass(frozen=True)
class CreateMapResult(_RawMixin):
    """Result of ``POST /maps`` (create a knowledge map from Raelog).

    This endpoint is not part of the public OpenAPI specification and may change.
    ``km_id`` is the GUID to use with ``start()``; ``id`` is Rainbird's numeric id. ``name``
    and ``description`` come from the response when it echoes them, else from the request.
    """

    km_id: str
    name: str | None
    id: str | int | None = None
    description: str | None = None
    raw: JSON = field(repr=False, default_factory=dict)

    @classmethod
    def from_dict(
        cls, data: JSON, *, name: str | None = None, description: str | None = None
    ) -> CreateMapResult:
        km_id = _get(data, "kmID", "kmid", "kmId", "mapId", "knowledge_map_id")
        numeric_id = _get(data, "id")
        if km_id is None:
            km_id = numeric_id
        if km_id is None:
            raise ValueError("create map response did not include a knowledge map id")
        return cls(
            km_id=str(km_id),
            name=_get(data, "name", default=name),
            id=numeric_id,
            description=_get(data, "description", default=description),
            raw=data,
        )


# ------------------------------------------- knowledge map tests, readme, validation (undocumented)


def _as_int(value: Any) -> int | None:
    number = _as_number(value)
    if number is None or (isinstance(number, float) and not number.is_integer()):
        return None
    return int(number)


class TestRunStatus(str, enum.Enum):
    """Status of a knowledge map test run (:attr:`TestRun.status`).

    ``COMPLETE`` and ``FAILED`` are final. ``COMPLETE`` means every test ran (some may still
    have failed); ``FAILED`` means the service could not finish the run (:attr:`TestRun.error`).
    """

    __test__ = False  # not a pytest test class, despite the name

    PENDING = "pending"
    RUNNING = "running"
    COMPLETE = "complete"
    FAILED = "failed"
    UNKNOWN = "unknown"

    def __str__(self) -> str:
        return str(self.value)

    @classmethod
    def parse(cls, value: Any) -> TestRunStatus | str:
        """The member for ``value``; ``None`` is ``UNKNOWN``, an unrecognised string is kept."""
        if value is None:
            return cls.UNKNOWN
        try:
            return cls(str(value))
        except ValueError:
            return str(value)


class TestResultStatus(str, enum.Enum):
    """Outcome of one test in a run (:attr:`TestResult.status`)."""

    __test__ = False  # not a pytest test class, despite the name

    PASS = "pass"
    FAIL = "fail"
    ERROR = "error"
    NOT_RUN = "notRun"
    UNKNOWN = "unknown"

    def __str__(self) -> str:
        return str(self.value)

    @classmethod
    def parse(cls, value: Any) -> TestResultStatus | str:
        """The member for ``value``; ``None`` is ``UNKNOWN``, an unrecognised string is kept."""
        if value is None:
            return cls.UNKNOWN
        try:
            return cls(str(value))
        except ValueError:
            return str(value)


@dataclass(frozen=True)
class TestSuite(_RawMixin):
    """A knowledge map's test suite, as stored by Studio's Unit Tester (``GET /maps/{kmID}/tests``).

    ``tests`` is the suite exactly as stored: a list of ``{"name", "steps"}`` objects, which may
    carry Studio-only fields such as ``lastRun``. Pass it (or this object) to ``create_tests()``
    to copy the suite to another map. This endpoint is not part of the public OpenAPI
    specification and may change.
    """

    __test__ = False  # not a pytest test class, despite the name

    km_id: str
    test_count: int
    tests: list[Any] = field(default_factory=list)
    raw: JSON = field(repr=False, default_factory=dict)

    @classmethod
    def from_dict(cls, data: JSON, *, km_id: str = "") -> TestSuite:
        tests = list(_as_list(_get(data, "tests")))
        count = _as_int(_get(data, "testCount"))
        return cls(
            km_id=str(_get(data, "kmID", default=km_id) or km_id),
            test_count=count if count is not None else len(tests),
            tests=tests,
            raw=data,
        )

    def __len__(self) -> int:
        return len(self.tests)

    def __iter__(self) -> Iterator[Any]:
        return iter(self.tests)


@dataclass(frozen=True)
class TestSuiteCreated(_RawMixin):
    """Result of ``POST /maps/{kmID}/tests`` (``create_tests()``): the suite was saved.

    This endpoint is not part of the public OpenAPI specification and may change.
    """

    __test__ = False  # not a pytest test class, despite the name

    km_id: str
    test_count: int | None
    raw: JSON = field(repr=False, default_factory=dict)

    @classmethod
    def from_dict(cls, data: JSON, *, km_id: str = "") -> TestSuiteCreated:
        return cls(
            km_id=str(_get(data, "kmID", default=km_id) or km_id),
            test_count=_as_int(_get(data, "testCount")),
            raw=data,
        )


@dataclass(frozen=True)
class TestRunStarted(_RawMixin):
    """Result of ``POST /maps/{kmID}/runs`` (``start_test_run()``): the run was queued.

    Poll it with ``get_test_run(run_id)``. ``km_id`` is the map the run was started on (from
    the request). This endpoint is not part of the public OpenAPI specification and may change.
    """

    __test__ = False  # not a pytest test class, despite the name

    run_id: str
    km_id: str | None = None
    raw: JSON = field(repr=False, default_factory=dict)

    @classmethod
    def from_dict(cls, data: JSON, *, km_id: str | None = None) -> TestRunStarted:
        run_id = _get(data, "runID", "id")
        if run_id is None or not str(run_id).strip():
            raise ValueError("start test run response did not include a run id")
        return cls(run_id=str(run_id), km_id=km_id, raw=data)


@dataclass(frozen=True)
class TestRunSummary(_RawMixin):
    """Counts for a test run (``summary``); a missing count is 0."""

    __test__ = False  # not a pytest test class, despite the name

    total: int = 0
    passed: int = 0
    failed: int = 0
    errored: int = 0
    not_run: int = 0
    raw: JSON = field(repr=False, default_factory=dict)

    @classmethod
    def from_dict(cls, data: JSON) -> TestRunSummary:
        def count(name: str) -> int:
            return _as_int(_get(data, name)) or 0

        return cls(
            total=count("total"),
            passed=count("passed"),
            failed=count("failed"),
            errored=count("errored"),
            not_run=count("notRun"),
            raw=data,
        )


@dataclass(frozen=True)
class TestResult(_RawMixin):
    """Outcome of one test in a run (``results[]``).

    ``index`` is the test's position in the suite. ``expected`` is the step expectation that
    was checked last (the test's outcome for a passing test, the mismatch for a failing one) and
    ``actual`` the engine's response to it, both free JSON; the API sends them for passing tests
    too. ``failed_step_index`` and ``errors`` are filled only when the test did not pass.
    """

    __test__ = False  # not a pytest test class, despite the name

    index: int | None
    name: str
    status: TestResultStatus | str
    failed_step_index: int | None = None
    errors: list[str] = field(default_factory=list)
    expected: Any = None
    actual: Any = None
    raw: JSON = field(repr=False, default_factory=dict)

    @classmethod
    def from_dict(cls, data: JSON) -> TestResult:
        return cls(
            index=_as_int(_get(data, "index")),
            name=str(_get(data, "name", default="") or ""),
            status=TestResultStatus.parse(_get(data, "status")),
            failed_step_index=_as_int(_get(data, "failedStepIndex")),
            errors=[str(e) for e in _as_list(_get(data, "errors")) if e is not None],
            expected=_get(data, "expected"),
            actual=_get(data, "actual"),
            raw=data,
        )

    @property
    def passed(self) -> bool:
        """``True`` when the test's status is ``pass``."""
        return self.status is TestResultStatus.PASS

    def __str__(self) -> str:
        return f"[{_part(self.index)}] {self.name}: {self.status}"


@dataclass(frozen=True)
class TestRunError(_RawMixin):
    """Why a test run failed (``error`` on a run whose status is ``failed``).

    ``category`` is ``unsupported_version``, ``suite_load``, ``engine``, ``invalid_selection``,
    ``timeout``, ``store``, ``panic``, ``abandoned`` or another value added later.
    """

    __test__ = False  # not a pytest test class, despite the name

    category: str | None
    message: str | None
    raw: JSON = field(repr=False, default_factory=dict)

    @classmethod
    def from_dict(cls, data: JSON) -> TestRunError:
        category, message = _get(data, "category"), _get(data, "message")
        return cls(
            category=None if category is None else str(category),
            message=None if message is None else str(message),
            raw=data,
        )

    def __str__(self) -> str:
        if self.category and self.message:
            return f"{self.message} ({self.category})"
        return self.message or self.category or "the test run failed"


@dataclass(frozen=True)
class TestRun(_RawMixin):
    """Status and results of a knowledge map test run (``GET /runs/{runID}``).

    A run tests the map's draft and covers every test in its suite. While ``status`` is
    ``pending`` or ``running``, ``results`` may be partly filled in. ``complete`` means every
    test ran; check :attr:`all_passed` or :attr:`summary` for the outcome. ``failed`` means the
    service could not finish the run; :attr:`error` says why. This endpoint is not part of
    the public OpenAPI specification and may change.
    """

    __test__ = False  # not a pytest test class, despite the name

    run_id: str
    status: TestRunStatus | str
    summary: TestRunSummary = field(default_factory=TestRunSummary)
    results: list[TestResult] = field(default_factory=list)
    error: TestRunError | None = None
    raw: JSON = field(repr=False, default_factory=dict)

    @classmethod
    def from_dict(cls, data: JSON, *, run_id: str = "") -> TestRun:
        error = _get(data, "error")
        return cls(
            run_id=str(_get(data, "runID", "id", default=run_id) or run_id),
            status=TestRunStatus.parse(_get(data, "status")),
            summary=TestRunSummary.from_dict(_as_dict(_get(data, "summary"))),
            results=[TestResult.from_dict(_as_dict(r)) for r in _as_list(_get(data, "results"))],
            error=TestRunError.from_dict(error) if isinstance(error, dict) else None,
            raw=data,
        )

    @property
    def is_finished(self) -> bool:
        """``True`` once the run is ``complete`` or ``failed`` (it will not change again)."""
        return self.status in (TestRunStatus.COMPLETE, TestRunStatus.FAILED)

    @property
    def is_complete(self) -> bool:
        """``True`` when every test ran (individual tests may still have failed)."""
        return self.status is TestRunStatus.COMPLETE

    @property
    def is_failed(self) -> bool:
        """``True`` when the service could not finish the run (see :attr:`error`)."""
        return self.status is TestRunStatus.FAILED

    @property
    def all_passed(self) -> bool:
        """``True`` when the run is complete and every test in it passed."""
        summary = self.summary
        return self.is_complete and summary.total > 0 and summary.passed == summary.total

    @property
    def failures(self) -> list[TestResult]:
        """Results whose status is ``fail`` or ``error``."""
        bad = (TestResultStatus.FAIL, TestResultStatus.ERROR)
        return [r for r in self.results if r.status in bad]


@dataclass(frozen=True)
class ReadmeAdded(_RawMixin):
    """Result of ``POST /maps/{kmID}/readme`` (``add_readme()``): the draft now has a readme.

    This endpoint is not part of the public OpenAPI specification and may change.
    """

    km_id: str
    raw: JSON = field(repr=False, default_factory=dict)

    @classmethod
    def from_dict(cls, data: JSON, *, km_id: str = "") -> ReadmeAdded:
        return cls(km_id=str(_get(data, "kmID", default=km_id) or km_id), raw=data)


# "Line: 1 - ...", "line 4: ...": a compiler message that already names its line.
_LINE_PREFIX = re.compile(r"\s*line\s*:?\s*(\d+)\b", re.IGNORECASE)


@dataclass(frozen=True)
class ValidationMessage(_RawMixin):
    """One compiler error or warning from ``POST /validate``; ``line`` is ``None`` when the
    compiler did not report one."""

    message: str
    line: int | None = None
    raw: JSON = field(repr=False, default_factory=dict)

    @classmethod
    def from_dict(cls, data: Any) -> ValidationMessage:
        if not isinstance(data, dict):
            return cls(message=str(data), raw={"message": data})
        return cls(
            message=str(_get(data, "message", "msg", "error", default="") or ""),
            line=_as_int(_get(data, "line")),
            raw=data,
        )

    def __str__(self) -> str:
        """``"line N: message"``, or the message alone when it has no line or already starts
        with that line number (the compiler often writes ``"Line: 1 - Expected ..."``)."""
        if self.line is None:
            return self.message
        stated = _LINE_PREFIX.match(self.message)
        if stated and int(stated.group(1)) == self.line:
            return self.message
        return f"line {self.line}: {self.message}"


@dataclass(frozen=True)
class ValidationResult(_RawMixin):
    """Result of ``POST /validate`` (``validate_raelog()``): Raelog compiled, nothing stored.

    Invalid Raelog is a normal result (HTTP 200), so check :attr:`valid`. Compilation stops at
    the first error, so ``errors`` holds at most one entry, and warnings are reported only for
    valid Raelog. This endpoint is not part of the public OpenAPI specification and may change.
    """

    valid: bool
    errors: list[ValidationMessage] = field(default_factory=list)
    warnings: list[ValidationMessage] = field(default_factory=list)
    raw: JSON = field(repr=False, default_factory=dict)

    @classmethod
    def from_dict(cls, data: JSON) -> ValidationResult:
        return cls(
            valid=_as_bool(_get(data, "valid")),
            errors=[ValidationMessage.from_dict(e) for e in _as_list(_get(data, "errors"))],
            warnings=[ValidationMessage.from_dict(w) for w in _as_list(_get(data, "warnings"))],
            raw=data,
        )


@dataclass(frozen=True)
class MapVersion(_RawMixin):
    """A saved version of a knowledge map: ``create_version()`` and ``set_live()``.

    ``version`` is the version number (1, 2, ...; the draft has none) and ``km_version_id`` the
    version's own ID, which the API calls ``uuid``. Pass ``version`` to ``start(km_id,
    version=N)`` or ``get_map_source(km_id, version=N)``. These endpoints are not part of the
    public OpenAPI specification and may change.
    """

    km_id: str
    version: int
    km_version_id: str | None = None
    raw: JSON = field(repr=False, default_factory=dict)

    @classmethod
    def from_dict(cls, data: JSON, *, km_id: str = "") -> MapVersion:
        number = _get(data, "version", "number")
        if isinstance(number, bool) or not isinstance(number, int):
            raise UnexpectedResponseError("response did not include a version number", body=data)
        version_id = _get(data, "uuid", "kmVersionID", "versionID")
        return cls(
            km_id=km_id,
            version=number,
            km_version_id=str(version_id) if version_id else None,
            raw=data,
        )


# --------------------------------------------------------------------------- one-shot decisions


class DecisionStatus(str, enum.Enum):
    """Outcome of :meth:`rainbird_ai.Rainbird.decide`.

    ``RESULT``: the engine reached at least one result. ``NO_RESULT``: the engine finished
    but could not infer anything (``results`` is empty). ``QUESTION``: the engine needs more
    information; ``Decision.question`` holds what it asked and the session is waiting.
    """

    RESULT = "result"
    NO_RESULT = "no_result"
    QUESTION = "question"

    def __str__(self) -> str:
        return str(self.value)


@dataclass(frozen=True)
class Decision:
    """Flat summary of a one-shot decision (:meth:`rainbird_ai.Rainbird.decide`).

    ``decision`` is the side of the query triple that was unknown: the best result's
    ``object`` when the query gave no object, its ``subject`` when only the object was given,
    and ``True``/``False`` (the triple holds / could not be confirmed) when both sides were
    given. ``certainty`` and ``fact_id`` come from the same best result (highest certainty);
    ``results`` lists every result. On ``QUESTION`` status, ``question`` is set and
    ``decision``, ``certainty`` and ``fact_id`` are ``None``.

    ``response`` is the underlying :class:`QuestionResponse` / :class:`ResultResponse` and
    ``raw`` its JSON, so nothing the API returned is lost. ``session`` is the
    :class:`~rainbird_ai.Session` (or ``AsyncSession``) used, with the pending question already
    tracked, so ``decision.session.answer(value)`` continues a ``QUESTION`` decision.
    ``evidence`` is filled only when evidence was requested; ``evidence_url`` is the Evidence Tree
    link for ``fact_id`` and costs no request.
    """

    status: DecisionStatus
    session_id: str
    relationship: str
    subject: Any = None
    object: Any = None
    decision: Any = None
    certainty: int | float | None = None
    fact_id: str | None = None
    question: Question | None = None
    results: list[ResultItem] = field(default_factory=list)
    evidence: list[Evidence] = field(default_factory=list)
    evidence_url: str | None = None
    km_id: str | None = None
    km_version_id: str | None = None
    response: QueryResponse | None = field(default=None, repr=False)
    session: Any = field(default=None, repr=False, compare=False)
    raw: JSON = field(repr=False, default_factory=dict)

    @classmethod
    def from_response(
        cls,
        response: QueryResponse,
        *,
        session_id: str,
        relationship: str,
        subject: Any = None,
        object: Any = None,
        evidence: list[Evidence] | None = None,
        evidence_url: str | None = None,
        km_id: str | None = None,
        km_version_id: str | None = None,
        session: Any = None,
    ) -> Decision:
        """Build a :class:`Decision` from a decisions-endpoint response and the query asked."""
        common: dict[str, Any] = {
            "session_id": session_id,
            "relationship": relationship,
            "subject": subject,
            "object": object,
            "evidence": list(evidence or []),
            "evidence_url": evidence_url,
            "km_id": km_id,
            "km_version_id": km_version_id,
            "response": response,
            "session": session,
            "raw": response.raw,
        }
        if isinstance(response, QuestionResponse):
            return cls(status=DecisionStatus.QUESTION, question=response.question, **common)
        best = response.best
        both_given = _given(subject) and _given(object)
        if best is None:
            return cls(
                status=DecisionStatus.NO_RESULT,
                decision=False if both_given else None,
                **common,
            )
        if both_given:
            value: Any = True
        elif _given(object) and not _given(subject):
            value = best.subject
        else:
            value = best.object
        return cls(
            status=DecisionStatus.RESULT,
            decision=value,
            certainty=best.certainty,
            fact_id=best.fact_id,
            results=list(response.results),
            **common,
        )

    @property
    def best(self) -> ResultItem | None:
        """The highest-certainty result, or ``None`` unless ``status`` is ``RESULT``."""
        if isinstance(self.response, ResultResponse):
            return self.response.best
        return None

    @property
    def is_question(self) -> bool:
        """``True`` when the engine asked a question instead of deciding."""
        return self.status is DecisionStatus.QUESTION

    @property
    def is_final(self) -> bool:
        """``True`` when the engine finished (``RESULT`` or ``NO_RESULT``)."""
        return self.status is not DecisionStatus.QUESTION

    def to_dict(self) -> JSON:
        """JSON-serialisable flat view: summary fields plus raw question, results and evidence."""
        return {
            "status": self.status.value,
            "decision": copy.deepcopy(self.decision),
            "certainty": self.certainty,
            "session_id": self.session_id,
            "fact_id": self.fact_id,
            "km_id": self.km_id,
            "km_version_id": self.km_version_id,
            "relationship": self.relationship,
            "subject": copy.deepcopy(self.subject),
            "object": copy.deepcopy(self.object),
            "question": self.question.to_dict() if self.question is not None else None,
            "results": [item.to_dict() for item in self.results],
            "evidence": [node.to_dict() for node in self.evidence],
            "evidence_url": self.evidence_url,
        }

    def __str__(self) -> str:
        if self.status is DecisionStatus.QUESTION and self.question is not None:
            return f"question: {self.question.prompt}"
        if self.status is DecisionStatus.NO_RESULT:
            return "no result"
        cert = f" ({self.certainty}%)" if self.certainty is not None else ""
        return f"{self.decision}{cert}"


def _given(value: Any) -> bool:
    """Whether one side of a query triple was supplied (``None``/``""`` mean unknown)."""
    return value is not None and value != ""
