# rainbird-ai: the Python SDK for Rae

`rainbird-ai` is the official Python client for the REST API behind [Rae](https://raelog.ai),
Rainbird's platform for decision models you can explain. A decision model is called a
**knowledge map** in Studio and in the API (its ID is the `kmID`), and that is the name used
below. Start a reasoning session against a knowledge map, inject the facts you already know, ask
a question, answer whatever the engine needs to know, and get back a decision with a certainty
score and a fact ID you can turn into a full evidence tree. Sync and async clients
share one API; every response is a typed, frozen dataclass that keeps the original JSON on `.raw`.

[![PyPI](https://img.shields.io/pypi/v/rainbird-ai.svg)](https://pypi.org/project/rainbird-ai/)
[![Python versions](https://img.shields.io/pypi/pyversions/rainbird-ai.svg)](https://pypi.org/project/rainbird-ai/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](https://github.com/RainBirdAi/sdk-python/blob/main/LICENSE)

> **Status: alpha.** The package is usable and tested, but it is pre-1.0: the public API may
> change between minor versions (`0.x`) and every such change is listed in
> [CHANGELOG.md](https://github.com/RainBirdAi/sdk-python/blob/main/CHANGELOG.md). Pin a minor
> version (`rainbird-ai~=0.6.0`) if you need stability.

## Installation

```bash
pip install rainbird-ai            # or: python -m pip install "rainbird-ai"
uv add rainbird-ai
```

Requires Python 3.11 or newer. Runtime dependencies are [httpx](https://www.python-httpx.org/) and
[anyio](https://anyio.readthedocs.io/) (the async client sleeps through it between retries).

## Getting your API key and knowledge map ID

New users sign up through Rae at [app.raelog.ai](https://app.raelog.ai/#signup), which creates the
matching Rainbird Studio account; the API key below belongs to that account.

1. Open your knowledge map in [Rainbird Studio](https://app.rainbird.ai) and go to **Publish**.
   The **API key** is shown there (it is also on your Account page). The same page has the
   access controls for the optional **evidence key** and **interaction key**.
2. The **knowledge map ID** is a GUID: open the map details menu and choose
   **View Knowledge Map ID**.

Export them as `RAINBIRD_API_KEY` and `RAINBIRD_KM_ID` and every example below works unchanged.

## Quick start

```python
from rainbird_ai import Rainbird

with Rainbird(api_key="YOUR_API_KEY") as rb:      # or omit and set RAINBIRD_API_KEY
    session = rb.start("YOUR_KM_ID")               # or omit and set RAINBIRD_KM_ID
    session.inject_fact("Tom", "lives in", "Germany")

    response = session.query("speaks", subject="Tom")
    while response.is_question:
        question = response.question
        print(question.prompt)
        if question.options:
            print("options:", ", ".join(map(str, question.options)))
        response = session.answer(input("> "))

    for result in response.results:
        print(result)                              # Tom speaks German (75%)
    if response.best:
        print("Evidence:", session.evidence_url(response.best.fact_id))
```

`query()`, `answer()`, `skip()`, `respond()` and `undo()` all return either a `QuestionResponse`
(`.is_question`) or a `ResultResponse` (`.is_result`, `.results`, `.best`, `.fact_ids`).

## The question loop explained

A `Question` tells you what the engine needs and how it must be answered:

| Form (`question.form`)         | Helper                     | Example prompt                  | What `answer()` sends                       |
| ------------------------------ | -------------------------- | ------------------------------- | ------------------------------------------- |
| `QuestionForm.FIRST`           | `question.is_first_form`   | "Does Tom speak French?"        | the question's own triple + `answer: yes/no` |
| `QuestionForm.SECOND_OBJECT`   | `question.asks_for_object` | "What language does Tom speak?" | your value in `object`                       |
| `QuestionForm.SECOND_SUBJECT`  | `question.asks_for_subject`| "Who speaks French?"            | your value in `subject`                      |

```python
q = response.question
q.prompt, q.relationship, q.subject, q.object   # the triple being asked about
q.data_type                                     # "string" | "number" | "truth" | "date"
q.options, q.can_add                            # values from q.concepts; may you add a new one?
q.plural, q.allow_unknown, q.allow_cf           # several values? skippable? certainty meaningful?
q.known_answers, response.questions             # values already known; main + extraQuestions
```

`session.answer(value, *, certainty=100, question=None, strict=True)` builds the right payload
from a plain Python value and remembers the pending question for you:

```python
from datetime import date

session.answer(True)                       # First Form: True/False or "yes"/"no"
session.answer("German")                   # Second Form Object
session.answer("Tom")                      # Second Form Subject
session.answer(["theft", "water damage"])  # plural question: several answers in one response
session.answer(42)                         # number questions take int/float
session.answer(date(2024, 1, 31))          # date questions take date/datetime (sent as "2024-01-31")
session.answer("German", certainty=80)     # when question.allow_cf is True
session.skip()                             # only when question.allow_unknown is True
session.undo()                             # roll back the last answers; returns the previous question
```

A `datetime` is sent as its calendar date only (`YYYY-MM-DD`, the time of day is dropped); pass an
`int` of epoch milliseconds if you need an instant. Integral `Decimal`s become `int`, enums
(including `str`/`int` mixin enums) use their `.value`, also for First Form yes/no answers and
truth values (an enum member whose value is `True`, `"yes"`, `"false"`, ... works); `None`, dicts,
lists (outside plural questions) and non-finite numbers (NaN or infinity, as `float` or `Decimal`)
raise `InvalidAnswerError`.

With `strict=True` (the default) the SDK raises `InvalidAnswerError` before making a request when
the value is not in `options` and `can_add` is false, when you pass several values to a
non-plural question, or when you skip a question that does not `allow_unknown` (the API would
otherwise reply 400 `Please provide an expected boolean value for unanswered.`). Options are
matched by exact text and your value is sent as-is; a purely numeric match (`5.0` or `"10.0"` for
the options `5` / `"10"`) is accepted only for a numeric answer, a number-typed question or a
numeric option, and then the option's own value is what gets sent, since that is the concept
instance the engine knows. Pass `strict=False` to let the API be the judge. Calling `answer()` with
no pending question raises `NoPendingQuestionError`.

Option checking is not a spell-checker. `canAdd` defaults to true in Raelog, so unless the map
author writes `canAdd="false"` on the relationship, `can_add` is true, any value is sent, and the
engine creates a new concept instance for it. Set `canAdd="false"` in the map when you want
misspelt answers rejected client-side.

For full control build `Answer` objects (or dicts with the API's field names) and send them with
`session.respond(answers)`:

```python
from rainbird_ai import Answer

session.respond([Answer("Tom", "speaks", "French", certainty=100, answer="yes")])
session.respond({"subject": "Germany", "relationship": "national language", "object": "German",
                 "certainty": 100})
```

`session.pending_question`, `session.result` and `session.last_response` expose the current state.
`query()`, `respond()`, `undo()` and `inject()` take `headers={...}` for extra HTTP headers on that
request only; `Rainbird(default_headers=...)` applies to every request.

## Automating the loop with `session.run()`

`run()` queries and keeps calling your `answerer(question)` until the engine returns a result.
The callback may return a value, a list of values (plural questions), an `Answer` or list of
`Answer`s, or `SKIP`.

```python
from rainbird_ai import SKIP, Rainbird

known = {"lives in": "Germany", "national language": "German"}

def answerer(question):
    if question.is_first_form:
        return False
    if question.relationship in known:
        return known[question.relationship]
    if question.allow_unknown:
        return SKIP
    raise RuntimeError(f"no answer for: {question.prompt}")

with Rainbird() as rb:
    session = rb.start()
    result = session.run("speaks", subject="Tom", answerer=answerer, max_questions=50)
    print(result.best)
```

`run()` raises `RainbirdError` once more than `max_questions` (default 100) questions have been asked.

## One call: `rb.decide()`

`decide()` does the whole start / inject / query round trip in one call and returns a flat
`Decision`, which is what scripts, connectors and LLM tools usually want:

```python
with Rainbird() as rb:
    d = rb.decide("speaks", km_id="YOUR_KM_ID", subject="Tom",
                  facts=[("Tom", "lives in", "Germany", 90)], evidence="root")

d.status          # DecisionStatus.RESULT | NO_RESULT | QUESTION
d.decision        # "German": the unknown side of the triple (object here); True/False when both were given
d.certainty       # 75
d.session_id      # the session it created
d.fact_id         # fact ID of the best result, for evidence()/explain()
d.results         # every ResultItem, not just the best
d.evidence        # [Evidence] root node (evidence="root") or whole tree (evidence="tree"); [] by default
d.evidence_url    # Evidence Tree link for fact_id (no request needed)
d.question        # the Question when status is QUESTION, else None
d.to_dict()       # flat JSON-serialisable dict of all of the above
```

Facts are injected only when given (any shape `inject()` accepts). Without an `answerer` the
first question ends the call with `status == DecisionStatus.QUESTION`; `d.session` is the
`Session` with that question pending, so `d.session.answer("German")` continues it. A session
reattached later with `rb.resume(d.session_id)` does not know the pending question, so pass it
back: `rb.resume(d.session_id).answer("German", question=d.question)`. Pass `answerer=` to have
questions answered through `session.run()` (`max_questions` applies), which makes the decision
always final. An empty result is `NO_RESULT` (`decision` is `None`, or `False` for a subject +
object check), not an error; API and network failures raise as usual. Evidence fetching is off
by default because it costs extra requests (`"tree"` is usually one `?full=true` request, or one
per node with `evidence_depth`) and needs the map's evidence key
(`evidence_key=` or `RAINBIRD_EVIDENCE_KEY`). `use_draft`, `version` and `context_id` are
forwarded to `start()`.
The async twin is `await AsyncRainbird.decide(...)`, and the CLI has `rainbird decide`.

## Injecting facts

`inject()` accepts a `Fact`, a dict, a `(subject, relationship, object[, certainty])` tuple, or a
list mixing any of those. Certainty is 0-100 (100 = certain) and defaults to 100. A fact may carry
`metadata`; the API uses `{"source": "system" | "user"}` to record whether it came from another
system (the default) or from a person, and `inject_fact(..., source="user")` is the shorthand.

```python
from rainbird_ai import Fact

session.inject_fact("Tom", "lives in", "Germany")                 # one fact, certainty 100
session.inject_fact("Tom", "lives in", "Germany", source="user")   # metadata: {"source": "user"}
session.inject(Fact("Tom", "lives in", "Germany", certainty=90))
session.inject(Fact("Tom", "works in", "Berlin", metadata={"source": "system"}))
session.inject({"subject": "Ana", "relationship": "lives in", "object": "France", "certainty": 80})
session.inject(("Ben", "lives in", "Spain"))
response = session.inject([Fact("A", "r", "x"), {"subject": "B", "relationship": "r", "object": 1},
                           ("C", "r", "y", 70)])
response.ok   # True when the API replied {"result": "OK"}
```

Rainbird accepts at most 100 KB per inject request (about 1,000 short facts), so long lists are
split automatically into requests whose JSON body stays within that limit, sent one at a time and
in order; `batch_size=` also caps the number of facts per request. The last request's
`InjectResponse` is returned. Every fact is checked before the first request, so a fact that is
malformed or too big for a request on its own (`rainbird_ai.MAX_INJECT_BYTES`) raises
`InvalidFactError` and nothing is sent; if the server rejects a later request, the facts sent
before it are already in the session. `metadata` must be plain JSON.
Malformed facts are rejected before anything is sent: `InvalidFactError` for a missing or unknown
key, a `metadata` that is not a dict, a certainty outside 0-100 or an empty list;
`InvalidAnswerError` for an unsupported object value (`None`, a dict, a list, NaN or infinity).

## Evidence

Every `ResultItem.fact_id` can be explained. Evidence is secured by default: pass the evidence key
from the Publish page as `Rainbird(evidence_key=...)`, via `RAINBIRD_EVIDENCE_KEY`, or per call.

```python
fact_id = response.best.fact_id

node = session.evidence(fact_id)                  # one Evidence node
node.fact, node.source                            # SessionFact (node.fact.source mirrors node.source);
                                                  #   FactSource.RULE / ANSWER / INJECTION / ...
if node.is_inferred:
    node.rule.bindings                            # {"S": "Tom", "O": "German", ...}
    for cond in node.rule.conditions:             # Condition (.subject/.relationship/.object/.certainty/
        print(cond)                               #   .impact/.fact_id) or ExpressionCondition (.text/.value/.was_met)
node.child_fact_ids                               # fact IDs one level down

tree = session.evidence_tree(fact_id)              # every node, root first, breadth-first
tree = session.evidence_tree(fact_id, max_depth=2, evidence_key="...")  # only two levels down
for node in session.iter_evidence_tree(fact_id):  # lazy variant, one request per node
    ...

root = session.evidence(fact_id, full=True)       # the whole tree nested in one response
for cond in root.rule.relationship_conditions:
    cond.evidence                                 # the condition fact's own Evidence (nested), or
    cond.repeated, cond.evidence_error            #   True if expanded elsewhere / why there is none
session.evidence_url(fact_id)
# https://evidence.raelog.ai/?id=<factID>&api=https://api.rainbird.ai&sid=<sessionID>
```

`evidence_tree()` asks for the whole tree in one request (`?full=true`, engine 4.123.0 and later)
and fetches only the facts that response does not expand, such as facts used inside expression
functions, so it returns exactly the list a node-by-node walk would, usually in one request. It
falls back to walking node by node when the tree is over 8 MiB (the server answers 413), too deep
to parse, or the engine ignores `full`. Pass `full=False`, or a `max_depth`, to walk node by node;
`iter_evidence_tree()` always does, so stopping early saves requests. `evidence(..., full=True)`
gives you the nested response itself (`RequestTooLargeError` over 8 MiB).

`evidence_url()` builds a link to the Evidence Tree v2 viewer (`rainbird_ai.EVIDENCE_VIEWER_URL`,
`https://evidence.raelog.ai`) and sends no request. The viewer loads the evidence from the API host
named in the link (your `base_url`), so the same viewer works for Community, Enterprise and private
hosts; opening it needs the evidence key unless link sharing is on for the map. The values are
URL-encoded. Pass `viewer_url=` to point at another copy of the viewer. The old `studio_url=`
argument still builds the link to the Evidence Tree v1 viewer in Studio, which is being retired, and
emits a `DeprecationWarning`. For sessions you did not start here use `rb.evidence(session_id,
fact_id)` and `rb.evidence_url(session_id, fact_id)`.

## Analysis

```python
info = session.knowledge_map()          # KnowledgeMapVersion
info.km_id, info.name, info.version_id, info.version_status, info.version_created   # km_id == id
info.is_draft, info.version_number      # versionNumber from the API, else "Version3" -> 3; None for drafts

facts = session.facts()                 # SessionFacts, grouped by scope
facts.global_, facts.context, facts.local, facts.all
facts = session.facts(relationships="speaks")                  # filter by one relationship
facts = session.facts(relationships=["speaks", "lives in"])    # or several
for fact in facts:                      # SessionFact: .subject.value, .relationship, .object.value,
    print(fact, fact.source)            #              .certainty, .id, .source

events = session.interactions()         # list[InteractionEvent]: .event, .created, .values
csv_text = session.interactions(format="csv")
```

Interaction logging is **off by default**. Enable it in Rainbird Studio per knowledge map version;
only sessions started after that are recorded. If the log is secured, pass the interaction key as
`Rainbird(interaction_key=...)`, `RAINBIRD_INTERACTION_KEY`, or `interactions(interaction_key=...)`.
A 200 body that is not a list of events (or an envelope with the list under `values`, `events` or
`interactions`, or a single event object) raises `UnexpectedResponseError` carrying any error text
it contains, for example a secured log answered with 200 `{"err": [...]}`.

## Natural language (beta)

`interact()` lets a user inject facts, query and answer in plain text within a session. The
response type is `"question"`, `"result"` or `"error"`. An error is a normal outcome (for example
the text contained no recognisable query), so it is returned rather than raised.

```python
r = session.interact("Tom lives in Germany. What language does Tom speak?")

if r.is_question:                          # r.response_type == "question"
    print(r.prompt)                        # first question's prompt
    r = session.interact("German")         # answer in natural language, same session
elif r.is_result:
    for item in r.results:                 # ResultItem, same shape as a query result
        print(item, item.fact_id)
else:
    print(r.error.code, r.error.message)
    print(r.error.suggested_chat_response) # user-friendly text for chat UIs

r.raise_for_error()                        # raises NaturalLanguageError instead, if you prefer
r.injected_facts, r.invalid_facts, r.unmatched, r.metadata.total_tokens

explanation = session.explain(fact_id, language="en", instructions="Use a formal tone.")
print(explanation.explanation)
```

`explain()` raises `NaturalLanguageError` when the API returns an error object instead of an
explanation. Both endpoints send the required `Version: v1` header for you.

## Async usage

`rainbird_ai.aio.AsyncRainbird` and `AsyncSession` mirror the sync API method for method.
`run()` accepts a plain or `async` answerer and `iter_evidence_tree()` is an async iterator.
Retry back-off waits with `anyio.sleep` (not `asyncio.sleep`), which is why `anyio` is a runtime
dependency; `async_engine_version()` is the async twin of `engine_version()` (see below).

```python
import asyncio

from rainbird_ai.aio import AsyncRainbird


async def main() -> None:
    async with AsyncRainbird() as rb:                 # reads RAINBIRD_API_KEY
        session = await rb.start("YOUR_KM_ID")
        await session.inject_fact("Tom", "lives in", "Germany")

        response = await session.query("speaks", subject="Tom")
        while response.is_question:
            print(response.question.prompt)
            response = await session.answer("German")

        for result in response.results:
            print(result)
        if response.best:
            print(await session.evidence_tree(response.best.fact_id))


asyncio.run(main())
```

Running several sessions concurrently is fine (`asyncio.gather` over different sessions).
Parallel injects into **one** session overwrite each other on the server, so concurrent
`inject()` calls on the same `AsyncSession` wait for each other, and each sends its batches one
at a time. The lock covers `inject()` only: a `query()` or `answer()` run alongside an inject
can land between two of its batches, so await the inject first. Two `AsyncSession` objects for
the same session id (for example from `resume()`) do not share that lock, so keep one per session.

## Configuration

Explicit constructor arguments win over environment variables.

| Argument (`Rainbird(...)` / `AsyncRainbird(...)`) | Environment variable       | Default                    | Purpose                                                          |
| ------------------------------------------------- | -------------------------- | -------------------------- | ---------------------------------------------------------------- |
| `api_key`                                         | `RAINBIRD_API_KEY`         | required                   | sent as `X-API-Key`; `STUDIO_API_KEY` is read when `RAINBIRD_API_KEY` is unset or blank (it is the name Rae's generated code samples use) |
| `base_url`                                        | `RAINBIRD_API_URL`         | `https://api.rainbird.ai`  | an `Environment` member or any host string                       |
| `evidence_key`                                    | `RAINBIRD_EVIDENCE_KEY`    | `None`                     | `x-evidence-key` for secured evidence                            |
| `interaction_key`                                 | `RAINBIRD_INTERACTION_KEY` | `None`                     | `x-interaction-key` for secured interaction logs                 |
| `engine`                                          | `RAINBIRD_ENGINE`          | `None`                     | `x-rainbird-engine`; `ENGINE_CORE` / `ENGINE_BETA` are the known names |
| `timeout`                                         |                            | `30.0`                     | seconds or an `httpx.Timeout`; `None` disables it; see below     |
| `retry`                                           |                            | `RetryPolicy()`            | see below; `NO_RETRY` turns retries off                          |
| `default_headers`                                 |                            | `{}`                       | extra headers merged (case-insensitively) into every request     |
| `http_client`                                     |                            | a new `httpx.Client`       | bring your own client (proxies, transports, tests); you close it |
| `start(km_id)`                                    | `RAINBIRD_KM_ID`           | required                   | knowledge map to start a session on                              |

```python
import httpx
from rainbird_ai import Environment, Rainbird, RetryPolicy

rb = Rainbird(base_url=Environment.ENTERPRISE)               # https://enterprise-api.rainbird.ai
rb = Rainbird(base_url=Environment.ENTERPRISE_SOUTH_AMERICA) # https://sa-enterprise-api.rainbird.ai
rb = Rainbird(base_url="https://acme-api.rainbird.ai")       # private deployment (Studio: acme.rainbird.ai)
rb = Rainbird(timeout=10, retry=RetryPolicy(max_retries=4, backoff_factor=1.0))
rb = Rainbird(default_headers={"X-Request-Source": "billing-service"})
rb = Rainbird(http_client=httpx.Client(proxy="http://proxy.internal:3128", timeout=60))

session = rb.start("KM_ID", use_draft=True)        # draft instead of the live version
session = rb.start("KM_ID", version=3)             # a specific version (not with use_draft)
session = rb.start("KM_ID", context_id="case-42")  # share context-scoped facts between sessions
session = rb.resume("existing-session-id")         # attach to a session; no request is made
```

`Environment.COMMUNITY`, `.ENTERPRISE` and `.ENTERPRISE_SOUTH_AMERICA` each expose `.studio_url`;
`rb.studio_url` gives the Studio host for whatever `base_url` is in use. A bare host such as
`acme-api.rainbird.ai` gets `https://`; an empty string falls back to `RAINBIRD_API_URL` / the
default; a non-`http(s)` scheme, a scheme without a host (`"https://"`) or a URL containing `?`
or `#` (a query string or fragment, even an empty trailing one) raises
`RainbirdConfigurationError`.

`GET /version` is public, so you can check connectivity or the engine version without a key:

```python
from rainbird_ai import NO_RETRY, async_engine_version, engine_version

engine_version()                                            # "4.89.0"; host from RAINBIRD_API_URL or default
engine_version("https://acme-api.rainbird.ai", timeout=5)   # engine=, timeout=, http_client=, retry= keyword-only
engine_version(retry=NO_RETRY)                              # one attempt; the default RetryPolicy retries 5xx
version = await async_engine_version()                      # inside a coroutine
rb.version()                                                # same endpoint through a configured client
```

**Timeouts.** The SDK's own connection pool is created with `timeout` (default 30 s). When you
bring your own `http_client`, its timeout applies unless you also pass `timeout=` explicitly, in
which case the SDK sends that value with every request so it is never silently ignored.

**RetryPolicy.** Rainbird's decision endpoints are stateful: a `POST /response` that reached the
engine but whose reply was lost would answer twice if replayed. The default policy
(`max_retries=2`, `backoff_factor=0.5`, `max_backoff=20.0`) therefore retries `GET` requests on
connection errors, timeouts and 429, 500, 502, 503 and 504 (`retry_statuses`), but retries `POST`
requests only on 429 and 503, where the service refused the request before processing it. 502
and 504 are deliberately *not* retried
for `POST`: a gateway can report them after the engine has already applied the request. `POST` is
never retried on connection errors or timeouts unless you set
`retry_post_on_transport_error=True`; `post_retry_statuses=` changes the status list. Only genuine
network failures (timeouts, connection/protocol/proxy errors) count as retryable; a malformed URL
raises `RainbirdConfigurationError` at once. Delays grow exponentially with jitter and honour
`Retry-After`.

**Redirects.** The SDK never follows redirects (its own `httpx` clients are created with
`follow_redirects=False`, so your API key is not forwarded to another host); a 3xx surfaces as
`RainbirdAPIError` with the message `unexpected redirect to <location>`, followed by the body's
error text if there is one. Keep `follow_redirects=False` on any `http_client` you supply.

## Error handling

Everything the SDK raises derives from `RainbirdError`:

```text
RainbirdError
├── RainbirdConfigurationError      missing API key / base URL, bad arguments
├── NoPendingQuestionError          answer() with nothing to answer
├── InvalidAnswerError              answer does not fit the pending question
├── InvalidFactError                fact payload is malformed
├── KnowledgeMapError               /maps created the map, but its Raelog does not compile
├── NaturalLanguageError            /nl/* endpoint returned an error object
├── TestRunFailedError              a knowledge map test run ended with status "failed"
├── RainbirdTransportError
│   ├── RainbirdConnectionError     DNS / TCP / TLS failure
│   └── RainbirdTimeoutError        request timed out
│       └── TestRunTimeoutError     gave up waiting for a test run to finish
├── UnexpectedResponseError         2xx body that is not JSON or not the documented shape
└── RainbirdAPIError                non-2xx HTTP response
    ├── BadRequestError             400
    │   └── MapCompileError         400 with a compiler report (update_draft, create_version)
    ├── AuthenticationError         401
    ├── PermissionDeniedError       403
    ├── NotFoundError               404
    ├── ConflictError               409 (e.g. the map already has tests or a readme)
    ├── RequestTooLargeError        413
    ├── RateLimitError              429
    └── ServerError                 5xx
```

```python
from rainbird_ai import (
    AuthenticationError, BadRequestError, RainbirdAPIError, RainbirdError, RateLimitError,
)

try:
    response = session.query("speaks", subject="Tom")
except AuthenticationError:
    print("check RAINBIRD_API_KEY")
except BadRequestError as exc:
    print(exc.errors)              # ["..."] from the API's {"err": [...]} body
except RateLimitError as exc:
    print("retry in", exc.retry_after, "seconds")
except RainbirdAPIError as exc:
    print(exc.status_code, exc.message, exc.body, exc.method, exc.url)
except RainbirdError as exc:       # transport errors, invalid answers, configuration, ...
    print("SDK error:", exc)
```

`RainbirdAPIError` exposes `.status_code`, `.message`, `.errors` (every error string found in the
body, whatever its shape), `.body` (parsed JSON or raw text), `.method`, `.url` and `.retry_after`
(seconds from a `Retry-After` header, when present). For text bodies `.message` is
whitespace-collapsed and truncated to 300 characters; tags are stripped only when the body is HTML
(an HTML content type, or a body starting with `<`: `<html>Bad Gateway</html>` becomes
`Bad Gateway`), so a plain-text message keeps its `<`/`>`; `.body` keeps the raw text.

A 2xx response whose body is empty or not JSON raises `UnexpectedResponseError`, not
`RainbirdAPIError`, with a message such as
`expected a JSON body from GET https://api.rainbird.ai/start/KM but got: '<html>...'`; `.body`
holds the raw text and `.status_code` the HTTP status. The same exception covers a JSON body that
lacks a required field (for example a `start` reply without a session id, or an interaction log
that is not a list of events) and a `GET /version` body that is not a plausible version: a JSON
body must carry a non-empty string or number under `version`, `engine` or `semver` (`{}`, `[]` and
`{"version": null}` are rejected), and a plain-text body must be non-empty, contain no whitespace
or `<`, and be at most 64 characters.

## Knowledge map management

> Except for `get_map_source()` (`GET /analysis/file/{kmID}`, now in the OpenAPI specification),
> the endpoints in this section are not part of the public API documentation and may change.
> They are supplied as-is; pin your SDK version if you depend on them.

### Source and new maps

Raelog is the new name for RBLang, the XML language a knowledge map is written in (files use the
`.raelog` extension). The SDK's names follow it: `KnowledgeMapSource.raelog`,
`create_map(name, raelog)` and `validate_raelog()`. The API itself still calls the source `rblang`,
so that key stays in request bodies and in `.raw`. The old spellings (`source.rblang`,
`create_map(..., rblang=...)`, `validate_rblang()`) keep working and emit a `DeprecationWarning`.

```python
source = rb.get_map_source("KM_ID")     # GET /analysis/file/{kmID}
source.raelog                           # the Raelog XML
source.concepts, source.relationships   # saved Studio data; may be empty for maps created by API
rb.get_map_source("KM_ID", filter="raelog")              # only the source (skips the Studio data)
rb.get_map_source("KM_ID", filter=["concepts", "relationships"])  # .raelog is then ""

raelog = """<?xml version="1.0" encoding="UTF-8"?>
<rbl:kb xmlns:rbl="http://rbl.io/schema/RBLang">
  <concept name="Person" type="string"/>
  <concept name="Language" type="string"/>
  <rel name="speaks" subject="Person" object="Language"/>
  <concinst name="Tom" type="Person"/>
  <concinst name="German" type="Language"/>
  <relinst type="speaks" subject="Tom" object="German" cf="100"/>
</rbl:kb>"""

created = rb.create_map("Languages", raelog, description="Who speaks what")   # POST /maps
created.km_id                                   # GUID to pass to rb.start()
created.id                                      # Rainbird's numeric id
created.description                             # optional; sent only when you pass it

rb.create_map("Open languages", raelog, evidence_security=False)  # evidence readable without a key
```

New maps have evidence security on, so fetching their evidence needs the map's evidence key.
`evidence_security=False` creates the map with it off (sent as `"evidenceSecurity": false`); leave
it out to keep Rainbird's default. It needs engine 4.124.0 or later (an older engine ignores the
field and the map stays secured), and the API cannot change it afterwards; Studio can.

When the Raelog does not compile, Rainbird still creates and keeps the map: it answers HTTP 201
with the map's `kmID` and `id` plus an `error` key. The SDK turns that into `KnowledgeMapError`
(`.errors`, `.body`; the kept map's ids are in `.body`), so fix the Raelog of that map or delete it
in Studio. Only a truthy `err`, `errors` or `error` value counts as a failure (`{"error": false}`,
`null`, `""`, `0`, `[]` and `{}` are success); an informational `message` alongside `kmID` on a
success body does not. A map name Rainbird does not accept (for example one containing `:`) is
rejected with HTTP 400 `NAME_ERROR`, and a description containing `,` or `;` with HTTP 400
`DESCRIPTION_ERROR` (both `BadRequestError`, and no map is created).

### Test suites and test runs

A map's test suite is the one Studio's Unit Tester stores, so tests created through the SDK show
up in Studio and the other way round. A run always tests the map's **draft** and covers the whole
suite.

```python
tests = [
    {
        "name": "Fred speaks French",
        "steps": [
            # "expect" checks the response to the previous step, so the first one is "none".
            {"expect": {"type": "none"},
             "then": {"type": "Query", "subject": "Fred", "relationship": "speaks"}},
            {"expect": {"type": "Expect Result",
                        "results": [{"subject": "Fred", "relationship": "speaks",
                                     "object": "French", "cf": 100}]},
             "then": {"type": "none"}},
        ],
    }
]
rb.create_tests("KM_ID", tests)          # POST /maps/{kmID}/tests -> TestSuiteCreated
suite = rb.get_tests("KM_ID")            # GET  /maps/{kmID}/tests -> TestSuite (.tests as stored)

run = rb.run_tests("KM_ID")              # start, then poll every second for up to 300 s
print(run.summary.passed, "of", run.summary.total, "passed")
for result in run.failures:              # tests whose status is "fail" or "error"
    print(result.index, result.name, result.failed_step_index, result.errors)
```

Each step's `then` is `none`, `Query` (`relationship`, optional `subject`/`object`), `Inject`
(`inject`: a list of facts) or `Respond` (`with`: a list of answers); its `expect` is `none`,
`Expect Question` (`prompt`, optional `subtype: "First Form"`) or `Expect Result` (`results`,
matched in any order). The last step's `expect` is the test's expected outcome. **Certainty is
written `cf`, not `certainty`**: the test runner ignores `certainty` and treats the fact as
certain, so `create_tests()` raises `InvalidFactError` for a fact that uses it. The server checks
the rest (a non-blank `name`, a `steps` list, `expect` and `then` objects in every step) and answers
`BadRequestError`; an unknown step type only shows up when the test runs, as status `error`.

A map gets a suite once: `create_tests()` on a map that has tests raises `ConflictError` (409), and
there is no API to replace or delete a suite (edit it in Studio). `get_tests()` raises
`NotFoundError` when the map has none. To copy a suite, pass the `TestSuite` (or its
`{"tests": [...]}` body) to `create_tests()` for the other map.

`run_tests()` is `start_test_run()`, which returns `TestRunStarted.run_id` at once, followed by
`wait_for_test_run(run_id, poll_interval=1.0, timeout=300.0)`, which polls `get_test_run()`:

- A `complete` run is returned even when tests failed: check `run.all_passed`, `run.summary`
  (`total`, `passed`, `failed`, `errored`, `not_run`) and `run.results` / `run.failures`
  (`TestResult`: `index`, `name`, `status`, `failed_step_index`, `errors`, `expected`, `actual`).
- A `failed` run, one the service could not finish (for example a map without tests, category
  `suite_load`), raises `TestRunFailedError` with `.category` and `.run`.
- A run still unfinished after `timeout` seconds raises `TestRunTimeoutError`, a
  `RainbirdTimeoutError`. The run carries on: call `wait_for_test_run(exc.run_id)` to keep waiting.
  `timeout=None` waits indefinitely (the server abandons a run after 15 minutes without progress).
  This `timeout` is the overall wait, not the client's per-request `timeout`.

`get_test_run()` raises `NotFoundError` both for an unknown run id and for a run on someone else's
map (deliberately not 403), so a 404 never means "still starting". Like every `POST`,
`start_test_run()` is retried on 429 and 503, which could start a second, harmless run.

### Readme

```python
rb.add_readme("KM_ID", "# Languages\n\nWho speaks what.")   # POST /maps/{kmID}/readme -> ReadmeAdded
```

This sets the Markdown readme of the map's **draft**, and only when the draft has none (blank text
or Studio's cleared `<p><br></p>` count as none); otherwise it raises `ConflictError`. Published
versions keep their own readme, so the new one reaches users with the next published version. The
server rejects a readme over 100,000 characters, or one that starts with `<` (Studio would open it
as HTML), with `BadRequestError`. There is no API to replace or delete a readme.

### Validating Raelog

> `POST /validate` shipped after the other endpoints here; Community and Enterprise serve it
> (checked on engine 4.124.0 in November 2026). An older self-hosted engine answers 404, which
> `validate_raelog()` raises as `NotFoundError`.

```python
result = rb.validate_raelog(raelog)     # POST /validate -> ValidationResult; nothing is stored
if not result.valid:
    for error in result.errors:         # at most one: compilation stops at the first error
        print(error.line, error.message)        # line is None when the compiler gives none
for warning in result.warnings:         # reported only for valid Raelog
    print(warning)                      # "line 12: ..."
```

Invalid Raelog is a normal result (HTTP 200), not an exception. The server allows up to 5 minutes
for very large maps, so the SDK's own client waits up to 320 seconds for this call (an explicit
`Rainbird(timeout=...)` or your own `http_client` still decides). A body over the size limit (1 MB
for tests and readmes, 10 MB for `/validate`) raises `RequestTooLargeError` (413).

### Drafts, versions and the live version

A knowledge map has one editable **draft** and numbered **versions** saved from it; one version is
**live**, and `rb.start(km_id)` runs on it (on the draft when none is live). These calls let a CI
job publish a map without Studio:

```python
from rainbird_ai import MapCompileError

try:
    report = rb.update_draft(km_id, raelog)     # PUT /maps/{kmID}/draft; saved only if it compiles
except MapCompileError as exc:                  # a BadRequestError; the draft is unchanged
    for error in exc.result.errors:             # the same report validate_raelog() returns
        print(error.line, error.message)
    raise
for warning in report.warnings:
    print(warning)

run = rb.run_tests(km_id)                       # the tests run on the draft
if run.all_passed:
    saved = rb.create_version(km_id, "Release 12")   # POST /maps/{kmID}/versions -> MapVersion
    saved.version, saved.km_version_id               # 3, "<the version's own id>"
    rb.set_live(km_id, saved.version)                # PUT /maps/{kmID}/live

rb.get_map_source(km_id, version="auto")        # the live version, else the draft
rb.get_map_source(km_id, version=2)             # a numbered version (404 if there is none)
```

- `update_draft()` returns the compiler report (`valid` is `True`; check `warnings`). Compiling can
  take minutes on a very large map, so the SDK's own client waits up to 320 seconds for the reply
  (also for `create_version()` and `validate_raelog()`), unless you set `timeout=`.
- `create_version()` copies the draft's tests onto the new version; `message` (the version's
  description) is at most 2,000 characters, checked before sending. A draft that does not compile
  raises `MapCompileError` and saves nothing. The new version is not live until `set_live()`.
- `set_live()` takes a saved version number (1 or more; the draft cannot go live, checked before
  sending). Repeating it for the live version succeeds again; an unknown number raises
  `NotFoundError` (`Can't find Version`).
- Pass the map's own ID: a saved version's ID (`km_version_id`) in its place is a `NotFoundError`.
- `create_map()` keeps a map whose Raelog does not compile; `KnowledgeMapError.km_id` names it, so
  you can fix it with `update_draft(exc.km_id, fixed)`.

## Command line

Installing the package adds a `rainbird` command. It reads the same environment variables as the
client, and the global options `--api-key`, `--base-url`, `--engine`, `--evidence-key`,
`--interaction-key`, `--timeout` and `--json` (print the raw API JSON) may be given before or after
the subcommand (`rainbird --json version` and `rainbird version --json` are equivalent). Without
`--timeout` the SDK's defaults apply: 30 seconds, and up to 320 seconds for the map commands that
compile Raelog (`map validate`, `map update-draft`, `map save-version`).

```bash
export RAINBIRD_API_KEY=... RAINBIRD_KM_ID=...

rainbird version                                              # engine and SDK versions (no API key needed)
rainbird start --draft                                        # start a session, print its id
rainbird query -r speaks -s Tom                               # interactive question loop
rainbird query -r speaks -s Tom --fact Tom "lives in" Germany --answers German --json
rainbird query -r speaks -s Tom --answers "?" "theft,water damage" German@80 --no-input
rainbird decide -r speaks -s Tom --fact Tom "lives in" Germany --evidence root --json   # one-shot Decision
rainbird inject --session SID --fact Tom "lives in" Germany --fact Ana "lives in" France 80
rainbird evidence --session SID --fact-id WA:RF:... --tree --url   # nested tree + evidence link
rainbird interact "Tom lives in Germany. What does Tom speak?"
rainbird interactions --session SID --format csv
rainbird map get KM_ID --out map.raelog                       # GET /analysis/file/{kmID}
rainbird map create --name "My map" --file map.raelog --description "Claims triage"   # --description is optional
rainbird map create --name "Open map" --file map.raelog --no-evidence-security   # evidence readable without a key
rainbird map validate --file map.raelog                       # exit 4 if the Raelog is invalid
rainbird map update-draft KM_ID --file map.raelog             # save the draft; exit 4 if invalid
rainbird map save-version KM_ID --message "Release 12"        # draft -> next numbered version
rainbird map set-live KM_ID 3                                 # make version 3 the live one
rainbird map get KM_ID --version auto                         # live version (else the draft)
rainbird map add-readme KM_ID --file README.md
rainbird map get-tests KM_ID --out tests.json                 # list the suite, or save it as JSON
rainbird map create-tests KM_ID --file tests.json             # a JSON list, or get-tests --json output
rainbird map run-tests KM_ID                                  # run on the draft and wait; exit 4 if a test fails
rainbird map test-run RUN_ID                                  # a run started with run-tests --no-wait
```

Further commands: `respond`, `undo`, `explain`, `facts`, `session`; run `rainbird COMMAND --help`.
`decide` runs start / inject / query once and prints the `Decision` summary (`status`, `decision`,
`certainty`, `session`, `fact_id`, `evidence` URL; every result when there are several; the
evidence tree with `--evidence root|tree [--max-depth N]`), or `Decision.to_dict()` with `--json`.
It never prompts: a question is printed with status `question` and the command exits 3.
In `--answers` (and at the interactive prompt), `?` skips a question, `a,b` answers a plural
question and `value@80` sets the certainty; an `@` only counts as the certainty separator when a
number follows, so `tom@example.com` is a plain value, while a numeric suffix outside 0-100
(`German@150`, `German@-5`) is an error and an empty answer is rejected (`answer must not be
empty`). `?@50` still skips (the certainty is dropped), and certainty applies to the whole answer,
so write `a, b@70` rather than `a@70, b@80` (rejected). Scripted answers are checked only when
their question arrives, so a rejected one stops the run with exit code 1 after the session has
started; in interactive mode an answer the SDK or the engine rejects (`InvalidAnswerError`,
`InvalidFactError`, HTTP 400) is reported on stderr as `  ! ...` and the question is asked again,
while any other error (401, session not found, network) exits 1 at once. With `--json` the
interactive questions and prompts go to stderr, so stdout is always a single JSON document.
`--file` takes a JSON object, a list of fact objects, or a list of
`[subject, relationship, object, certainty?]` lists; anything else, a flat
`["Tom", "lives in", "Germany"]` included, is a usage error.
`evidence --tree` prints the tree nested: the root at column 0, each supporting fact indented two
spaces under the fact it supports, inline conditions as `- ...` lines, facts referenced only from
expression functions beneath their expression, and anything fetched but not reachable from the
root appended at the end.
`map run-tests` prints `rainbird: started test run RUN_ID` to stderr, waits (`--poll-interval`,
default 1 second; `--max-wait`, default 300 seconds) and prints one summary line plus a line per
failing test; `--json` prints the run instead, and `--no-wait` only the run id. `map create-tests`
checks the file (valid JSON, a non-empty list of tests, `cf` rather than `certainty`) before any
request and exits 2 when it is wrong.

Exit codes: `0` success; `1` API, SDK or file error (message on stderr; this includes `respond`
answers that are valid JSON but not answer-shaped, which are rejected before any request, and a
test run that ended `failed`); `2` usage error (also an invalid `--fact`, such as a non-numeric or
out-of-range certainty, malformed or wrongly shaped `--file` JSON, or `respond` answers that are
not valid JSON); `3` a question is still pending and no input is available (`--no-input`,
non-interactive stdin or Ctrl-D): the question is printed to stdout (with `--json`, the question
response plus `"session_id"`) and `rainbird: session SID is waiting for an answer; resume with
--session SID` to stderr; `3` is also used when a test run has not finished (`map test-run`, or
`map run-tests` after `--max-wait`); `4` a check failed: `map run-tests` or `map test-run` found
failing tests, or `map validate`, `map update-draft` or `map save-version` found an error in the
Raelog; `130` interrupted.

## Testing your own code

Inject an `httpx.Client` with an `httpx.MockTransport` to exercise your code without the network.
The SDK's own test-suite does this with a stateful in-memory fake (`tests/conftest.py`).

```python
import httpx
from rainbird_ai import Rainbird

def handler(request: httpx.Request) -> httpx.Response:
    path = request.url.path
    if path.startswith("/start/"):
        return httpx.Response(200, json={"id": "sid-1", "kmVersion": {"id": "v-1"}})
    if path.endswith("/query"):
        return httpx.Response(200, json={"sid": "sid-1", "result": [
            {"subject": "Tom", "relationship": "speaks", "object": "German",
             "certainty": 75, "factID": "WA:RF:abc"}]})
    return httpx.Response(404, json={"err": ["not found"]})

http = httpx.Client(transport=httpx.MockTransport(handler))
with Rainbird(api_key="test", base_url="https://fake-api.rainbird.ai", http_client=http) as rb:
    session = rb.start("km-1")
    response = session.query("speaks", subject="Tom")
    assert response.is_result and response.best.object == "German"
http.close()
```

## Requirements

- Python 3.11+
- `httpx>=0.28,<1.0`
- `anyio>=4`

## Links

- Developer documentation: https://docs.rainbird.ai/rainbird/developer-docs/overview
- API reference: https://rainbird.redoc.ly/
- OpenAPI specification: https://api.rainbird.ai/docs/openapi.yaml

## Contributing

```bash
uv venv && uv pip install -e ".[dev]"
.venv/bin/pytest                                   # unit tests against the in-memory fake API
RAINBIRD_API_KEY=... RAINBIRD_KM_ID=... .venv/bin/pytest -m integration   # real API
.venv/bin/ruff check src tests && .venv/bin/ruff format --check src tests
.venv/bin/mypy                                     # strict, on src/
```

## License

MIT. See [LICENSE](https://github.com/RainBirdAi/sdk-python/blob/main/LICENSE).
