# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this
project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- `EVIDENCE_VIEWER_URL` (`https://evidence.raelog.ai`), the Evidence Tree v2 viewer, and a
  `viewer_url=` argument on every `evidence_url()` to point links at another copy of it.

### Changed

- `evidence_url()` (on `Rainbird`, `Session` and the async clients) and `Decision.evidence_url`
  now link to the Evidence Tree v2 viewer,
  `https://evidence.raelog.ai/?id={factID}&api={base_url}&sid={sessionID}`, instead of the
  Studio v1 viewer, which is being retired. The viewer loads the evidence from the API host in the
  link, so it works for every host.

- RBLang is now called Raelog, and the SDK's names follow it: `validate_raelog(raelog)` on
  `Rainbird` and `AsyncRainbird`, `create_map(name, raelog, description=None)` and
  `KnowledgeMapSource.raelog`. Requests and responses are unchanged: the API still calls the
  source `rblang`, which stays in request bodies and in `.raw`. `get_map_source()` and
  `KnowledgeMapSource.from_dict()` also accept a `raelog` key, in case the platform renames it.
- An empty source now raises `RainbirdConfigurationError("raelog must not be empty")`.
- CLI help and messages say Raelog (`map get --out` prints `wrote N chars of Raelog to ...`);
  the `--json` output is unchanged.
- The example `create_map_from_rblang.py` is now `create_map_from_raelog.py`.

### Deprecated

- The `studio_url=` argument of `evidence_url()`. It still builds the v1 link
  (`{studio_url}/evidence?...`) and emits a `DeprecationWarning`; passing it together with
  `viewer_url=` raises `RainbirdConfigurationError`. `Rainbird.studio_url`,
  `Environment.studio_url` and `studio_url_for()` are unchanged (Studio itself stays).

- `validate_rblang()`, the `rblang=` keyword of `create_map()`, the `KnowledgeMapSource.rblang`
  attribute and the `rblang=` keyword of the `KnowledgeMapSource` constructor. They keep working,
  emit a `DeprecationWarning` that points at the calling line, and will be removed in a future
  major release. Passing both `raelog` and `rblang` raises `RainbirdConfigurationError`.

### Fixed

- `evidence_url()` URL-encodes the fact ID, API URL and session ID, so a value containing `&`,
  `#` or a space can no longer change or add query parameters. Typical links are unchanged
  because `:` and `/` stay readable.

- The docs no longer say `POST /validate` is undeployed: Community and Enterprise serve it
  (checked on engine 4.124.0). An older self-hosted engine still answers 404 (`NotFoundError`).

## [0.6.0] - 2026-10-27

### Added

- Knowledge map test suites, test runs, readmes and RBLang validation on `Rainbird` and
  `AsyncRainbird`. **None of these endpoints is in the public OpenAPI specification; they may
  change.** All send `Version: v1`.
  - `create_tests(km_id, tests)` (`POST /maps/{kmID}/tests` -> `TestSuiteCreated`) and
    `get_tests(km_id)` (`GET /maps/{kmID}/tests` -> `TestSuite`) read and write the suite that
    Studio's Unit Tester uses. `create_tests()` also takes a `TestSuite` or its `{"tests": [...]}`
    body, so a suite can be copied between maps, and raises `InvalidFactError` before sending a
    fact that gives `certainty` instead of `cf` (the test runner would ignore it and use 100).
  - `start_test_run(km_id)` (`POST /maps/{kmID}/runs` -> `TestRunStarted`),
    `get_test_run(run_id)` (`GET /runs/{runID}` -> `TestRun`), `wait_for_test_run(run_id, *,
    poll_interval=1.0, timeout=300.0)` and `run_tests(km_id, ...)` (start, then wait). Waiting
    returns the `complete` run (check `TestRun.all_passed`), raises the new `TestRunFailedError`
    for a `failed` run and the new `TestRunTimeoutError` (a `RainbirdTimeoutError`) when the run
    has not finished in time.
  - `add_readme(km_id, readme)` (`POST /maps/{kmID}/readme` -> `ReadmeAdded`) sets the draft's
    Markdown readme when it has none.
  - `validate_rblang(rblang)` (`POST /validate` -> `ValidationResult`) compiles RBLang without
    storing it. **Not yet deployed on any Rainbird host as of 2026-10-27**: until the platform
    release that ships it, the call raises `NotFoundError`.
  - Models `TestSuite`, `TestSuiteCreated`, `TestRunStarted`, `TestRun`, `TestRunSummary`,
    `TestResult`, `TestRunError`, `ReadmeAdded`, `ValidationResult`, `ValidationMessage` and the
    enums `TestRunStatus` and `TestResultStatus`. Classes whose names start with `Test` set
    `__test__ = False`, so pytest does not try to collect them from your test modules.
- `ConflictError` (HTTP 409) and `RequestTooLargeError` (HTTP 413), both subclasses of
  `RainbirdAPIError`.
- CLI: `rainbird map validate`, `map add-readme`, `map get-tests`, `map create-tests`,
  `map run-tests` (`--no-wait`, `--poll-interval`, `--max-wait`) and `map test-run`. A new exit
  code 4 means a check failed (failing tests, invalid RBLang); exit 3 also covers a test run that
  has not finished.
- `examples/run_map_tests.py`: validate a map, give it a suite if it has none, run the suite.

### Changed

- HTTP 409 and 413 responses raise `ConflictError` / `RequestTooLargeError` instead of a plain
  `RainbirdAPIError`. Both subclass `RainbirdAPIError`, so existing `except` clauses still match.
- An error body of the form `{"error": {"type": "UNHANDLED", "trace": "<uuid>"}}` (or just
  `{"type": ...}`) now gives the message `UNHANDLED (trace <uuid>)` instead of the JSON dump of
  the inner object.

## [0.5.0] - 2026-10-22

First release published on PyPI.

[Unreleased]: https://github.com/RainBirdAi/sdk-python/compare/v0.6.0...HEAD
[0.6.0]: https://github.com/RainBirdAi/sdk-python/compare/v0.5.0...v0.6.0
[0.5.0]: https://github.com/RainBirdAi/sdk-python/releases/tag/v0.5.0
