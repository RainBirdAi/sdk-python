# Examples

Runnable scripts for the `rainbird_ai` SDK. Each one reads its configuration from the
environment. The query scripts (`basic_query.py`, `automated_answerer.py`, `decide.py`, `evidence_tree.py`,
`inject_and_query.py`) take the relationship and subject to query as optional arguments
(defaults `speaks` / `Tom`; use values from your own knowledge map); `async_query.py` takes a
relationship followed by any number of subjects (defaults `speaks Tom Ana`);
`natural_language.py` takes a prompt; `create_map_from_raelog.py` takes a map name and needs no
`RAINBIRD_KM_ID`; `run_map_tests.py` takes an optional `SUBJECT RELATIONSHIP OBJECT` for the test
it creates when the map has none (default `Tom speaks German`):

```bash
pip install rainbird-ai
export RAINBIRD_API_KEY=...   # Rainbird Studio > knowledge map > Publish
export RAINBIRD_KM_ID=...     # knowledge map id (not needed by create_map_from_raelog.py)
export RAINBIRD_API_URL=...   # optional; default https://api.rainbird.ai
python examples/basic_query.py speaks Tom
python examples/async_query.py speaks Tom Ana
python examples/natural_language.py "Which language does Tom speak? He lives in Germany"
python examples/create_map_from_raelog.py "My map"
python examples/run_map_tests.py Tom speaks German
python examples/publish_map.py map.raelog "Release 12"
```

| Script | Shows |
| --- | --- |
| `basic_query.py` | Key-less `engine_version()` (`GET /version` needs no API key), then the sync query loop: print each question and its options, answer from `input()`. |
| `decide.py` | One-shot `rb.decide()`: inject facts, query, print the flat `Decision` (`status`, `decision`, `certainty`, `session_id`, `fact_id`, `evidence_url`) and continue on `decision.session` if the engine asks a question. |
| `automated_answerer.py` | `session.run()` with an answerer that picks from `question.options`, returns `SKIP` when allowed and `True` for yes/no questions; marks where an LLM call would go. |
| `async_query.py` | `AsyncRainbird` under `asyncio.run()`: a manual awaited loop, then several sessions in parallel with `asyncio.gather`. |
| `evidence_tree.py` | Query, then `session.evidence_tree()` for the best result printed as a nested tree in the layout of `rainbird evidence --tree` (fetched conditions become child nodes, the rest `- ...` lines) plus the Evidence Tree link from `evidence_url()`. |
| `inject_and_query.py` | Inject a list of `Fact` objects (batched automatically; note on accepted object types such as `date`), list the session's facts filtered by relationship, then query. |
| `natural_language.py` | `/nl/interact` loop handling question, result and error replies, then `/nl/explain` for the first result's fact id. |
| `create_map_from_raelog.py` | Undocumented endpoints: `create_map()` from a Raelog string, `get_map_source()`, and `KnowledgeMapError` handling. |
| `run_map_tests.py` | Undocumented endpoints, as a CI-style check: `validate_raelog()` on the map's source (skipped on a 404 from an older self-hosted engine without `/validate`), `create_tests()` when `get_tests()` finds none (note the `cf` certainty key and the expect/then offset), then `run_tests()` on the draft, printing failures and exiting 1 unless `run.all_passed`. |
| `publish_map.py` | Undocumented endpoints, as a CI-style publish: `validate_raelog()`, `update_draft()` (`MapCompileError` handling), `run_tests()` when the map has tests, then `create_version()` and `set_live()`; exits 1 at the first failure so nothing goes live untested or broken. **It changes the map.** |

The scripts call the live Rainbird API and create real sessions (`create_map_from_raelog.py`
also creates a real knowledge map, `run_map_tests.py` a test suite on your map when it has
none, which can only be changed in Studio afterwards, and `publish_map.py` replaces the draft and
publishes a new live version).
