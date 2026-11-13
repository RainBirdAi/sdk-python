"""Publish a knowledge map from a Raelog file, the way a CI job would.

1. ``validate_raelog()``: does the file compile? (``POST /validate`` stores nothing)
2. ``update_draft()``: replace the map's draft with the file
3. ``run_tests()``: run the map's test suite on the new draft
4. ``create_version()``: save the draft as the next numbered version
5. ``set_live()``: make that version the one ``rb.start(km_id)`` uses

Every step stops the script with a non-zero exit code when it fails, so nothing goes live unless
the Raelog compiles and every test passes. Steps 2, 4 and 5 change the map: run it against a map
you are allowed to publish. A map without tests is published untested (the script says so).

!!! UNDOCUMENTED, UNSTABLE ENDPOINTS !!!
``/validate``, ``/maps/{kmID}/draft``, ``/maps/{kmID}/versions``, ``/maps/{kmID}/live`` and the
test endpoints are NOT in Rainbird's public OpenAPI specification and may change without notice.

Environment variables:
    RAINBIRD_API_KEY   API key allowed to edit the map
    RAINBIRD_KM_ID     the knowledge map to publish
    RAINBIRD_API_URL   optional API host, default https://api.rainbird.ai

Usage: python examples/publish_map.py MAP.raelog ["version description"]
"""

from __future__ import annotations

import os
import sys

from rainbird_ai import MapCompileError, NotFoundError, Rainbird, TestRunFailedError


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    path, message = sys.argv[1], " ".join(sys.argv[2:]) or None
    km_id = os.environ["RAINBIRD_KM_ID"]
    with open(path, encoding="utf-8") as fh:
        raelog = fh.read()

    with Rainbird() as rb:  # reads RAINBIRD_API_KEY / RAINBIRD_API_URL
        checked = rb.validate_raelog(raelog)
        for note in [*checked.errors, *checked.warnings]:
            print(f"validate: {note}")  # "line 12: ..." when the compiler gives a line
        if not checked.valid:
            raise SystemExit(1)

        try:
            rb.update_draft(km_id, raelog)
        except MapCompileError as exc:  # should not happen after a clean validate
            print(f"draft refused: {exc.result.errors}")
            raise SystemExit(1) from exc
        print(f"draft of {km_id} updated")

        try:
            rb.get_tests(km_id)
        except NotFoundError:
            print("this map has no tests: publishing untested")
        else:
            try:
                run = rb.run_tests(km_id)
            except TestRunFailedError as exc:
                print(f"test run failed: {exc}")
                raise SystemExit(1) from exc
            print(f"tests: {run.summary.passed} of {run.summary.total} passed")
            if not run.all_passed:
                for result in run.failures:
                    print(f"  failed: {result.name}")
                raise SystemExit(1)

        saved = rb.create_version(km_id, message)
        live = rb.set_live(km_id, saved.version)
        print(f"version {live.version} of {km_id} is live ({live.km_version_id})")


if __name__ == "__main__":
    main()
