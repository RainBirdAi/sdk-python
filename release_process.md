# Releasing the Python SDK (rainbird-ai)

Releases go out through GitLab CI. You prepare a release commit, merge it to `main`, push an
annotated `vX.Y.Z` tag, and run two manual jobs in the tag pipeline. Nobody uploads to PyPI by
hand. The pipeline is defined in the SDK repository's `.gitlab-ci.yml`, and this page covers the
steps around it.

- GitLab project: https://gitlab.com/rainbird-ai/labs/rainbird-python-sdk
- PyPI: https://pypi.org/project/rainbird-ai/
- TestPyPI: https://test.pypi.org/project/rainbird-ai/

## What the tag pipeline does

When a tag matching `vX.Y.Z` is pushed, the pipeline runs these stages in order. Each stage
starts only after the previous one has passed.

1. **check**: `lint` (ruff 0.17.1, check and format) and `typecheck` (mypy).
2. **test**: `test` on Python 3.11, 3.12, 3.13 and 3.14, plus `test-min-deps` (httpx 0.28.0 and
   anyio 4.0.0 on 3.11).
3. **build**: `build` makes the sdist and wheel, runs `twine check --strict` and **fails if the
   tag does not match `__version__`** (it looks for `dist/rainbird_ai-X.Y.Z-py3-none-any.whl`).
4. **verify**: `test-package` installs the built wheel (not the source tree) and runs the tests
   against it.
5. **testpypi**: `publish-testpypi`, a **manual** job. The pipeline shows as *blocked* until
   someone runs it.
6. **testpypi-verify**: `verify-testpypi` installs `rainbird-ai==X.Y.Z` back from TestPyPI (with
   its dependencies from PyPI), checks `rainbird --version` and runs the tests. It retries for up
   to 5 minutes while TestPyPI's index catches up.
7. **pypi**: `publish-pypi`, a **manual** job. It uploads the same files that the `build` job
   made, the ones you just tested from TestPyPI.
8. **pypi-verify**: `verify-pypi` installs `rainbird-ai==X.Y.Z` from PyPI as users do and runs
   the tests.

Only tags of the form `vX.Y.Z` get the publish jobs. Pre-release tags such as `v0.7.0rc1` run the
checks and the build but never publish.

The `build` artefacts expire after **30 days**. Both publish jobs use them, so don't leave a
release half-finished for that long.

## One-time setup

The publish jobs use **PyPI trusted publishing**: GitLab gives the job an OIDC token
(`PYPI_ID_TOKEN` / `TESTPYPI_ID_TOKEN`), and twine (6.1 or later) exchanges it for a short-lived
upload token. No secret is stored in GitLab. Check this setup once, and again whenever the GitLab
project is moved or renamed or the pipeline file changes path.

**On PyPI**, as an owner of the project, go to *Manage project → Publishing*
(https://pypi.org/manage/project/rainbird-ai/settings/publishing/) and add a GitLab publisher:

| Field                        | Value                 |
|------------------------------|-----------------------|
| Namespace                    | `rainbird-ai/labs`    |
| Project name                 | `rainbird-python-sdk` |
| Top-level pipeline file path | `.gitlab-ci.yml`      |
| Environment name             | `pypi`                |

**On TestPyPI** (a separate account and project on https://test.pypi.org/), do the same with the
environment name `testpypi`.

The environment names must match `environment: name:` in the publish jobs. They also make sure
only those two jobs can publish.

**In GitLab** (recommended, not something the pipeline needs to run):

- *Settings → Repository → Protected tags*: protect `v*`, so only maintainers can create
  release tags.
- *Operate → Environments* (*Protected environments* under *Settings → CI/CD*): protect `pypi`
  and `testpypi`, so only named people can run the publish jobs.

**Fallback: API tokens.** If trusted publishing is not available, create project-scoped API
tokens on PyPI and TestPyPI. Add them in GitLab as masked, protected CI/CD variables
`PYPI_API_TOKEN` and `TESTPYPI_API_TOKEN`. The publish jobs use them when they are set. Protected
variables are only visible to protected refs, so the `v*` tags must be protected too.

## Release steps

### 1. Choose the version

Read `## [Unreleased]` in `CHANGELOG.md` and pick the version by semver:

- **patch** (`0.6.1`): fixes only;
- **minor** (`0.7.0`): new features, new deprecations, or anything that changes behaviour in a
  way users can see;
- **major**: removing deprecated names. The changelog promises that the deprecated RBLang aliases
  (`validate_rblang`, `rblang=` and so on) stay until a future major release.

Merge everything that should ship to `main` first. If branches are stacked, merge them in order.

### 2. Make the release commit

On a branch from an up-to-date `main` (for example `release/0.7.0`), change three files:

- **`src/rainbird_ai/_version.py`**: `__version__ = "0.7.0"`. This is the only place the version
  lives. Hatchling reads it for the package, and it also feeds the `User-Agent` header and
  `rainbird --version`.
- **`CHANGELOG.md`**:
  - Add a dated heading under `## [Unreleased]` and leave `Unreleased` itself empty.
  - Make sure the entries cover every user-visible change.
  - Update the link references at the bottom:

  ```markdown
  ## [Unreleased]

  ## [0.7.0] - 2026-12-10

  ### Added
  ...

  [Unreleased]: https://github.com/RainBirdAi/sdk-python/compare/v0.7.0...HEAD
  [0.7.0]: https://github.com/RainBirdAi/sdk-python/compare/v0.6.0...v0.7.0
  [0.6.0]: https://github.com/RainBirdAi/sdk-python/compare/v0.5.0...v0.6.0
  ```

  The links use the same GitHub base as the existing entries and as `[project.urls]` in
  `pyproject.toml`. Keep them consistent with each other.
- **`README.md`**: the pinning example near the top (`rainbird-ai~=0.6.0`) becomes
  `rainbird-ai~=0.7.0`.

Commit with the message `Release 0.7.0`.

### 3. Run the checks locally

```bash
uv pip install -e ".[dev]"                 # refresh the editable install after the version bump
.venv/bin/python -m pytest -q
uvx ruff@0.17.1 check src tests            # the version CI pins; .venv's ruff may differ
uvx ruff@0.17.1 format --check src tests
.venv/bin/python -m mypy
rm -rf dist && uv build
uvx twine check --strict dist/*
ls dist/                                   # rainbird_ai-0.7.0.tar.gz and rainbird_ai-0.7.0-py3-none-any.whl
```

Without the reinstall, `tests/test_public_api.py` fails. The cause is that
`importlib.metadata.version("rainbird-ai")` still reports the old version. The code is fine.

### 4. Merge to main

Push the branch, open a merge request and wait for its pipeline to pass. The MR pipeline runs the
same check, test, build and verify jobs as the tag pipeline, without the publish stages. Then
merge it.

### 5. Tag the merge commit and push the tag

```bash
git switch main && git pull
git log -1 --oneline                       # should be the merge commit of the release MR
git tag -a v0.7.0 -m "Release 0.7.0"
git push origin v0.7.0                     # push this tag only; not --tags
```

The tag must point at a commit whose `_version.py` says the same version. Otherwise the `build`
job fails (see below). You can also create the tag in GitLab under *Code → Tags → New tag*, on
`main`, with the message `Release 0.7.0`.

### 6. Publish

Open the tag's pipeline (*Build → Pipelines*, filtered to the tag):

1. Wait for check, test, build and verify to pass. The pipeline then shows as *blocked*.
2. Run **`publish-testpypi`** (the ▶ button). `verify-testpypi` starts by itself when it is done.
3. When `verify-testpypi` has passed, run **`publish-pypi`**. `verify-pypi` follows by itself.
4. When `verify-pypi` has passed, the release is out.

If a job needs another go, retry that job. Don't start a new pipeline for the tag: a new
pipeline rebuilds the files, and TestPyPI would keep the old ones.

### 7. Afterwards

- Check https://pypi.org/project/rainbird-ai/: the new version, the rendered README and both
  files (sdist and wheel).
- Optionally create a GitLab release from the tag (*Deploy → Releases → New release*) and paste
  in the changelog section.
- Tell the people who use the SDK what changed.

## When something goes wrong

**A check, test or `build` job fails on the tag pipeline** (for example "Tag v0.7.0 does not
match the package version"). Nothing has been published. Delete the tag, fix the problem through
a merge request, and tag again:

```bash
git tag -d v0.7.0
git push origin --delete v0.7.0
```

If the tag is protected, a plain `git push --delete` may be refused. Delete it under *Code → Tags*
instead (Maintainer role).

**`publish-testpypi` or `publish-pypi` fails with an authentication or "invalid publisher"
error.** The trusted-publisher entry does not match the job. Compare it with the table under
"One-time setup": namespace, project, `.gitlab-ci.yml`, environment name. Fix it, then retry the
job.

**`verify-testpypi` fails.**

- If the log says the version "did not appear on TestPyPI", the index was slow. Retry the job.
- If the tests or `pip check` failed, the files on TestPyPI are broken. TestPyPI never accepts
  the same file name twice, even after you delete it, so this version number is used up there.
  Bump to the next patch version (for example `0.7.1`) and release that. Delete the `v0.7.0`
  tag, and fold its changelog section into the new one. Nothing reached PyPI.

**`publish-pypi` fails partway**, so one file is on PyPI and the other is not. Retrying fails,
because that job deliberately has no `--skip-existing`. Download the `build` job's `dist/`
artefact and upload only the missing file with a project-scoped PyPI token:
`uvx twine upload dist/<missing file>`.

**`verify-pypi` fails.**

- If the version "did not appear on PyPI", retry the job.
- If the tests failed, the release cannot be undone or replaced, because PyPI never accepts a
  version twice. Yank it (*Manage project → Releases → 0.7.0 → Options → Yank*, with a reason).
  `pip install rainbird-ai` then skips the yanked version unless someone pins it exactly. Fix the
  problem and release `0.7.1`.
