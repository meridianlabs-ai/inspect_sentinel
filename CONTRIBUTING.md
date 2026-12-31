# Contributing to Inspect Sentinel

Thanks for your interest in contributing. Bug reports, doc fixes, and core changes are all welcome.

<!-- BEGIN shared text from meridianlabs-ai/actions policy/CONTRIBUTING.md. Change it there, not here. -->
## How contributions work

**Security first:** a suspected vulnerability is the exception to
everything below. Do not describe it in a public issue, comment or pull
request; report it privately as [SECURITY.md](SECURITY.md) says.

There are two paths:

- **Qualified contributors**: maintainers and collaborators (anyone with
  triage access or more to this repository) and accounts on the shared
  roster at the pinned version of `meridianlabs-ai/actions`
  ([latest roster](https://github.com/meridianlabs-ai/actions/blob/main/qualified.yml)) may open PRs directly. This repository
  can add accounts in `.github/qualified.yml`. To check whether you
  qualify here, find the SHA after `pr-gate@` in this repository's gate
  workflow. Open `qualified.yml` in `meridianlabs-ai/actions` at that SHA.

- **Everyone else**: Start from an open issue a maintainer has labeled `accepted`
  before writing code, and reference it from your PR (`Fixes #NNN`).
  `good first issue` counts as `accepted`. This
  applies regardless of your contribution history here, and regardless of
  who filed the issue — what matters is that a maintainer has accepted it.
  Link an open, accepted issue in this repository or in another repository
  the project explicitly allows. In enforcement mode, PRs that aren't
  linked to one are closed automatically, with a comment explaining the way
  forward. During a dry run, the gate only adds the `gate-dry-run` label to
  PRs it would close, and takes it off a PR that passes again. The gate
  counts open issues and issues closed as completed since the PR opened. A
  `deferred` or `maintainer-only` label on an issue closed since then still
  counts, whatever the reason it was closed. It ignores
  issues closed before the PR opened, including their `deferred` and
  `maintainer-only` labels. Once a
  linked issue is accepted and none is deferred or maintainer-only, comment
  on the PR asking a maintainer to reopen it. The gate will check it again.
  **Exception:** trivial documentation fixes (typos, broken links — docs
  files only, under 25 changed lines) are welcome directly. Every file
  must have at least one added or deleted line. For a rename, both paths
  must count as docs. The gate
  checks a PR again whenever it is pushed to or edited, and once a day. It checks PRs into
  the default branch only, because GitHub ignores `Fixes #NNN` on any other
  target; a maintainer handles the rest by hand.

On the issue-first path, please don't open a pull request, draft or
otherwise, until its issue is `accepted`. A draft isn't checked by the gate,
but it still appears in everyone's queue, and work on an issue we go on to
defer is wasted effort for you. If you want to show a failing test or a
reproduction, put it in the issue.

The gate checks PRs opened at or after this repository's policy start time.
Stale warnings and closure for inactivity apply only to PRs opened after that
time. Maintainers handle older PRs by hand.

After 60 days of inactivity, a non-draft PR gets a warning. If there's no
further activity for 7 days, it closes; to pick it up again, comment on it
and ask a maintainer to reopen it. And
whatever your path, check for an existing open PR
addressing the same problem before opening yours: duplicates are closed in favor of the earlier
PR unless a maintainer has asked for an alternative.

Every PR must state that you ran the tests that cover your change, including
any opt-in suites (slow, API-key, Docker) that cover it, name them, and give
their results. A PR without that statement is not ready for review.

Issues a maintainer has labeled `deferred` are decisions not to prioritize
that work right now. Comment on a deferred issue with new evidence or
demand if you think it should be revisited.

Issues labeled `maintainer-only` are work we want done but have reserved for
a maintainer, usually because it touches a design or an area we need to own
directly. Use cases and evidence are still welcome as comments on the issue.

The gate passes PRs from qualified contributors and PRs a maintainer labels
`qualified`. For other PRs, a linked `deferred` or `maintainer-only` issue
overrides acceptance and the trivial docs exception. In enforcement mode,
such a PR is closed automatically, even when it also links an accepted issue.

**Why:** like most open-source projects, we now receive a large volume of
unrequested, often agent-generated PRs. Reviewing a PR is time-consuming;
agreeing on a direction in an issue first is much easier. This policy spends
our review time on work we've agreed we want and spares you writing code we
can't merge.

## What we accept

Accepting an issue commits maintainer time to reviewing a fix, so `accepted`
is a decision that the work is worth doing now, not a confirmation that the
report is correct. We accept issues that meet at least one of these:

- **Someone hit it.** You, or a user you are reporting for, ran into the
  problem while using the project for real work, and it had a consequence: a
  failed run, a wrong result, lost time.
- **It affects typical usage.** The behavior is reached through documented,
  ordinary use, not only through an unusual construction.
- **It is a regression.** It worked in an earlier release and no longer does.
  Tell us the last version that worked.
- **It silently gives a wrong result.** A documented feature, used as
  documented, produces a wrong value without an error, on input that real
  use actually produces. Show that input in the report; an input constructed
  to reach the code path does not count. We take these even when nobody has
  reported hitting one, because a silently wrong result is the failure
  nobody can report. Crashes, hangs and crafted inputs are judged by the
  other criteria.

Reports that are technically correct but meet none of these are usually
labeled `deferred`. That covers most findings from reading or scanning the
code: edge cases that need a mock or a hand-built input to trigger,
inconsistencies with no visible effect, and small gaps between the docs and
the code. Findings from reading or scanning the code are labeled `deferred`
without individual review unless they meet the silently-wrong-result
criterion above. Deferred is not rejected. If you later hit the problem in
real use, comment with what happened and we will look again.

### Writing a report we can act on

- **Lead with what you saw.** Put the command you ran, what happened and what
  you expected first. Root-cause analysis and a proposed fix are welcome, but
  after that.
- **Say how you found it.** Tell us whether you hit this while using the
  project or found it by reading or scanning the code, and with which tool.
  The two are weighed differently, and saying so up front saves us asking.
- **Show a realistic trigger.** A reproduction using a mock or a hand-built
  input is fine for demonstrating a bug, but tell us how ordinary use reaches
  the same path. If you can't, expect a deferral.
- **One issue per problem.** Separate reports for separate bugs; don't
  bundle several findings into one issue.
<!-- END shared text from meridianlabs-ai/actions policy/CONTRIBUTING.md -->

## Development setup

Inspect Sentinel uses [uv](https://docs.astral.sh/uv/) for environment and dependency management, and requires Python 3.11+. Install uv 0.13.4 or later, then clone the repository and create the environment:

```bash
git clone https://github.com/meridianlabs-ai/inspect_sentinel
cd inspect_sentinel
uv sync --locked --extra dev
```

`uv sync --locked` creates `.venv` with the exact versions in `uv.lock`, the `dev` extra included, and installs sentinel editable. It fails if `uv.lock` is out of date with `pyproject.toml`. Run Python commands from the environment: `.venv/bin/<command>`, `uv run --no-sync <command>`, or an activated venv (`source .venv/bin/activate`). A plain `uv run` also works, but it reinstalls the locked inspect_ai and inspect_scout over a local editable checkout (below). `make check` and `make test` call the tools directly. `uv sync --locked` without `--extra dev` removes the dev tools again.

The development environment pins 3.13 (`.python-version`). CI covers both ends of the supported range: 3.11 proves the floor still works, and 3.14 exercises the newest interpreter. `make check` only ever sees the 3.13 environment, so a construct that is new in 3.12 or later passes locally and fails in CI on 3.11. To reproduce the floor locally, install the same lock into a second environment:

```bash
UV_PROJECT_ENVIRONMENT=/tmp/py311 uv sync --locked --extra dev --python 3.11
.venv/bin/pyright --pythonpath /tmp/py311/bin/python
/tmp/py311/bin/pytest
```

### Dependencies

[DEPENDENCIES.md](https://github.com/meridianlabs-ai/actions/blob/main/DEPENDENCIES.md) in meridianlabs-ai/actions tells how the Inspect repositories install and change dependencies. It covers the lock file, the cooldown, the canaries, inspect_ai `main`, the release build tools, and the procedures to add or update a dependency. Follow it. It is the same for every Inspect repository, so this file does not repeat it.

For this repository:

- inspect-ai and inspect-scout come from PyPI, like every other dependency. Their `pyproject.toml` entries are ordinary version floors, and `uv.lock` records the releases CI installs. They have no uv cooldown (`false` in `[tool.uv.exclude-newer-package]`), so a new release can be locked at once.
- A change that needs an inspect_ai or inspect_scout API that has not been released can be developed against a local checkout (`uv pip install --no-deps -e ../inspect_ai`), but it cannot merge until that release is on PyPI and the floor and `uv.lock` are updated.
- The 6-hour packages are in `[tool.uv.exclude-newer-package]` in `pyproject.toml`.

## Checks and tests

Before opening a PR, make sure these pass:

```bash
make check   # pyright + ruff check --fix + ruff format
make test    # pytest
```

To run a single test:

```bash
pytest tests/path/to/test.py::test_name -v
```

The Envoy shim's tests run a real Envoy in Docker, and are skipped where Docker isn't running. To test against another Envoy release, set `SENTINEL_ENVOY_IMAGE`, such as `envoyproxy/envoy:v1.39.1`.

The shim's gRPC code in `src/inspect_sentinel/sidecar/envoy/_proto` is generated from Envoy's protos. Don't edit it: change `scripts/generate_envoy_protos.py`, or the Envoy release it names, and run `make envoy-protos`.

## The health UI's frontend

The health UI (`--ui-port`, described under "The Health UI" in `docs/server.qmd`) is a web app, `apps/sentinel` in [ts-mono](https://github.com/meridianlabs-ai/ts-mono). ts-mono is mounted here as a git submodule at `src/inspect_sentinel/_view/ts-mono`, and the built app is checked in at `src/inspect_sentinel/_view/dist`, as ordinary files.

**Python-only work** needs neither Node nor the submodule: the built app comes with every checkout.

**Frontend work** needs the submodule and its dependencies:

```bash
git submodule update --init
cd src/inspect_sentinel/_view/ts-mono
pnpm install
```

`git config submodule.recurse true` is recommended, so that `git pull` keeps the submodule's working tree in step. ts-mono's own `CONTRIBUTING.md` covers working in it.

These files are generated, never edited by hand:

| File | Regenerate it with |
| --- | --- |
| `src/inspect_sentinel/_view/openapi.json`, the UI's API, from `src/inspect_sentinel/sidecar/_ui_models.py` | `python -m inspect_sentinel.sidecar._ui_models` |
| `apps/sentinel/src/types/generated.ts` in ts-mono, from `openapi.json` | `pnpm --filter sentinel types:generate`, in the submodule |
| `src/inspect_sentinel/_view/dist`, the built app | `pnpm turbo run build --filter=sentinel --force`, in the submodule |

`tests/sidecar/test_ui_models.py` fails when `openapi.json` doesn't match the models.

A change that touches both repositories lands in ts-mono first:

1. Here, change the Python side and regenerate `openapi.json`.
2. In the submodule, on a branch: regenerate `generated.ts`, change the app, run `pnpm check` and `pnpm test`, and open a pull request in ts-mono. Wait for it to merge.
3. Here, check out the merged commit of ts-mono's `main` in the submodule, rebuild `dist`, and commit the submodule pointer, `openapi.json` and `dist` together. The pointer must be a commit on ts-mono's `main`.

## Code style

- Type-annotate all functions (including tests). Use modern syntax (`X | None`, `list[str]`).
- Google-style docstrings for public APIs.
- `ruff` handles formatting and import order; don't fight it.
- Don't catch exceptions defensively — let unexpected errors propagate.

See [`AGENTS.md`](AGENTS.md) for the full conventions used in this repo.

## Design documents

`design/` holds the design this package implements. A change to public API should cite the section it implements, and a change that departs from the design should update the design document in the same PR.

## Building the docs

Docs live in `docs/` and are built with [Quarto](https://quarto.org). The Quarto CLI and the doc-build dependencies are in the `doc` extra. `dev` leaves it out, so CI doesn't install them. `make docs` installs the `doc` extra and renders the docs to `docs/_site/`. To run Quarto yourself:

```bash
uv sync --locked --extra dev --extra doc
cd docs
source ../.venv/bin/activate
quarto render        # outputs to docs/_site/
quarto preview       # live-reload server
```

The venv must be activated (not just `uv run quarto`) so the reference-page filter can import `griffe` and the `inspect_sentinel` package itself.

## Updating the docs extension

`docs/_extensions/` holds a checked-in copy of the [inspect-docs](https://github.com/meridianlabs-ai/inspect-docs) Quarto extension, which contributes the project type `_quarto.yml` declares. It is committed (per Quarto convention) so that a fresh clone can render without any install step.

To pull a newer version:

```bash
cd docs
mv _quarto.yml _quarto.yml.bak
quarto update meridianlabs-ai/inspect-docs --no-prompt
mv _quarto.yml.bak _quarto.yml
```

The `mv` is a bootstrap workaround, not superstition: `quarto add`/`update` parses `_quarto.yml` to choose an install directory, so it chokes on the very project type the extension provides. Commit the resulting diff.

## Pull requests

- Branch from `main`; we squash-merge.
- Keep PRs focused on one change.
- Add or update tests for behavior changes.

## Commit messages and releases

We use [Conventional Commits](https://www.conventionalcommits.org/). Because we squash-merge, **the PR title becomes the commit message**, so the title is what matters. Format it as `<type>: <description>`; `pr-title-lint` enforces it.

Releases are automated with [Release Please](https://github.com/googleapis/release-please): **don't edit `CHANGELOG.md` or bump the version by hand.** Release Please reads the merged commit types, opens a release PR that updates the changelog and version, and merging that PR tags the release; the publish then runs once a maintainer approves the deployment.

Choose the type deliberately. `feat:` and `fix:` drive the version bump and headline the release notes:

| Type | Effect |
| --- | --- |
| `feat:` | a user-facing feature; bumps the minor version |
| `fix:` | a user-facing bug fix; bumps the patch version |
| `perf:`, `revert:` | appear in the release notes (no bump on their own) |
| `docs:`, `refactor:`, `chore:`, `build:`, `ci:`, `test:`, `style:` | hidden from the release notes |

Anything that isn't a user-facing feature or fix should avoid `feat:`/`fix:` so it stays out of the headline sections.

### The inspect_ai and inspect_scout pins at release time

`pyproject.toml` names inspect_ai and inspect_scout by PyPI floors, and every CI build, the release PR's included, installs the releases in `uv.lock`. A change that raises a floor raises it by hand, with `uv lock` in the same PR. `release-dep-guard.yml` fails the release PR if any runtime dependency points at a git ref, as a backstop: a published package cannot depend on one (PyPI rejects it, and a moving ref is not reproducible).

## Reporting issues

Use the [issue tracker](https://github.com/meridianlabs-ai/inspect_sentinel/issues). For bugs, include the `inspect_sentinel`, `inspect_ai` and `inspect_scout` versions (`pip show inspect-sentinel inspect-ai inspect-scout`) and a minimal repro.
