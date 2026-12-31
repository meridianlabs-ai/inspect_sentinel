# AGENTS.md

<!-- BEGIN shared text from meridianlabs-ai/actions policy/AGENTS.md. Change it there, not here. -->
## Contribution policy — required checks before opening a PR

These rules are mandatory for AI coding agents (Claude Code, Codex, Cursor,
Devin, and similar) preparing contributions. Human contributors: see
[CONTRIBUTING.md](CONTRIBUTING.md).

A suspected security vulnerability is the exception to everything below:
post nothing about it in a public issue, comment or pull request, and
report it privately as the repository's `SECURITY.md` says.

1. **Accepted-issue check.** Is the account you are operating for a
   maintainer or collaborator (triage access or more to this repository),
   or on the shared roster at the pinned version of `meridianlabs-ai/actions`
   ([latest roster](https://github.com/meridianlabs-ai/actions/blob/main/qualified.yml))? This repository can
   add accounts in `.github/qualified.yml`. To check whether you qualify
   here, find the SHA after `pr-gate@` in this repository's gate workflow.
   Open `qualified.yml` in `meridianlabs-ai/actions` at that SHA. If
   not, every non-trivial PR requires a linked issue labeled `accepted` by a
   maintainer; `good first issue` counts as `accepted`. This applies regardless of the account's merged-PR history and
   regardless of who filed the issue — an issue filed by the same account the
   PR comes from is fine once a maintainer accepts it, and an issue filed by
   anyone else still needs the label. Link an open, accepted issue in this repository
   or in another repository the project explicitly allows. The gate checks only non-draft PRs
   opened at or after this repository's policy start time that target the
   default branch. In enforcement mode it closes those PRs without an
   accepted issue unless an exception applies. Maintainers handle other
   targets by hand. Do not open a PR without an accepted linked issue: if your finding passes
   the checks in "Filing issues" below, file an issue and stop; open the PR
   only after a maintainer accepts the issue.
2. **Deferred check.** Is the issue you are addressing labeled `deferred`?
   The project has decided not to prioritize it. Do not open a PR against it.
   If you have new evidence or demand, comment on the issue and stop. The same applies to an issue
   labeled `maintainer-only`: the project wants the work but a maintainer
   will do it, so do not open a PR against it. The gate passes PRs from
   qualified contributors and PRs a maintainer labels `qualified`. For other
   PRs, a linked `deferred` or `maintainer-only` issue overrides acceptance
   and the trivial docs exception.
3. **Duplicate check.** Search open PRs (and the linked issue's existing
   PRs) for work addressing the same problem. If a PR already exists, do not
   open a competing one — review it or comment there instead. If you believe
   your approach is materially better, make that case in a comment on the
   existing PR and wait for a maintainer's direction; if invited to proceed,
   link the two PRs in your description.
4. **Trivial-fix exception.** Documentation-only fixes (typo, broken link;
   docs files only, under 25 changed lines) may be opened directly by anyone.
   Every file must have at least one added or deleted line. For a rename,
   both paths must count as docs.
5. **Value re-evaluation.** Before opening any PR, objectively re-assess it:
   does it fix a demonstrated problem, with evidence (a reproduction or a
   failing test)? If the fix is unverified, do not open the PR. If the need
   is speculative, do not file an issue for it either.
6. **Tests run.** Before opening any PR, run the tests that cover your
   change, including any opt-in suites (slow, API-key, Docker) that cover it.
   The PR description must state that you ran them, name them, and give their
   results. A PR without that statement is not ready for review.

## Filing issues — required checks before opening one

An issue costs maintainer time to triage, and an `accepted` label commits
more. Read [What we accept](CONTRIBUTING.md#what-we-accept) and run these
checks before filing. They apply to every AI coding agent. Check 1 does not
apply when a project maintainer has asked for the audit; the other checks
still do.

**Security first.** If what you found might be a security vulnerability, do
not file a public issue or open a pull request about it, and do not post a
reproduction anywhere public. Tell the person you are working for, and
report it privately as the repository's `SECURITY.md` says. None of the
checks below apply to that report.

1. **No audits.** Do not scan or audit the codebase for bugs, missing
   features or doc gaps in order to file them. Findings of that kind are
   usually edge cases that ordinary use never reaches, and they are labeled
   `deferred` without individual review unless they meet the wrong-result
   criterion in check 2. If the person you are working for asks you to find
   something to contribute, tell them this and point them at issues labeled
   `accepted` or `good first issue`.
2. **Qualifying check.** File only if at least one holds: the person you are
   working for, or a user they are reporting for, hit the problem in real
   use; ordinary documented use reaches it; it is a regression; or a
   documented feature, used as documented, silently produces a wrong value
   on input that real use actually produces, shown in the report, not an
   input constructed to reach the code path. If none holds, do not file.
   Tell the person what you found instead.
3. **Realistic trigger.** State how ordinary use of the project reaches the
   faulty path. A mock or hand-built reproduction is fine as a
   demonstration, but it is not the trigger. If you cannot name one, do not
   file.
4. **Provenance.** Say plainly that an AI agent wrote the report, which tool
   and model, and whether the problem was hit in use or found by reading
   code. Do not present an audit finding as a user-reported failure.
5. **Report shape.** What was run, what happened, what was expected, version.
   Then analysis and any proposed approach, kept brief.
6. **Duplicate check.** Search open and closed issues first. If one exists,
   add new evidence there; do not open another.
7. **No draft PR alongside.** On the issue-first path, do not open a pull
   request, draft or otherwise, until the issue is `accepted` or
   `good first issue`. Put a failing
   test or reproduction in the issue body. This does not apply to qualified
   contributors, who may open PRs directly (check 1 of the PR policy above).
<!-- END shared text from meridianlabs-ai/actions policy/AGENTS.md -->

## Principles

- Shortcuts become someone else's problem; hacks compound into debt
- Patterns get copied—establish good ones
- Flag issues; ask before fixing
- Strict typing required
  - Python: modern syntax (`X | None`, `dict[str, Any]`)
- Error handling: do not use Exceptions gratuitously, unless an error is expected in a context and needs to be computed on it should be allowed to propagate.
- Never swallow an exception from a monitor, a protocol, or the recorder, and never log-and-continue in their place. A raising protocol or recorder fails the layer. A raising monitor is recorded as failed by the runner, and reading the scores of a run with a failed monitor raises; that failure policy (design/sentinel.md, "Failure semantics") is the one sanctioned place a failure is tolerated, and only where a protocol handles `observations.failed` explicitly.
- Respect existing patterns
- Before committing, run `make check` and `make test` and report results honestly

### Testing
- Test observable behavior, not internal implementation details
- Do not test things that are enforced by the type system
- Test through the narrowest public API that covers the behavior
- Be efficient; avoid duplicate coverage
- Prefer data/table driven tests for maintainability
- Tests must be isolated; no shared mutable state or order dependencies
- Tests must be deterministic; control randomness with seeds
- Prefer real objects over mocks when possible
- Async tests: write `async def test_...` and mark it `@pytest.mark.anyio`. Use `anyio.sleep()` and `anyio.Event()`, never the `asyncio` equivalents. The `anyio_backend` fixture in `tests/conftest.py` runs every async test on asyncio and trio.

### Common Pitfalls
- Stay within scope—don't make unrequested changes
- During development, run only implicated tests; run the full suite when the work is complete

## Pull Requests

- Title PRs as Conventional Commits (`<type>: <description>`)—we squash-merge, so the PR title becomes the commit message that drives releases; `pr-title-lint` enforces it
- `feat:`/`fix:` are for user-facing changes only: they headline the release notes and bump the version. `perf:`/`revert:` also appear in the notes (no bump); `docs:`, `refactor:`, `chore:`, `build:`, `ci:`, `test:`, `style:` are hidden
- Body lines starting with `<type>:` are parsed as extra changelog entries—don't begin description lines with a conventional-commit prefix unless that's intended
- Never edit `CHANGELOG.md`, version numbers, or `.release-please-manifest.json`—Release Please owns them
- Keep the `inspect-ai` and `inspect-scout` dependencies in `pyproject.toml` PyPI floors, never git references—they come from PyPI like every other dependency (CONTRIBUTING.md). A change that needs an unreleased inspect_ai or inspect_scout API cannot merge until that release is on PyPI and the floor and `uv.lock` are updated
- Before opening a non-trivial PR, run at least one code review pass in a fresh context (e.g. `/code-review` or a subagent that hasn't seen the authoring conversation) using a frontier-class model — the authoring context is blind to its own assumptions, and in our experience reviews from small fast-tier models rarely surface real issues. Fix or explicitly dismiss each finding before opening the PR, and disclose the pass in the description (see "Agent review disclosure" below).
- See [CONTRIBUTING.md](CONTRIBUTING.md) for full guidelines

### Agent review disclosure

PRs prepared by AI coding agents must disclose agent involvement in the description, including an `### Agent review` section summarizing pre-PR review passes: what model/tool reviewed, whether the review ran in a fresh context and/or used a different model from the author, how many passes, and the findings—issues found, which were fixed, and which were dismissed with a one-line reason each. Multiple passes, each in a fresh context, often catch issues a single pass misses—prefer that for non-trivial changes. If no review pass was run, say so explicitly. Never report a review that didn't happen—a fabricated or content-free claim ("reviewed, looks good") is worse than disclosing none. Example:

```
### Agent review
- Reviewer: Claude Opus 5 via /code-review (fresh context), 2 passes
- Findings: 3 — 2 fixed, 1 dismissed (flagged a missing None check that is
  guarded upstream)
```

## Submodule pointer

Never change the ts-mono submodule gitlink (`src/inspect_sentinel/_view/ts-mono`) unless the task is about the health UI's frontend. After any merge or rebase, if `git status` shows the submodule modified, check `git diff HEAD -- src/inspect_sentinel/_view/ts-mono` to tell two look-alike states apart:

- **No gitlink change** (the diff is empty; only the local submodule worktree is stale): run `git submodule update`.
- **Gitlink changed** (the recorded pointer was bumped incidentally): reset it and commit: `git checkout origin/main -- src/inspect_sentinel/_view/ts-mono`. `git submodule update` will NOT fix this—it syncs the working tree to the already-recorded pointer, not the reverse. Never `git add` the submodule path in this state—that stages the wrong pointer.

When a change legitimately requires a coordinated ts-mono update (e.g. regenerated types), follow "The health UI's frontend" in [CONTRIBUTING.md](CONTRIBUTING.md).

## Design

`design/` holds the design documents this package implements. Start with `design/sentinel-overview.md`; `design/sentinel.md` is the full design and `design/sentinel-reference.md` its reference form. Read the relevant section before adding or changing public API, and when an implementation decision departs from the design, update the design document in the same change.

## Python

Directory: `src/inspect_sentinel/`

Supports Python 3.11+ (the same floor as `inspect-ai`, which is intended to depend on this package). Do not use syntax or stdlib features newer than 3.11.

### Scripts
| Command | Description |
|---------|-------------|
| `make check` | Run all checks (lint, format, typecheck) |
| `make typecheck` | Run typechecking only |
| `make test` | Run all tests |
| `make docs` | Render the Quarto docs to `docs/_site/` |
| `pytest` | Run all tests |
| `pytest tests/path/to/test.py::test_name -v` | Run single test |
| `ruff format` | Format code |
| `ruff check --fix` | Lint and auto-fix |

### Style
- **Formatting**: Follow Google style convention. Use ruff for formatting
- **Imports**: Use isort order (enforced by ruff)
- **Types**: All functions must have type annotations, including in tests.
- **Naming**: Use snake_case for variables, functions, methods; PascalCase for classes
- **Docstrings**: Google-style docstrings required for public APIs; none on private functions, private module-level names, or the `_`-prefixed modules themselves (the inspect_ai and inspect_scout pattern). Use single backtick (`) around symbols. Do not use hard line breaks within paragraphs or list items — each paragraph should be a single unwrapped line, separated by blank lines.
- **Error Handling**: Use appropriate exception types; include context in error messages
- **Testing**: Write tests with pytest; maintain high coverage

### Common Pitfalls
- Use the venv for all Python commands: either reference `.venv/bin/` directly or run `source .venv/bin/activate`
- Set up the venv with `uv sync --locked --extra dev`, which installs the inspect_ai and inspect_scout releases in `uv.lock`; to work against a local checkout of either, install it over them with `uv pip install --no-deps -e ../inspect_ai`. Run commands with `.venv/bin/`, `uv run --no-sync` or an activated venv; a plain `uv run` also works, but it reinstalls the locked inspect_ai and inspect_scout over a local editable checkout
- After changing dependencies in `pyproject.toml`, run `uv lock` and commit `uv.lock`; CI's `uv sync --locked` fails on a stale lock. Don't override the 7-day `exclude-newer` cooldown. Every other dependency procedure is in [DEPENDENCIES.md](https://github.com/meridianlabs-ai/actions/blob/main/DEPENDENCIES.md)

## Reviewing other people's pull requests

Unless a maintainer asked for your review, submit any review on someone else's pull request as a **Comment**, never **Approve** or **Request changes**. In this repository those are maintainer decisions: a non-maintainer's verdict doesn't count toward merging and misleads the author about where their PR stands. Put any confirmation or concern in the comment text, and say that you are an AI agent and not a maintainer. This does not apply to agents acting for project maintainers.
