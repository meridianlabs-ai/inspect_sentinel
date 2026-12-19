# pyproject.toml holds back releases younger than seven days, six hours for a
# list of model provider SDKs, and not at all for Inspect packages. Dependabot
# applies the seven days to its uv.lock bumps and leaves that list to uv. Every
# CI job installs the versions in uv.lock, all from PyPI. The build toolchain
# comes from a hashed requirements file, and the LiteLLM guardrail's
# environments take a pinned LiteLLM with no cooldown. Every install goes
# through the shared action. Testing against the newest releases happens in
# meridianlabs-ai/canaries, outside this repository.

import os
import pathlib
import re
import shutil
import subprocess
import tomllib
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
import yaml

REPO = pathlib.Path(__file__).parents[1]
GITHUB = REPO / ".github"
WORKFLOWS = GITHUB / "workflows"
SHARED_ACTIONS = "meridianlabs-ai/actions/"
SHARED_INSTALL = SHARED_ACTIONS + "install-python-dependencies@"
MATRIX_PYTHON = "${{ matrix.python-version }}"
LOCKED_JOBS = {
    "py-ruff": {"versions": "locked", "python-version": "3.13", "extras": "dev"},
    "py-pyright": {
        "versions": "locked",
        "python-version": MATRIX_PYTHON,
        "extras": "dev",
    },
    "py-test": {"versions": "locked", "python-version": MATRIX_PYTHON, "extras": "dev"},
    "litellm-guardrail": {
        "versions": "locked",
        "python-version": MATRIX_PYTHON,
        "extras": "dev",
        "actions-cache": "none",
    },
    "py-build": {
        "versions": "locked",
        "python-version": MATRIX_PYTHON,
        "project-install": "skip",
        "actions-cache": "none",
        "also-install-without-deps": "${{ steps.build.outputs.wheel }}",
    },
}
BUILD_REQUIREMENTS = "scripts/build-dist/requirements.txt"
SHARED_BUILD = SHARED_ACTIONS + ".github/workflows/build-python-dist.yml@"
SHARED_RELEASE_PLEASE = SHARED_ACTIONS + ".github/workflows/release-please-python.yml@"
PUBLISH_STEPS = ("actions/download-artifact@", "pypa/gh-action-pypi-publish@")
DOWNLOAD_INPUTS = {
    "artifact-ids": "${{ needs.build.outputs.artifact-id }}",
    "path": "dist/",
}
# Provider SDKs get a short cooldown, Inspect packages none (tomllib reads
# `false` as False).
EXEMPT_COOLDOWNS: list[str | bool] = ["6 hours", False]


def pyproject() -> dict[str, Any]:
    return tomllib.loads((REPO / "pyproject.toml").read_text())


def uv_config() -> dict[str, Any]:
    config: dict[str, Any] = pyproject()["tool"]["uv"]
    return config


def normalize(package: str) -> str:
    return re.sub(r"[-_.]+", "-", package).lower()


def direct_dependencies() -> set[str]:
    project = pyproject()["project"]
    requirements = [
        *project["dependencies"],
        *(r for extra in project["optional-dependencies"].values() for r in extra),
    ]
    return {
        normalize(re.split(r"[^A-Za-z0-9._-]", requirement, maxsplit=1)[0])
        for requirement in requirements
    }


def cooldown_days(exclude_newer: str) -> int:
    days = re.fullmatch(r"(\d+) days", exclude_newer)
    assert days, exclude_newer
    return int(days[1])


def dependabot_uv() -> dict[str, Any]:
    config = yaml.safe_load((GITHUB / "dependabot.yml").read_text())
    root = [
        u
        for u in config["updates"]
        if u["package-ecosystem"] == "uv" and u["directory"] == "/"
    ]
    assert len(root) == 1, "expected one uv entry for directory / in dependabot.yml"
    entry: dict[str, Any] = root[0]
    return entry


def workflows() -> list[pathlib.Path]:
    return sorted([*WORKFLOWS.glob("*.yml"), *WORKFLOWS.glob("*.yaml")])


def local_actions() -> list[pathlib.Path]:
    return sorted((GITHUB / "actions").glob("*/action.y*ml"))


def run_lines(job: dict[str, Any]) -> list[str]:
    # Joins backslash continuations so a command's flags stay on one line.
    return [
        line.strip()
        for step in job.get("steps", [])
        for line in step.get("run", "").replace("\\\n", " ").splitlines()
        if line.strip()
    ]


def all_steps() -> list[tuple[str, dict[str, Any]]]:
    return [
        *(
            (f"{path.name}:{name}", step)
            for path in workflows()
            for name, job in yaml.safe_load(path.read_text())["jobs"].items()
            for step in job.get("steps", [])
        ),
        *(
            (path.parent.name, step)
            for path in local_actions()
            for step in yaml.safe_load(path.read_text())["runs"].get("steps", [])
        ),
    ]


def workflow_run_lines() -> list[tuple[str, str]]:
    return [
        *(
            (f"{path.name}:{name}", line)
            for path in workflows()
            for name, job in yaml.safe_load(path.read_text())["jobs"].items()
            for line in run_lines(job)
        ),
        *(
            (path.parent.name, line)
            for path in local_actions()
            for line in run_lines(yaml.safe_load(path.read_text())["runs"])
        ),
    ]


def verify_exclude_newer_package(
    config: dict[str, Any], direct: set[str], now: datetime
) -> None:
    # Each entry is "6 hours", false or a dated entry younger than the cooldown.
    max_age = timedelta(days=cooldown_days(config["exclude-newer"]))
    for package, cooldown in config["exclude-newer-package"].items():
        assert normalize(package) in direct, f"{package} is not a direct dependency"
        if cooldown not in EXEMPT_COOLDOWNS:
            age = now - datetime.fromisoformat(cooldown)
            assert timedelta(0) <= age < max_age, (
                f'dated entry {package} = "{cooldown}" is in the future or stale'
            )


def verify_dependabot_cooldown(
    config: dict[str, Any], dependabot: dict[str, Any]
) -> None:
    cooldown = dependabot["cooldown"]
    assert cooldown["default-days"] == cooldown_days(config["exclude-newer"])
    # The ignore list holds only the temporary typeshed exception (stub releases
    # that fail pyright here). Restore `assert "ignore" not in dependabot`
    # when that ignore is removed, once pyright handles typeshed's FloatInt.

    # Dependabot's cooldown counts whole days, so it leaves the "6 hours" and
    # false entries to uv. Dated entries are locked by hand.
    exempt = sorted(
        package
        for package, cooldown in config["exclude-newer-package"].items()
        if cooldown in EXEMPT_COOLDOWNS
    )
    assert sorted(cooldown["exclude"]) == exempt
    # The exempt packages have their own group, listed before the catch-all.
    groups = dependabot["groups"]
    assert list(groups) == ["six-hour-cooldown", "python-packages"]
    assert sorted(groups["six-hour-cooldown"]["patterns"]) == exempt
    assert groups["python-packages"]["patterns"] == ["*"]


def test_exclude_newer_package_entries() -> None:
    verify_exclude_newer_package(uv_config(), direct_dependencies(), datetime.now(UTC))


def test_dependabot_cooldown_matches_pyproject() -> None:
    verify_dependabot_cooldown(uv_config(), dependabot_uv())


def test_fresh_dated_entry_passes() -> None:
    config = uv_config()
    now = datetime.now(UTC)
    config["exclude-newer-package"]["jinja2"] = (now - timedelta(days=6)).isoformat()
    verify_exclude_newer_package(config, direct_dependencies(), now)
    verify_dependabot_cooldown(config, dependabot_uv())


@pytest.mark.parametrize(
    "package,cooldown,error",
    [
        ("certifi", "6 hours", "not a direct dependency"),
        ("certifi", False, "not a direct dependency"),
        ("jinja2", timedelta(days=-7), "dated entry"),
        ("jinja2", timedelta(days=1), "dated entry"),
    ],
)
def test_bad_exclude_newer_package_entry_is_caught(
    package: str, cooldown: str | bool | timedelta, error: str
) -> None:
    config = uv_config()
    now = datetime.now(UTC)
    config["exclude-newer-package"][package] = (
        (now + cooldown).isoformat() if isinstance(cooldown, timedelta) else cooldown
    )
    with pytest.raises(AssertionError, match=error):
        verify_exclude_newer_package(config, direct_dependencies(), now)


def test_other_cooldown_value_is_caught() -> None:
    config = uv_config()
    config["exclude-newer-package"]["jinja2"] = "1 day"
    with pytest.raises(ValueError):
        verify_exclude_newer_package(config, direct_dependencies(), datetime.now(UTC))


def test_uv_comes_from_the_shared_setup_uv() -> None:
    # meridianlabs-ai/actions/setup-uv holds the uv pin. One commit for every
    # shared action means one uv.
    uses = [(where, step["uses"]) for where, step in all_steps() if "uses" in step]
    assert [u for u in uses if u[1].startswith("astral-sh/setup-uv@")] == []
    refs = {
        ref.split("@")[1].split()[0]
        for _, ref in uses
        if ref.startswith(
            (
                SHARED_ACTIONS + "setup-uv@",
                SHARED_INSTALL,
            )
        )
    }
    assert len(refs) == 1, refs
    assert re.fullmatch(r"[0-9a-f]{40}", refs.pop())


@pytest.mark.parametrize("name,inputs", LOCKED_JOBS.items())
def test_locked_jobs_install_from_the_lockfile(
    name: str, inputs: dict[str, str]
) -> None:
    job = yaml.safe_load((WORKFLOWS / "build.yaml").read_text())["jobs"][name]
    installs = [
        step.get("with", {})
        for step in job["steps"]
        if step.get("uses", "").startswith(SHARED_INSTALL)
        and step["with"]["versions"] == "locked"
    ]
    assert installs == [inputs]
    assert not [line for line in run_lines(job) if line.startswith("uv sync")]


# A bare `uv run` or `uv sync` re-resolves an out-of-date uv.lock and installs
# the result. `uv run --no-project` ignores the project and uv.lock. `--with`
# installs unlocked packages whatever the other flags.
def test_uv_never_relocks() -> None:
    unlocked = [
        (where, line)
        for where, line in workflow_run_lines()
        if re.search(r"\buv (run|sync)\b", line)
        and (
            "--with" in line
            or not {"--locked", "--no-sync", "--no-project"} & set(line.split())
        )
    ]
    assert unlocked == []


# Each fetches a build backend or packages outside the shared install action.
@pytest.mark.parametrize("command", [r"\buv build\b", r"\buv pip\b"])
def test_no_install_bypasses_the_shared_action(command: str) -> None:
    assert [
        (w, line) for w, line in workflow_run_lines() if re.search(command, line)
    ] == []


# The build toolchain comes from the hashed file, as wheels, and the build
# resolves nothing more. The release build runs in the shared workflow, which
# does the same.
def test_builds_use_the_hashed_toolchain_without_isolation() -> None:
    hashed = [
        step["with"]
        for _, step in all_steps()
        if step.get("with", {}).get("versions") == "hashed-requirements"
    ]
    assert len(hashed) == 1
    for inputs in hashed:
        assert inputs["requirements-file"] == BUILD_REQUIREMENTS
        assert inputs["package-format"] == "wheels-only"
    builds = [line for _, line in workflow_run_lines() if " -m build" in line]
    assert len(builds) == 2
    assert [line for line in builds if "--no-isolation" not in line.split()] == []


# A job with `id-token: write` only downloads the shared build's dist and
# publishes it. A job that calls a shared workflow, such as a docs deploy, has
# no steps here.
def test_publish_jobs_only_upload_the_shared_build() -> None:
    publishers = [
        (f"{path.name}:{name}", job)
        for path in workflows()
        for name, job in yaml.safe_load(path.read_text())["jobs"].items()
        if isinstance(job.get("permissions"), dict)
        and job["permissions"].get("id-token") == "write"
        and "uses" not in job
    ]
    assert publishers, "no job holds id-token: write"
    for where, job in publishers:
        uses = [step.get("uses", "") for step in job["steps"]]
        assert len(uses) == len(PUBLISH_STEPS), where
        for action, prefix in zip(uses, PUBLISH_STEPS, strict=True):
            assert action.startswith(prefix), where
        needs = job.get("needs", [])
        assert "build" in ([needs] if isinstance(needs, str) else needs), where
        assert job["steps"][0].get("with") == DOWNLOAD_INPUTS, where
    build = yaml.safe_load((WORKFLOWS / "release.yaml").read_text())["jobs"]["build"]
    assert build["uses"].startswith(SHARED_BUILD), build["uses"]
    assert re.fullmatch(r"[0-9a-f]{40}", build["uses"].split("@")[1].split()[0])


# Packages are built and published only in the run that created the release,
# and only when the shared Release Please workflow reports a release it checked.
# No workflow publishes on a release event, which starts for any release.
def test_publish_runs_only_for_a_checked_release() -> None:
    gate = "${{ needs.release-please.outputs.release_created }}"
    for path in workflows():
        config = yaml.safe_load(path.read_text())
        # PyYAML reads the `on` key as True.
        triggers = config.get(True, config.get("on"))
        assert "release" not in (triggers or {}), path.name
    jobs = yaml.safe_load((WORKFLOWS / "release.yaml").read_text())["jobs"]
    assert jobs["release-please"]["uses"].startswith(SHARED_RELEASE_PLEASE)
    gated = (
        "release-commit",
        "notify-approval",
        "build",
        "publish",
        "docs",
        "announce",
    )
    for name in gated:
        assert "release-please" in job_needs(jobs[name]), name
        assert jobs[name]["if"] == gate, name
    # The build checks out the run's commit, so it waits for the check that the
    # release tag is that commit.
    assert "release-commit" in job_needs(jobs["build"])
    check = jobs["release-commit"]["steps"][0]["env"]
    assert check["TAG"] == "${{ needs.release-please.outputs.tag_name }}"
    assert check["RUN_SHA"] == "${{ github.sha }}"
    # The approval ping is a job of its own that nothing waits on, so a failed
    # Slack post cannot skip the publish.
    assert jobs["release-please"]["with"]["approval-ping"] is False
    assert [n for n, job in jobs.items() if "notify-approval" in job_needs(job)] == []


def job_needs(job: dict[str, Any]) -> list[str]:
    needs = job.get("needs", [])
    return [needs] if isinstance(needs, str) else needs


TAGGED = "b09f3276a3dbb7e1d2cc4700f56a512cb639a534"
OTHER = "d3a46c6bbafb50f12cffc6fb6974f5f9b24f76e4"


# The release-commit step, run with bash -e as Actions runs it, with a stand-in
# for the gh lookup of the tag's commit: only a successful lookup of the run's
# own commit lets the build go ahead.
@pytest.mark.skipif(
    shutil.which("bash") is None or not os.access("/bin/sh", os.X_OK),
    reason="runs the step with bash and a /bin/sh stand-in for gh",
)
@pytest.mark.parametrize(
    "lookup_sha,lookup_exit,passes",
    [
        (TAGGED, 0, True),
        (OTHER, 0, False),
        (TAGGED, 1, False),
    ],
)
def test_release_commit_step(
    tmp_path: pathlib.Path, lookup_sha: str, lookup_exit: int, passes: bool
) -> None:
    job = yaml.safe_load((WORKFLOWS / "release.yaml").read_text())["jobs"]
    script = job["release-commit"]["steps"][0]["run"]
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    gh = bin_dir / "gh"
    gh.write_text(
        '#!/bin/sh\nprintf \'%s\\n\' "$*" > "$GH_ARGS"\n'
        'printf \'%s\\n\' "$LOOKUP_SHA"\nexit "$LOOKUP_EXIT"\n'
    )
    gh.chmod(0o755)
    args = tmp_path / "gh-args"
    env = {
        "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
        "GH_ARGS": str(args),
        "LOOKUP_SHA": lookup_sha,
        "LOOKUP_EXIT": str(lookup_exit),
        "REPO": "owner/repo",
        "TAG": "1.2.3",
        "RUN_SHA": TAGGED,
    }
    result = subprocess.run(
        ["bash", "-e", "-c", script],
        env=env,
        capture_output=True,
        text=True,
    )
    assert (result.returncode == 0) is passes, result.stdout
    assert args.read_text().split()[:2] == [
        "api",
        "repos/owner/repo/commits/refs/tags/1.2.3",
    ]


# pip installs skip uv.lock, so they may only add local packages without their
# dependencies, or install a hashed lock (`-r` or `uv pip sync`).
def test_pip_installs_are_dependency_free_or_hashed() -> None:
    unlocked = [
        (where, line)
        for where, line in workflow_run_lines()
        if (re.search(r"\bpip3? install\b", line) and "--no-deps" not in line.split())
        or (
            re.search(r"\bpip sync\b|\bpip3? install\b.* -r\b", line)
            and "--require-hashes" not in line.split()
        )
    ]
    assert unlocked == []


def test_no_workflow_opts_out_of_the_cooldown() -> None:
    floating = [
        (where, line)
        for where, line in workflow_run_lines()
        if re.search(r"--exclude-newer(=|\s+)false", line)
    ]
    assert floating == []
