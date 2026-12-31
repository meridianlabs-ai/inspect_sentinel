# pyproject.toml holds back releases younger than seven days, six hours for a
# list of model provider SDKs, and not at all for Inspect packages. Dependabot
# applies the seven days to its uv.lock bumps and leaves that list to uv. Every
# CI job installs the versions in uv.lock, all from PyPI. The build toolchain
# comes from a hashed requirements file, and the LiteLLM guardrail's
# environments take a pinned LiteLLM with no cooldown. Every install goes
# through the shared action. Testing against the newest releases happens in
# meridianlabs-ai/canaries, outside this repository.

import pathlib
import re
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
# no steps here. No workflow grants it to all its jobs, which would hide a
# publisher from this check.
def test_publish_jobs_only_upload_the_shared_build() -> None:
    for path in workflows():
        permissions = yaml.safe_load(path.read_text()).get("permissions")
        assert not grants_id_token(permissions), f"{path.name}: grant it per job"
    publishers = [
        (f"{path.name}:{name}", job)
        for path in workflows()
        for name, job in yaml.safe_load(path.read_text())["jobs"].items()
        if grants_id_token(job.get("permissions")) and "uses" not in job
    ]
    assert [where for where, _ in publishers] == ["release.yaml:publish"]
    for where, job in publishers:
        assert job["permissions"] == {"id-token": "write"}, where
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


def grants_id_token(permissions: dict[str, str] | str | None) -> bool:
    if isinstance(permissions, dict):
        return permissions.get("id-token") == "write"
    return permissions == "write-all"


# Packages are built and published only in the run that created the release,
# and only when the shared Release Please workflow reports a release it checked.
# No workflow publishes on a release event, which starts for any release. The
# build and the docs take the release's tag; without it, they use the run's
# commit, unchecked. The three shared workflows work together, so they share a
# pin.
def test_publish_runs_only_for_a_checked_release() -> None:
    for path in workflows():
        config = yaml.safe_load(path.read_text())
        # PyYAML reads the `on` key as True.
        triggers = config.get(True, config.get("on"))
        assert "release" not in (triggers or {}), path.name
    jobs = yaml.safe_load((WORKFLOWS / "release.yaml").read_text())["jobs"]
    shared = {
        "release-please": "release-please-python.yml",
        "build": "build-python-dist.yml",
        "docs": "publish-docs.yml",
    }
    pins: set[str] = set()
    for name, workflow in shared.items():
        called, pin = jobs[name]["uses"].split("@")
        assert called == f"{SHARED_ACTIONS}.github/workflows/{workflow}"
        pins.add(pin)
    assert len(pins) == 1, pins
    outputs = "needs.release-please.outputs"
    for name in ("build", "docs"):
        assert jobs[name]["with"]["tag"] == "${{ " + outputs + ".tag_name }}", name
    gate = "${{ " + f"{outputs}.release_created && {outputs}.tag_name != ''" + " }}"
    for name in jobs.keys() - {"release-please"}:
        needs = jobs[name]["needs"]
        assert "release-please" in ([needs] if isinstance(needs, str) else needs), name
        assert jobs[name]["if"] == gate, name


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
