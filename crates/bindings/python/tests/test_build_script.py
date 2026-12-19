"""build.rs names the commit a build comes from: from GRAFEO_BUILD_COMMIT first, then from git.

The release wheels for Linux are built in a container that passes the commit in the environment, so
the script is compiled with rustc and run here as cargo would run it.
"""

import os
import shutil
import subprocess
from pathlib import Path

import pytest

CRATE = Path(__file__).resolve().parent.parent
COMMIT = "0123456789abcdef0123456789abcdef01234567"


@pytest.fixture(scope="module")
def build_script(tmp_path_factory):
    if shutil.which("rustc") is None:
        pytest.skip("needs rustc to compile build.rs")
    binary = tmp_path_factory.mktemp("build-script") / "build_script"
    subprocess.run(
        ["rustc", "--edition", "2024", "build.rs", "-o", str(binary)],
        cwd=CRATE,
        check=True,
    )
    return binary


def run(build_script, manifest_dir, commit=None):
    env = {key: value for key, value in os.environ.items() if key != "GRAFEO_BUILD_COMMIT"}
    env["CARGO_MANIFEST_DIR"] = str(manifest_dir)
    if manifest_dir != CRATE:
        # A temporary directory stays outside any checkout, wherever the temporary folder is.
        env["GIT_CEILING_DIRECTORIES"] = str(Path(manifest_dir).parent)
    if commit is not None:
        env["GRAFEO_BUILD_COMMIT"] = commit
    return subprocess.run(
        [str(build_script)], cwd=manifest_dir, env=env, capture_output=True, text=True
    )


def rustc_env(output):
    prefix = "cargo:rustc-env="
    return dict(
        line[len(prefix) :].split("=", 1)
        for line in output.stdout.splitlines()
        if line.startswith(prefix)
    )


def test_a_named_commit_is_the_build_commit_without_git(build_script, tmp_path):
    output = run(build_script, tmp_path, COMMIT)
    assert output.returncode == 0, output.stderr
    assert rustc_env(output) == {"GRAFEO_BUILD_COMMIT": COMMIT, "GRAFEO_BUILD_DIRTY": "false"}
    assert "cargo:rerun-if-env-changed=GRAFEO_BUILD_COMMIT" in output.stdout.splitlines()


@pytest.mark.parametrize(
    "commit",
    [
        "0123456",
        COMMIT.upper(),
        COMMIT[:-1] + "g",
        COMMIT + "0",
        COMMIT + "\n",
        COMMIT + "\ncargo:rustc-env=GRAFEO_BUILD_DIRTY=true",
    ],
)
def test_a_named_commit_that_is_not_a_full_hash_fails_the_build(build_script, tmp_path, commit):
    output = run(build_script, tmp_path, commit)
    assert output.returncode != 0
    assert "GRAFEO_BUILD_COMMIT must be a full lowercase commit hash" in output.stderr
    assert rustc_env(output) == {}


@pytest.mark.parametrize("commit", [None, ""])
def test_outside_a_checkout_without_a_named_commit_there_is_none(build_script, tmp_path, commit):
    output = run(build_script, tmp_path, commit)
    assert output.returncode == 0, output.stderr
    assert rustc_env(output) == {}


def test_in_a_checkout_without_a_named_commit_git_names_it(build_script):
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=CRATE, capture_output=True, text=True)
    if head.returncode != 0:
        pytest.skip("the sources are not a git checkout")
    output = run(build_script, CRATE)
    assert output.returncode == 0, output.stderr
    found = rustc_env(output)
    assert found["GRAFEO_BUILD_COMMIT"] == head.stdout.strip()
    assert found["GRAFEO_BUILD_DIRTY"] in ("true", "false")
