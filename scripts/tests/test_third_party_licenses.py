"""Tests for scripts/third_party_licenses.py and for the packages that ship its list.

The crates are made up: `cargo` is a stub, so no test needs a registry or the network. CI runs
the real check in the Policy job.

Run: uv run --with pytest python -m pytest scripts/tests/test_third_party_licenses.py
"""

from __future__ import annotations

import json
import re
import sys
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import third_party_licenses as licenses  # noqa: E402

LIST = "LICENSE-THIRD-PARTY"
MIT = "MIT License\n\nCopyright (c) {}\n\nPermission is hereby granted."


class Repository:
    """A repository of its own whose packages contain the crates added to it."""

    def __init__(self, root: Path):
        self.root = root
        self.crates: list[dict] = []
        self.left_out: set[str] = set()
        (root / "crates" / "bindings" / "python").mkdir(parents=True)
        (root / "extra").mkdir()
        self.toolchain("1.100.0")
        (root / "extra" / "std.txt").write_text("Rust 1.100.0\n\nThe text of Rust.\n")

    def toolchain(self, version: str):
        (self.root / "rust-toolchain.toml").write_text(
            f'[toolchain]\nchannel = "{version}"\n'
        )

    def crate(self, name: str, files: dict[str, str], license="MIT", version="1.0.0"):
        folder = self.root / "registry" / f"{name}-{version}"
        for path, text in files.items():
            (folder / path).parent.mkdir(parents=True, exist_ok=True)
            (folder / path).write_text(text, encoding="utf-8")
        self.crates.append(
            {
                "name": name,
                "version": version,
                "license": license,
                "source": "registry+https://github.com/rust-lang/crates.io-index",
                "manifest_path": str(folder / "Cargo.toml"),
            }
        )

    def cargo(self, command: str, *args: str) -> str:
        assert "--locked" in args, "a check must not change Cargo.lock"
        if command == "metadata":
            unused = {"name": "unused", "version": "1.0.0", "license": "MIT"}
            unused |= {"source": "registry+x", "manifest_path": "nowhere/Cargo.toml"}
            own = {"name": "grafeo-c", "version": "0.6.5", "license": "Apache-2.0"}
            own |= {"source": None, "manifest_path": "nowhere/Cargo.toml"}
            listed = [c for c in self.crates if c["name"] not in self.left_out]
            return json.dumps({"packages": [*listed, unused, own]})
        lines = [f"{crate['name']} v{crate['version']}" for crate in self.crates]
        return "\n".join(
            ["grafeo-c v0.6.5 (/repository/crates/bindings/c)", *lines, ""]
        )

    def tracked(self) -> bytes:
        return (self.root / LIST).read_bytes()


@pytest.fixture
def repository(tmp_path, monkeypatch) -> Repository:
    made = Repository(tmp_path)
    monkeypatch.setattr(licenses, "ROOT", tmp_path)
    monkeypatch.setattr(licenses, "EXTRA", tmp_path / "extra")
    monkeypatch.setattr(licenses, "STANDARD_LIBRARY", tmp_path / "extra" / "std.txt")
    monkeypatch.setattr(licenses, "cargo", made.cargo)
    made.crate("alix", {"LICENSE": MIT.format("Alix")})
    made.crate("gus", {"LICENSE-MIT": MIT.format("Gus")})
    return made


def test_the_list_holds_the_text_of_every_crate_and_of_rust(repository):
    assert licenses.main(["write"]) == 0
    made = licenses.texts_by_crate(repository.tracked().decode())
    assert made == {
        "The Rust standard library": {"The text of Rust."},
        "alix": {MIT.format("Alix")},
        "gus": {MIT.format("Gus")},
    }
    assert licenses.main(["check"]) == 0


def test_a_crate_without_a_text_fails_and_is_named(repository, capsys):
    repository.crate("mia", {"src/lib.rs": "", "README.md": "MIT"}, license="MIT")
    assert licenses.main(["write"]) == 1
    assert "published without a licence text: mia (MIT)" in capsys.readouterr().out
    assert not (repository.root / LIST).exists()


@pytest.mark.parametrize("command", ["write", "check"])
def test_a_shipped_crate_whose_source_is_not_found_fails(repository, capsys, command):
    assert licenses.main(["write"]) == 0
    repository.crate("mia", {"LICENSE": MIT.format("Mia")}, version="2.1.0")
    repository.left_out = {"mia"}
    assert licenses.main([command]) == 1
    out = capsys.readouterr().out
    assert "cargo metadata does not list mia 2.1.0" in out
    assert "alix" not in out


def test_an_empty_licence_file_is_no_text(repository, capsys):
    repository.crate("mia", {"LICENSE": "\n \n"})
    assert licenses.main(["write"]) == 1
    assert "mia (MIT)" in capsys.readouterr().out


def test_a_text_kept_here_stands_in_for_a_missing_one(repository, monkeypatch):
    repository.crate("mia", {"src/lib.rs": ""})
    monkeypatch.setitem(licenses.WITHOUT_TEXT, "mia", "mia.txt")
    (repository.root / "extra" / "mia.txt").write_text(MIT.format("Mia"))
    assert licenses.main(["write"]) == 0
    assert licenses.texts_by_crate(repository.tracked().decode())["mia"] == {
        MIT.format("Mia")
    }


def test_a_notice_file_is_taken_along(repository):
    files = {"LICENSE.txt": "Apache License", "NOTICE.txt": "Made by Vincent."}
    repository.crate("vincent", files, license="Apache-2.0")
    files = {"LICENSE-MIT": MIT.format("Jules"), "NOTICE": "Made by Jules."}
    repository.crate("jules", files, license="MIT OR Apache-2.0")
    assert licenses.main(["write"]) == 0
    made = licenses.texts_by_crate(repository.tracked().decode())
    assert made["vincent"] == {"Apache License", "Made by Vincent."}
    assert made["jules"] == {MIT.format("Jules"), "Made by Jules."}


@pytest.mark.parametrize("expression", ["MIT OR Apache-2.0", "MIT/Apache-2.0"])
def test_of_a_choice_with_mit_only_the_mit_text_is_given(repository, expression):
    files = {"LICENSE-MIT": MIT.format("Mia"), "LICENSE-APACHE": "Apache License"}
    repository.crate("mia", files, license=expression)
    assert licenses.main(["write"]) == 0
    made = licenses.texts_by_crate(repository.tracked().decode())
    assert made["mia"] == {MIT.format("Mia")}


def test_licences_that_all_apply_are_all_given(repository):
    files = {"LICENSE-MIT": MIT.format("Mia"), "LICENSE-APACHE": "Apache License"}
    files["LICENSE-UNICODE"] = "Unicode License"
    repository.crate("mia", files, license="(MIT OR Apache-2.0) AND Unicode-3.0")
    assert licenses.main(["write"]) == 0
    made = licenses.texts_by_crate(repository.tracked().decode())
    assert made["mia"] == set(files.values())


def test_the_texts_of_copied_code_in_a_folder_are_found(repository):
    files = {"LICENSE": MIT.format("Mia"), "src/vendored/LICENSE": MIT.format("Butch")}
    files["tests/data/LICENSE"] = "of a test, not in any binary"
    repository.crate("mia", files)
    assert licenses.main(["write"]) == 0
    made = licenses.texts_by_crate(repository.tracked().decode())
    assert made["mia"] == {MIT.format("Mia"), MIT.format("Butch")}


def test_two_runs_give_the_same_bytes(repository):
    repository.crate("mia", {"LICENSE": MIT.format("Alix").replace("\n", "\r\n")})
    assert licenses.main(["write"]) == 0
    first = repository.tracked()
    repository.crates.reverse()
    assert licenses.main(["write"]) == 0
    assert repository.tracked() == first
    assert b"\r" not in first
    assert b"\nalix, mia\n" in first, "one text, under the names of both crates"


def test_every_copy_is_written_and_checked(repository, capsys):
    assert licenses.main(["write"]) == 0
    copy = repository.root / "crates" / "bindings" / "python" / LIST
    assert copy.read_bytes() == repository.tracked()
    copy.unlink()
    assert licenses.main(["check"]) == 1
    assert f"crates/bindings/python/{LIST}" in capsys.readouterr().out


def test_a_new_crate_in_the_lockfile_fails_the_check(repository, capsys):
    assert licenses.main(["write"]) == 0
    before = repository.tracked()
    repository.crate("mia", {"LICENSE": MIT.format("Mia")})
    assert licenses.main(["check"]) == 1
    out = capsys.readouterr().out
    assert "mia: not in the list yet" in out
    assert "alix" not in out, "only the crate that changed is named"
    assert out.endswith("commit it: python scripts/third_party_licenses.py write\n")
    assert repository.tracked() == before, "the check writes nothing"


def test_a_crate_that_left_or_changed_its_text_fails_the_check(repository, capsys):
    assert licenses.main(["write"]) == 0
    repository.crates = repository.crates[1:]
    text = repository.root / "registry" / "gus-1.0.0" / "LICENSE-MIT"
    text.write_text(MIT.format("Gus and Harm"))
    assert licenses.main(["check"]) == 1
    out = capsys.readouterr().out
    assert "alix: no longer in a package" in out
    assert "gus: its licence text changed" in out


def test_a_new_version_with_the_same_text_passes_the_check(repository):
    assert licenses.main(["write"]) == 0
    repository.crates = repository.crates[1:]
    repository.crate("alix", {"LICENSE": MIT.format("Alix")}, version="1.0.1")
    assert licenses.main(["check"]) == 0


def test_an_edited_list_fails_the_check(repository, capsys):
    assert licenses.main(["write"]) == 0
    path = repository.root / LIST
    path.write_text(path.read_text().replace("Third-party", "Other"), newline="\n")
    assert licenses.main(["check"]) == 1
    assert "the text around the crates changed" in capsys.readouterr().out


def test_a_new_toolchain_asks_for_the_text_of_its_standard_library(repository, capsys):
    assert licenses.main(["write"]) == 0
    repository.toolchain("1.101.0")
    assert licenses.main(["check"]) == 1
    out = capsys.readouterr().out
    assert "std.txt is of Rust 1.100.0, the toolchain is 1.101.0" in out
    assert "python scripts/third_party_licenses.py std" in out


def test_a_text_with_the_separator_line_is_refused(repository, capsys):
    repository.crate("mia", {"LICENSE": f"one\n{licenses.RULE}\ntwo"})
    assert licenses.main(["write"]) == 1
    assert "has a line that separates texts" in capsys.readouterr().out


def test_a_crate_behind_an_optional_feature_is_in_the_list():
    made = licenses.texts_by_crate((ROOT / LIST).read_text("utf-8"))
    assert {"parquet", "snap", "twox-hash"} <= made.keys()


def test_the_targets_are_those_of_the_release():
    release = (ROOT / ".github" / "workflows" / "release.yml").read_text("utf-8")
    built = set(re.findall(r"target: ([a-z0-9_]+-[a-z0-9_-]+)$", release, re.MULTILINE))
    assert "x86_64-pc-windows-msvc" in built
    assert built <= set(licenses.NATIVE)


def test_the_targets_are_those_of_the_wheels():
    # Another target here needs its place in NATIVE too.
    wheels = (ROOT / ".github" / "workflows" / "pypi.yml").read_text("utf-8")
    built = set(re.findall(r"^ +target: (\w+)$", wheels, re.MULTILINE))
    assert built == {"x86_64", "aarch64", "x64", "x86"}


def test_the_features_are_those_of_the_packages():
    release = (ROOT / ".github" / "workflows" / "release.yml").read_text("utf-8")
    built = set(re.findall(r"--features[ =](\S+)", release))
    listed = {features for _, features, _ in licenses.BUILDS if features}
    assert built == listed
    manifest = ROOT / "crates" / "bindings" / "python" / "pyproject.toml"
    maturin = tomllib.loads(manifest.read_text("utf-8"))["tool"]["maturin"]
    wheel = {name for name in maturin["features"] if not name.startswith("pyo3/")}
    python = {
        features for crate, features, _ in licenses.BUILDS if crate.endswith("python")
    }
    assert wheel == python == {"full"}


@pytest.mark.parametrize(
    "source", ["LICENSE", "NOTICE", LIST, "crates/grafeo-core/LICENSE-UNICODE"]
)
def test_the_python_package_has_the_same_files(source):
    copy = ROOT / "crates" / "bindings" / "python" / Path(source).name
    assert copy.read_bytes() == (ROOT / source).read_bytes(), f"copy {source} to {copy}"


NODE = [
    f"crates/bindings/node/npm/{platform}/package.json"
    for platform in (
        "darwin-arm64",
        "darwin-x64",
        "linux-arm64-gnu",
        "linux-arm64-musl",
        "linux-x64-gnu",
        "win32-x64-msvc",
    )
]
WASM = [f"crates/bindings/wasm/package{lite}.json" for lite in ("", "-lite")]


@pytest.mark.parametrize("manifest", [*NODE, *WASM])
def test_an_npm_package_with_a_binary_lists_the_file(manifest):
    assert LIST in json.loads((ROOT / manifest).read_text("utf-8"))["files"]


@pytest.mark.parametrize(
    ("path", "places"),
    [
        # The two archives, the npm packages of Node, WASM (two) and the CLI (its `files` and
        # the copy), and the CLI's wheel.
        (".github/workflows/release.yml", 8),
        ("scripts/stage-c-library.sh", 2),
        ("crates/bindings/csharp/src/Grafeo/Grafeo.csproj", 1),
    ],
)
def test_the_file_goes_wherever_notice_goes(path, places):
    lines = (ROOT / path).read_text("utf-8").splitlines()
    packing = [line for line in lines if re.search(r"\bNOTICE\b", line)]
    assert len([line for line in lines if LIST in line]) == places
    if not path.endswith(".csproj"):
        assert [line for line in packing if LIST not in line] == []
