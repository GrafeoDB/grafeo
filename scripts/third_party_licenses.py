#!/usr/bin/env python3
"""The licence texts of the third-party Rust crates in Grafeo's compiled packages.

Usage:
    python scripts/third_party_licenses.py write   # after a change of Cargo.lock
    python scripts/third_party_licenses.py check   # CI: the tracked file is up to date
    python scripts/third_party_licenses.py std     # after a toolchain bump, needs rust-src

`LICENSE-THIRD-PARTY` holds each text once, under the names of its crates. It is one list for all
packages, so it names crates that some of them do not contain. A release copies the tracked file
and runs none of this.

A crate's texts are the licence and notice files in its published source. One that is published
without any has its text in `scripts/third_party_licenses/`, taken from its repository, and so
does the Rust standard library, which is part of every binary.
"""

import json
import os
import re
import subprocess
import sys
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXTRA = ROOT / "scripts" / "third_party_licenses"
STANDARD_LIBRARY = EXTRA / "rust-standard-library.txt"
# The second is what maturin packs: it takes licence files only from its own folder.
OUTPUTS = ["LICENSE-THIRD-PARTY", "crates/bindings/python/LICENSE-THIRD-PARTY"]
COMMAND = "python scripts/third_party_licenses.py write"

NATIVE = [
    "x86_64-unknown-linux-gnu",
    "aarch64-unknown-linux-gnu",
    "x86_64-unknown-linux-musl",
    "aarch64-unknown-linux-musl",
    "x86_64-apple-darwin",
    "aarch64-apple-darwin",
    "x86_64-pc-windows-msvc",
    "i686-pc-windows-msvc",
]
WASM = ["wasm32-unknown-unknown"]
# What the release and PyPI workflows build: crate, features besides the default, targets.
BUILDS = [
    ("grafeo-python", "full", NATIVE),
    ("grafeo-node", "full", NATIVE),
    # The release archives hold a workspace build of it: features of the other members come in,
    # and no crate beyond this list.
    ("grafeo-c", "", NATIVE),
    ("grafeo-c", "lpg,rdf,analytics,ai", NATIVE),
    ("grafeo-cli", "", NATIVE),
    ("grafeo-wasm", "full", WASM),
    ("grafeo-wasm", "", WASM),
]
# Crates published without a licence text, and the file in EXTRA that has it.
WITHOUT_TEXT = {
    "clipboard-win": "clipboard-win.txt",
    "flatbuffers": "flatbuffers.txt",
    "napi": "napi.txt",
    "napi-sys": "napi.txt",
}
# The parts of the standard library that name their own licence, and its crates on the targets
# above. What the rest of it needs is in EXTRA's rust.txt.
STANDARD_LIBRARY_PARTS = ["backtrace", "compiler-builtins", "portable-simd", "stdarch"]
STANDARD_LIBRARY_CRATES = [
    "addr2line",
    "adler2",
    "cfg-if",
    "dlmalloc",
    "foldhash",
    "gimli",
    "hashbrown",
    "libc",
    "memchr",
    "miniz_oxide",
    "object",
    "rustc-demangle",
]

LICENSE_FILE = re.compile(r"licen[cs]e|copying|copyright|notice", re.IGNORECASE)
NOT_A_TEXT = re.compile(r"\.(rs|py|sh|js|toml|json|ya?ml|c|h)$", re.IGNORECASE)
OTHER_CHOICE = re.compile(
    r"apache|zlib|isc|bsd|boost|bsl|cc0|lgpl|unlicense", re.IGNORECASE
)
RULE = "~" * 79
HEADER = """\
Third-party software in Grafeo's packages

Grafeo's compiled packages contain the Rust standard library and Rust crates by
others. Their licence texts follow, each under the names of the crates it
belongs to. This is one list for all packages: some hold fewer of these crates.
Of a crate that offers the MIT licence as a choice, the MIT text is given.

Made from Cargo.lock by scripts/third_party_licenses.py.
"""


class LicenseError(Exception):
    """A crate has no licence text, or a tracked text is out of date."""


def cargo(*args):
    result = subprocess.run(
        ["cargo", *args], cwd=ROOT, capture_output=True, text=True, encoding="utf-8"
    )
    if result.returncode:
        raise LicenseError(f"cargo {args[0]} failed:\n{result.stderr}")
    return result.stdout


def shipped_crates():
    """(name, licence expression, source folder) of every third-party crate in a package."""
    shipped = set()
    for package, features, targets in BUILDS:
        args = ["tree", "--locked", "-p", package, "-e", "normal,no-proc-macro"]
        args += ["--prefix", "none", "-f", "{p}", "--features", features]
        for target in targets:
            args += ["--target", target]
        for line in cargo(*args).splitlines():
            if line:
                name, version = line.split()[:2]
                shipped.add((name, version.removeprefix("v")))
    # With every feature: without them it leaves out the crates behind an optional one.
    metadata = cargo("metadata", "--locked", "--all-features", "--format-version", "1")
    packages = {
        (package["name"], package["version"]): package
        for package in json.loads(metadata)["packages"]
    }
    missing = sorted(shipped - packages.keys())
    if missing:
        names = ", ".join(" ".join(crate) for crate in missing)
        raise LicenseError(f"cargo metadata does not list {names}, which a package has")
    return [
        (name, package["license"] or "", Path(package["manifest_path"]).parent)
        for (name, version), package in packages.items()
        if package["source"] and (name, version) in shipped
    ]


def license_files(expression, folder):
    """The licence and notice files of a crate; of a choice with MIT, not the other licences'."""
    files = []
    for path, folders, names in os.walk(folder):
        folders[:] = [
            name for name in folders if name not in ("tests", "benches", "examples")
        ]
        in_licenses = LICENSE_FILE.match(Path(path).name) and Path(path) != folder
        files += [
            Path(path, name)
            for name in names
            if (in_licenses or LICENSE_FILE.search(name))
            and not NOT_A_TEXT.search(name)
        ]
    choice = "MIT" in re.split(r"[\s/()]+", expression) and " AND " not in expression
    if choice and any("MIT" in file.name.upper() for file in files):
        files = [file for file in files if not OTHER_CHOICE.search(file.name)]
    # As text: paths compare without case on Windows, and the list is the same everywhere.
    return sorted(files, key=lambda file: file.relative_to(folder).as_posix())


def read_text(path):
    lines = (
        path.read_text(encoding="utf-8", errors="replace")
        .replace("\f", "\n")
        .splitlines()
    )
    text = "\n".join(line.rstrip() for line in lines).strip("\n")
    if RULE in text.split("\n"):
        raise LicenseError(f"{path} has a line that separates texts in the list")
    return text


def sections(crates):
    """[(crate names, text)], each text once: texts that differ only in white space are one."""
    found = {}
    missing = []
    for name, expression, folder in sorted(
        crates, key=lambda crate: (crate[0], str(crate[2]))
    ):
        files = license_files(expression, folder)
        if not files and name in WITHOUT_TEXT:
            files = [EXTRA / WITHOUT_TEXT[name]]
        texts = [text for text in map(read_text, files) if text]
        if not texts:
            missing.append(f"{name} ({expression or 'no licence named'})")
        for text in texts:
            names = found.setdefault(" ".join(text.split()), (text, set()))[1]
            names.add(name)
    if missing:
        raise LicenseError(
            f"published without a licence text: {', '.join(missing)}. Add the text from the "
            "crate's repository to scripts/third_party_licenses/ and name it in WITHOUT_TEXT."
        )
    return [(sorted(names), text) for text, names in found.values()]


def render(parts):
    out = HEADER
    for names, text in parts:
        named = textwrap.fill(
            ", ".join(names), 79, break_on_hyphens=False, break_long_words=False
        )
        out += f"\n{RULE}\n{named}\n\n{text}\n"
    return out


def texts_by_crate(content):
    """What `content`, a rendered list, says of each crate."""
    crates = {}
    for part in content.split(f"\n{RULE}\n")[1:]:
        names, _, text = part.partition("\n\n")
        for name in re.split(r",\s+", names):
            crates.setdefault(name, set()).add(text.strip("\n"))
    return crates


def differences(tracked, made):
    """One line per crate that is new, gone or has another text; empty when nothing changed."""
    old, new = texts_by_crate(tracked), texts_by_crate(made)
    lines = [f"{name}: not in the list yet" for name in sorted(new.keys() - old.keys())]
    lines += [
        f"{name}: no longer in a package" for name in sorted(old.keys() - new.keys())
    ]
    lines += [
        f"{name}: its licence text changed"
        for name in sorted(old.keys() & new.keys())
        if old[name] != new[name]
    ]
    if not lines and tracked != made:
        lines = ["the text around the crates changed"]
    return lines


def toolchain():
    pinned = (ROOT / "rust-toolchain.toml").read_text(encoding="utf-8")
    return re.search(r'^channel = "(.+)"', pinned, re.MULTILINE).group(1)


def standard_library():
    """The section of the standard library, made for the pinned toolchain."""
    first, _, text = read_text(STANDARD_LIBRARY).partition("\n\n")
    if first != f"Rust {toolchain()}":
        raise LicenseError(
            f"{STANDARD_LIBRARY.name} is of {first}, the toolchain is {toolchain()}. Run "
            "`rustup component add rust-src`, `python scripts/third_party_licenses.py std` and "
            f"`{COMMAND}`."
        )
    return (["The Rust standard library"], text)


def make():
    return render([standard_library(), *sections(shipped_crates())])


def write_standard_library():
    sysroot = subprocess.run(
        ["rustc", "--print", "sysroot"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    library = Path(sysroot, "lib", "rustlib", "src", "rust", "library")
    crates = [
        (name, "MIT OR Apache-2.0", library / name) for name in STANDARD_LIBRARY_PARTS
    ]
    for name in STANDARD_LIBRARY_CRATES:
        folders = [
            path
            for path in library.glob(f"vendor/{name}-*")
            if path.name[len(name) + 1].isdigit()
        ]
        if not folders:
            raise LicenseError(
                f"no source of {name} in {library}: is rust-src installed?"
            )
        manifest = (folders[0] / "Cargo.toml").read_text(encoding="utf-8")
        license = re.search(r'^license = "(.+)"', manifest, re.MULTILINE).group(1)
        crates.append((name, license, folders[0]))
    own = read_text(EXTRA / "rust.txt")
    parts = [f"{', '.join(names)}:\n\n{text}" for names, text in sections(crates)]
    text = f"\n\n{'-' * 79}\n".join([own, *parts])
    STANDARD_LIBRARY.write_text(
        f"Rust {toolchain()}\n\n{text}\n", encoding="utf-8", newline="\n"
    )


def check(made):
    """What is out of date in the tracked lists, as lines to print; empty when nothing is."""
    for output in OUTPUTS:
        path = ROOT / output
        tracked = path.read_text(encoding="utf-8") if path.exists() else ""
        changed = differences(tracked, made)
        if changed:
            return [
                f"{output} does not match Cargo.lock:",
                *(f"  {line}" for line in changed),
            ]
    return []


def main(args):
    if args not in (["write"], ["check"], ["std"]):
        print(__doc__)
        return 2
    try:
        if args == ["std"]:
            write_standard_library()
            return 0
        made = make()
    except LicenseError as error:
        print(f"error: {error}")
        return 1
    if args == ["write"]:
        for output in OUTPUTS:
            (ROOT / output).write_text(made, encoding="utf-8", newline="\n")
        return 0
    stale = check(made)
    if stale:
        print("\n".join([*stale, "", f"Make it again and commit it: {COMMAND}"]))
    return 1 if stale else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
