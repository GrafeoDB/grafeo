"""Tests for scripts/check_policy.py.

Run: uv run --with pytest python -m pytest scripts/tests
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "check_policy.py"
sys.path.insert(0, str(SCRIPT.parent))

import check_policy  # noqa: E402

EM, EN = "\u2014", "\u2013"
# Without GITHUB_* variables the script prints plain findings, even when the tests run in CI.
ENV = {key: value for key, value in os.environ.items() if not key.startswith("GITHUB_")}


def git(repo: Path, *args: str) -> None:
    identity = ["-c", "user.name=t", "-c", "user.email=t@example.invalid"]
    subprocess.run(["git", *identity, *args], cwd=repo, check=True, capture_output=True)


def write(repo: Path, rel: str, text: str) -> None:
    path = repo / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def policy(repo: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        cwd=repo,
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=ENV,
    )


def found(result: subprocess.CompletedProcess[str]) -> list[str]:
    """`RULE path:line` for every reported finding."""
    return [
        " ".join(line.split()[:2])
        for line in result.stdout.splitlines()
        if line.strip()
    ]


@pytest.fixture()
def repo(tmp_path: Path) -> Path:
    """A repository whose base commit already carries debt that the diff rules must ignore."""
    root = tmp_path / "repo"
    root.mkdir()
    git(root, "init", "-q")
    write(root, "README.md", "Grafeo\n")
    write(root, "docs/project/stability.md", "# API Stability\n")
    write(
        root,
        "crates/grafeo-core/src/lib.rs",
        "#[allow(dead_code)]\nfn old() {} // legacy \u2014 debt\n",
    )
    write(root, "crates/grafeo-storage/src/wal/recovery.rs", "pub fn replay() {}\n")
    git(root, "add", ".")
    git(root, "commit", "-q", "-m", "base")
    return root


# ------------------------------------------------------------------ diff rules


def test_clean_change_passes(repo: Path) -> None:
    write(
        repo,
        "crates/grafeo-core/src/lib.rs",
        "#[allow(dead_code)]\nfn old() {} // legacy \u2014 debt\nfn new() {}\n",
    )
    result = policy(repo, "diff", "--base", "HEAD")
    assert (result.returncode, found(result)) == (0, [])


def test_d1_allow_without_reason(repo: Path) -> None:
    write(
        repo,
        "crates/grafeo-core/src/extra.rs",
        "#[allow(dead_code)]\nfn a() {}\n"
        '#[allow(dead_code, reason = "used by the planner tests")]\nfn b() {}\n'
        "#![allow(clippy::cast_possible_truncation)]\n"
        "#[cfg_attr(test, allow(unused))]\nfn c() {}\n"
        '#[allow(\n    clippy::cast_sign_loss,\n    reason = "ids are below 2^32, checked in new()"\n)]\nfn d() {}\n'
        "#[allow(\n    clippy::cast_sign_loss,\n)]\nfn e() {}\n",
    )
    result = policy(repo, "diff", "--base", "HEAD")
    assert result.returncode == 1
    assert found(result) == [
        "D1 crates/grafeo-core/src/extra.rs:1",
        "D1 crates/grafeo-core/src/extra.rs:5",
        "D1 crates/grafeo-core/src/extra.rs:6",
        "D1 crates/grafeo-core/src/extra.rs:13",
    ]


def test_d2_dashes_in_docs_and_comments_only(repo: Path) -> None:
    write(repo, "docs/guide.md", f"One {EM} two\nplain\nthree {EN} four\n")
    write(
        repo,
        "crates/grafeo-core/src/text.rs",
        f'let s = "a {EM} b"; // fine string\nlet t = 1; // bad {EN} comment\nlet u = "http://x"; // ok\n',
    )
    write(repo, "scripts/tool.py", f'NAME = "a {EM} b"\nx = 1  # bad {EM} note\n')
    write(repo, "tests/spec/lpg/gql/unicode.gtest", f"query: RETURN '{EM}'\n")
    result = policy(repo, "diff", "--base", "HEAD")
    assert found(result) == [
        "D2 crates/grafeo-core/src/text.rs:2",
        "D2 docs/guide.md:1",
        "D2 docs/guide.md:3",
        "D2 scripts/tool.py:2",
    ]


def test_d7_text_addressed_to_the_private_workflow(repo: Path) -> None:
    lines = [
        # Each a finding: a session role by name, the inbox, a private note.
        "// openCypher List4; the Architect's ruling, 2026-11-05",
        "/// confirmed by the Engineer against each algorithm",
        "/// groups as a literal (Architect, 2026-11-06)",
        "// a sweep (Review, 2026-11-06)",
        "//! answers (the review's oracle)",
        "// Review's sweep of the procedure errors",
        "// the Orchestrator asked for it",
        "// fails today (inbox, 2026-11-06)",
        "// the table in entity-values-design.md",
        "// see decisions.md",
        "// see notes/decisions.md",
        # None a finding: ordinary words, and a public page whose name only ends in "decisions.md".
        "// internals/storage/disk-storage-decisions.md",
        "fn review_threads() {}",
        "// Decided (#728 review): the change goes through",
        "// Review the plan before it runs",
        "// the architecture of the planner",
        "// an engineer reading the code",
        "// a code review found it",
    ]
    write(repo, "crates/grafeo-core/src/notes.rs", "\n".join(lines) + "\n")
    write(
        repo,
        "tests/spec/lpg/gql/notes.gtest",
        "# openCypher List4, the Architect's ruling\n",
    )
    write(repo, "docs/guide.md", "The plan is in the inbox.\n")
    result = policy(repo, "diff", "--base", "HEAD")
    assert found(result) == [
        "D7 crates/grafeo-core/src/notes.rs:1",
        "D7 crates/grafeo-core/src/notes.rs:2",
        "D7 crates/grafeo-core/src/notes.rs:3",
        "D7 crates/grafeo-core/src/notes.rs:4",
        "D7 crates/grafeo-core/src/notes.rs:5",
        "D7 crates/grafeo-core/src/notes.rs:6",
        "D7 crates/grafeo-core/src/notes.rs:7",
        "D7 crates/grafeo-core/src/notes.rs:8",
        "D7 crates/grafeo-core/src/notes.rs:9",
        "D7 crates/grafeo-core/src/notes.rs:10",
        "D7 crates/grafeo-core/src/notes.rs:11",
        "D7 docs/guide.md:1",
        "D7 tests/spec/lpg/gql/notes.gtest:1",
    ]


def test_d3_internal_references(repo: Path) -> None:
    write(
        repo,
        "crates/grafeo-core/src/notes.rs",
        "// see .claude/todo/x.md\n// config in ~/.claude.json is fine\n",
    )
    write(
        repo,
        "docs/roadmap.md",
        "Planned in Phase 3.\nA two-phase commit.\nPer the internal roadmap.\n",
    )
    write(repo, "crates/grafeo-core/src/phase.rs", "// Phase 3 of the planner\n")
    result = policy(repo, "diff", "--base", "HEAD")
    assert found(result) == [
        "D3 crates/grafeo-core/src/notes.rs:1",
        "D3 docs/roadmap.md:1",
        "D3 docs/roadmap.md:3",
    ]


def test_d4_no_new_ignore_on_crash_tests(repo: Path) -> None:
    write(
        repo,
        "crates/grafeo-engine/tests/crash_recovery.rs",
        '#[test]\n#[ignore = "slow"]\nfn a() {}\n',
    )
    write(
        repo,
        "crates/grafeo-engine/tests/checkpoint.rs",
        'use grafeo_common::testing::crash;\n#[test]\n#[ignore = "slow"]\nfn b() {}\n',
    )
    write(
        repo,
        "crates/grafeo-engine/tests/bench.rs",
        '#[test]\n#[ignore = "benchmark"]\nfn c() {}\n',
    )
    result = policy(repo, "diff", "--base", "HEAD")
    assert found(result) == [
        "D4 crates/grafeo-engine/tests/checkpoint.rs:3",
        "D4 crates/grafeo-engine/tests/crash_recovery.rs:2",
    ]


def test_d5_no_new_store_wrappers(repo: Path) -> None:
    write(
        repo,
        "crates/grafeo-engine/src/database/audit_store.rs",
        "impl GraphStore for AuditStore {}\nimpl<'a> GraphStoreMut for Borrowed<'a> {}\n"
        "#[cfg(test)]\nmod tests {\n    impl GraphStore for Fake {}\n}\n",
    )
    write(
        repo,
        "crates/grafeo-engine/tests/store.rs",
        "impl GraphStore for TestStore {}\n",
    )
    result = policy(repo, "diff", "--base", "HEAD")
    assert found(result) == [
        "D5 crates/grafeo-engine/src/database/audit_store.rs:1",
        "D5 crates/grafeo-engine/src/database/audit_store.rs:2",
    ]


def test_d5_leaves_test_module_files_alone(repo: Path) -> None:
    write(
        repo,
        "crates/grafeo-core/src/execution/operators/writer_recording_tests.rs",
        "impl GraphBackend for Refusing {}\nimpl GraphStore for Refusing {}\n",
    )
    write(
        repo,
        "crates/grafeo-engine/src/database/row_group_sections/tests.rs",
        "impl GraphStore for Fake {}\n",
    )
    write(
        repo,
        "crates/grafeo-engine/src/database/contests.rs",
        "impl GraphBackend for Logged {}\n",
    )
    result = policy(repo, "diff", "--base", "HEAD")
    assert found(result) == ["D5 crates/grafeo-engine/src/database/contests.rs:1"]


def test_d5_matches_the_store_trait_not_a_mention(repo: Path) -> None:
    write(
        repo,
        "crates/grafeo-core/src/writer.rs",
        "impl From<Arc<dyn GraphStoreMut>> for GraphWriter {}\n"
        "impl<S: GraphStore> crate::graph::GraphStore for Wrapper<S> {}\n",
    )
    result = policy(repo, "diff", "--base", "HEAD")
    assert found(result) == ["D5 crates/grafeo-core/src/writer.rs:2"]


def test_d5_lets_the_stores_implement_the_store_traits(repo: Path) -> None:
    write(
        repo,
        "crates/grafeo-core/src/graph/rowgroup/read.rs",
        "impl GraphStore for RowGroupStore {}\n"
        "impl crate::graph::traits::GraphStoreSearch for RowGroupStore {}\n"
        "impl GraphStoreMut for super::rowgroup::RowGroupStore {}\n"
        "impl GraphStore for RowGroupStoreWrapper {}\n"
        "impl<S: GraphStore> GraphStore for Logged<S> {}\n",
    )
    result = policy(repo, "diff", "--base", "HEAD")
    assert found(result) == [
        "D5 crates/grafeo-core/src/graph/rowgroup/read.rs:4",
        "D5 crates/grafeo-core/src/graph/rowgroup/read.rs:5",
    ]


def test_d5_can_be_allowed_as_a_warning(repo: Path) -> None:
    write(repo, "crates/grafeo-engine/src/x.rs", "impl GraphStore for X {}\n")
    result = policy(repo, "diff", "--base", "HEAD", "--allow", "D5")
    assert result.returncode == 0
    assert found(result) == ["D5 crates/grafeo-engine/src/x.rs:1"]
    assert "warning" in result.stdout


def test_d6_no_ignored_results_in_replay_code(repo: Path) -> None:
    write(
        repo,
        "crates/grafeo-storage/src/wal/recovery.rs",
        "pub fn replay() {}\nfn f() { let _ = apply(); }\n",
    )
    write(
        repo, "crates/grafeo-engine/src/query/plan.rs", "fn g() { let _ = apply(); }\n"
    )
    result = policy(repo, "diff", "--base", "HEAD")
    assert found(result) == ["D6 crates/grafeo-storage/src/wal/recovery.rs:2"]


def test_w1_feature_cfg_warns_without_failing(repo: Path) -> None:
    write(
        repo,
        "crates/grafeo-core/src/store.rs",
        '#[cfg(feature = "temporal")]\nfield: u8,\n',
    )
    write(repo, "crates/grafeo-cli/src/main.rs", '#[cfg(feature = "wal")]\nfn x() {}\n')
    result = policy(repo, "diff", "--base", "HEAD")
    assert result.returncode == 0
    assert found(result) == ["W1 crates/grafeo-core/src/store.rs:1"]


def test_existing_debt_is_not_reported(repo: Path) -> None:
    write(repo, "README.md", "Grafeo\nMore text.\n")
    result = policy(repo, "diff", "--base", "HEAD")
    assert (result.returncode, found(result)) == (0, [])


def test_base_uses_the_merge_base(repo: Path) -> None:
    """Debt fixed on the base branch after the fork must not show up as added on the topic branch."""
    base = subprocess.run(
        ["git", "branch", "--show-current"], cwd=repo, capture_output=True, text=True
    ).stdout.strip()
    write(repo, "docs/legacy.md", f"old {EM} text\n")
    git(repo, "add", ".")
    git(repo, "commit", "-q", "-m", "debt")
    git(repo, "switch", "-q", "-c", "topic")
    write(repo, "docs/a.md", f"new {EM} line\n")
    git(repo, "add", ".")
    git(repo, "commit", "-q", "-m", "topic")
    git(repo, "switch", "-q", base)
    write(repo, "docs/legacy.md", "old, text\n")
    git(repo, "commit", "-q", "-am", "fix the debt")
    git(repo, "switch", "-q", "topic")
    result = policy(repo, "diff", "--base", base)
    assert found(result) == ["D2 docs/a.md:1"]


def test_staged_mode_ignores_unstaged_changes(repo: Path) -> None:
    write(repo, "docs/staged.md", f"staged {EM} line\n")
    git(repo, "add", "docs/staged.md")
    write(repo, "docs/unstaged.md", f"unstaged {EM} line\n")
    result = policy(repo, "diff", "--staged")
    assert found(result) == ["D2 docs/staged.md:1"]


def test_paths_limit_the_diff_and_include_untracked_files(repo: Path) -> None:
    write(repo, "docs/new.md", f"x {EM} y\n")
    write(repo, "docs/other.md", f"x {EM} y\n")
    result = policy(repo, "diff", "--base", "HEAD", "--paths", "docs/new.md")
    assert found(result) == ["D2 docs/new.md:1"]


def test_json_output(repo: Path) -> None:
    write(repo, "docs/a.md", f"x {EM} y\n")
    result = policy(repo, "diff", "--base", "HEAD", "--json")
    data = json.loads(result.stdout)
    assert data == [
        {
            "rule": "D2",
            "path": "docs/a.md",
            "line": 1,
            "level": "error",
            "message": data[0]["message"],
        }
    ]
    assert "dash" in data[0]["message"]


# ------------------------------------------------------------------ tree rules


def test_t2_toolchain_pins(repo: Path) -> None:
    write(repo, "rust-toolchain.toml", '[toolchain]\nchannel = "1.98.1"\n')
    write(repo, "Cargo.toml", '[workspace.package]\nrust-version = "1.91.1"\n')
    write(
        repo,
        ".github/workflows/ci.yml",
        "      - uses: dtolnay/rust-toolchain@1.98.1\n"
        "      - uses: dtolnay/rust-toolchain@1.120.0\n"
        "      - uses: dtolnay/rust-toolchain@1.91.1\n"
        "      - uses: dtolnay/rust-toolchain@master\n"
        "        run: cargo +1.91.1 check\n"
        "        run: cargo +1.90.0 check\n"
        "        run: cargo +$NIGHTLY miri test\n",
    )
    write(
        repo,
        ".github/workflows/pypi.yml",
        '          rust-toolchain: "1.97.0"\n          rust-toolchain: "1.98.1"\n',
    )
    git(repo, "add", ".")
    result = policy(repo, "tree", "--metadata", "none")
    assert found(result) == [
        "T2 .github/workflows/ci.yml:2",
        "T2 .github/workflows/ci.yml:6",
        "T2 .github/workflows/pypi.yml:1",
    ]


def test_t3_private_directory_is_never_tracked_or_referenced(repo: Path) -> None:
    write(repo, ".claude/notes.md", "private\n")
    write(
        repo,
        "crates/grafeo-core/src/doc.rs",
        "//! See .claude/ARCHITECTURE.md\n//! Desktop reads ~/.claude.json\n",
    )
    write(repo, ".gitignore", ".claude/\n")
    git(repo, "add", "-f", ".")
    result = policy(repo, "tree", "--metadata", "none")
    assert found(result) == [
        "T3 .claude/notes.md",
        "T3 crates/grafeo-core/src/doc.rs:1",
    ]


def test_t4_public_text_has_no_dashes(repo: Path) -> None:
    write(repo, "docs/index.md", f"fine\nbad {EM} line\n")
    write(repo, "CHANGELOG.md", f"- fixed {EN} thing\n")
    write(repo, ".github/PULL_REQUEST_TEMPLATE.md", "fine\n")
    write(repo, "crates/grafeo-core/src/x.rs", f"// {EM} in code is D2, not T4\n")
    git(repo, "add", ".")
    result = policy(repo, "tree", "--metadata", "none")
    assert found(result) == ["T4 CHANGELOG.md:1", "T4 docs/index.md:2"]


def test_tree_passes_on_a_clean_repository(repo: Path) -> None:
    result = policy(repo, "tree", "--metadata", "none")
    assert (result.returncode, found(result)) == (0, [])


# --------------------------------------------------------------- T1 boundaries


def metadata(edges: dict[str, list[tuple[str, str | None]]]) -> dict:
    """Minimal `cargo metadata` JSON: package name -> [(dependency, kind)]."""
    names = set(edges) | {dep for deps in edges.values() for dep, _ in deps}

    def pkg_id(name: str) -> str:
        source = (
            "path+file:///ws"
            if name.startswith("grafeo")
            else "registry+https://github.com/rust-lang/crates.io-index"
        )
        return f"{source}#{name}@1.0.0"

    return {
        "packages": [
            {
                "id": pkg_id(n),
                "name": n,
                "source": None if n.startswith("grafeo") else "registry",
            }
            for n in sorted(names)
        ],
        "workspace_members": [
            pkg_id(n) for n in sorted(names) if n.startswith("grafeo")
        ],
        "resolve": {
            "nodes": [
                {
                    "id": pkg_id(n),
                    "deps": [
                        {
                            "name": d.replace("-", "_"),
                            "pkg": pkg_id(d),
                            "dep_kinds": [{"kind": k, "target": None}],
                        }
                        for d, k in edges.get(n, [])
                    ],
                }
                for n in sorted(names)
            ]
        },
    }


CLEAN = {
    "grafeo-common": [("thiserror", None)],
    "grafeo-core": [
        ("grafeo-common", None),
        ("parquet", None),
        ("crc32fast", None),
        ("tempfile", "dev"),
    ],
    "grafeo-storage": [("grafeo-common", None), ("memmap2", None), ("tokio", None)],
    "grafeo-adapters": [("grafeo-common", None), ("grafeo-core", None)],
    "grafeo-engine": [
        ("grafeo-core", None),
        ("grafeo-storage", None),
        ("grafeo-adapters", None),
        ("tokio", None),
    ],
    "parquet": [("snap", None)],
    "tempfile": [("fs2", None)],
}


def boundary(edges: dict) -> list[str]:
    return [
        f"{f.rule} {f.message}" for f in check_policy.boundary_findings(metadata(edges))
    ]


def test_t1_clean_graph() -> None:
    assert boundary(CLEAN) == []


def test_t1_forbidden_internal_edge() -> None:
    edges = {
        **CLEAN,
        "grafeo-storage": [*CLEAN["grafeo-storage"], ("grafeo-core", None)],
    }
    assert boundary(edges) == [
        "T1 grafeo-storage depends on grafeo-core; it may only depend on grafeo-common",
    ]


def test_t1_transitive_io_dependency_names_the_path() -> None:
    edges = {**CLEAN, "parquet": [("snap", None), ("tokio", None)]}
    assert boundary(edges) == [
        "T1 grafeo-core reaches tokio through grafeo-core -> parquet -> tokio",
        "T1 grafeo-adapters reaches tokio through grafeo-adapters -> grafeo-core -> parquet -> tokio",
    ]


def test_t1_leaves_out_only_the_condition_no_grafeo_build_meets() -> None:
    edges = {
        **CLEAN,
        "grafeo-common": [("js-sys", None)],
        "js-sys": [("tokio", None)],
    }
    chain = "grafeo-core -> grafeo-common -> js-sys -> tokio"
    unmet = 'cfg(all(target_os = "emscripten", wasm_bindgen_unstable_tokio))'
    for targets, reached in [
        ([unmet], False),
        (['cfg(target_os = "emscripten")'], True),
        ([unmet, None], True),
        ([None], True),
    ]:
        graph = metadata(edges)
        for node in graph["resolve"]["nodes"]:
            for dep in node["deps"]:
                if dep["name"] == "tokio" and "#js-sys@" in node["id"]:
                    dep["dep_kinds"] = [{"kind": None, "target": t} for t in targets]
        messages = [f.message for f in check_policy.boundary_findings(graph)]
        found = f"grafeo-core reaches tokio through {chain}" in messages
        assert found is reached, (targets, messages)
        assert reached or messages == []


def test_t1_build_dependencies_count_but_dev_dependencies_do_not() -> None:
    edges = {
        **CLEAN,
        "grafeo-core": [*CLEAN["grafeo-core"], ("memmap2", "build"), ("fs2", "dev")],
    }
    assert boundary(edges) == [
        "T1 grafeo-core reaches memmap2 through grafeo-core -> memmap2",
        "T1 grafeo-adapters reaches memmap2 through grafeo-adapters -> grafeo-core -> memmap2",
    ]


def test_t1_adapters_direct_storage_dependency() -> None:
    edges = {
        **CLEAN,
        "grafeo-adapters": [*CLEAN["grafeo-adapters"], ("crc32fast", None)],
    }
    assert boundary(edges) == [
        "T1 grafeo-adapters depends directly on crc32fast (storage I/O belongs in grafeo-storage)"
    ]


def test_t1_missing_crate_is_reported() -> None:
    edges = {k: v for k, v in CLEAN.items() if k != "grafeo-storage"}
    edges["grafeo-engine"] = [
        d for d in edges["grafeo-engine"] if d[0] != "grafeo-storage"
    ]
    assert boundary(edges) == [
        "T1 grafeo-storage is missing from cargo metadata; update the boundary rules"
    ]


# ------------------------------------------------------------------ commit-msg


@pytest.mark.parametrize(
    ("message", "expected"),
    [
        (
            "fix: x\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>\n",
            ["P3 COMMIT_EDITMSG:3"],
        ),
        (
            "fix: x\n\nGenerated with [Claude Code](https://claude.com/claude-code)\n",
            ["P3 COMMIT_EDITMSG:3"],
        ),
        (
            "fix: x\n\nCo-authored-by: Copilot <175728472+Copilot@users.noreply.github.com>\n",
            ["P3 COMMIT_EDITMSG:3"],
        ),
        (
            "feat: y\n\nCo-authored-by: cursoragent <cursoragent@cursor.com>\n",
            ["P3 COMMIT_EDITMSG:3"],
        ),
        ("fix: x\n\nCo-authored-by: Jules Winnfield <jules@example.org>\n", []),
        ("fix: x\n\nCo-authored-by: Mia Wallace <mia@example.org>\nFixes #511\n", []),
        ("Merge pr-370\n# Co-Authored-By: Claude <noreply@anthropic.com>\n", []),
    ],
)
def test_commit_message(tmp_path: Path, message: str, expected: list[str]) -> None:
    path = tmp_path / "COMMIT_EDITMSG"
    path.write_text(message, encoding="utf-8")
    result = policy(tmp_path, "commit-msg", str(path))
    assert found(result) == expected
    assert result.returncode == (1 if expected else 0)


def test_t5_every_published_crate_declares_the_msrv(tmp_path: Path) -> None:
    write(tmp_path, "Cargo.toml", '[workspace.package]\nrust-version = "1.99.0"\n')

    def package(name: str, rust_version: str | None, **extra: object) -> dict:
        return {
            "id": f"path+file:///ws#{name}@1.0.0",
            "name": name,
            "source": None,
            "rust_version": rust_version,
            "manifest_path": str(tmp_path / "crates" / name / "Cargo.toml"),
            **extra,
        }

    packages = [
        package("grafeo", None),
        package("grafeo-core", "1.99.0"),
        package("grafeo-engine", "1.91.1"),
        package("grafeo-spec-tests", None, publish=[]),
        {
            "id": "registry+https://github.com/rust-lang/crates.io-index#serde@1.0.0",
            "name": "serde",
            "source": "registry",
            "rust_version": "1.61",
        },
    ]
    meta = {
        "packages": packages,
        "workspace_members": [p["id"] for p in packages if p["source"] is None],
    }
    findings = check_policy.rust_version_findings(tmp_path, meta)
    assert [(f.rule, f.path, f.message) for f in findings] == [
        (
            "T5",
            "crates/grafeo/Cargo.toml",
            (
                "grafeo declares rust-version none, not the workspace's 1.99.0; "
                "add `rust-version.workspace = true` to the crate's [package]"
            ),
        ),
        (
            "T5",
            "crates/grafeo-engine/Cargo.toml",
            (
                "grafeo-engine declares rust-version 1.91.1, not the workspace's 1.99.0; "
                "add `rust-version.workspace = true` to the crate's [package]"
            ),
        ),
    ]


def test_t5_holds_for_this_repository() -> None:
    root = SCRIPT.parents[1]
    assert (
        check_policy.rust_version_findings(root, check_policy.cargo_metadata(root))
        == []
    )


# ------------------------------------------------------------------ T7 test binaries


def test_t7_every_test_file_is_built_once_for_a_stated_reason(tmp_path: Path) -> None:
    manifest = """[package]
name = "grafeo-core"
autotests = false

[[test]]
name = "main"
path = "tests/main.rs"

# Counts allocations.
[[test]]
name = "counted"
path = "tests/counted.rs"

[[test]]
name = "unexplained"
path = "tests/unexplained.rs"

# Declared in main.rs too.
[[test]]
name = "twice"
path = "tests/twice.rs"
"""
    files = {
        "crates/grafeo-core/Cargo.toml": manifest,
        "crates/grafeo-core/tests/main.rs": "//! Tests.\n\nmod a_file;\nmod twice;\n",
        "crates/grafeo-core/tests/a_file.rs": "",
        "crates/grafeo-core/tests/counted.rs": "",
        "crates/grafeo-core/tests/forgotten.rs": "",
        "crates/grafeo-core/tests/twice.rs": "",
        "crates/grafeo-core/tests/unexplained.rs": "",
        "crates/grafeo-core/tests/common/helper.rs": "",
        # Without `autotests = false` Cargo finds every test file itself.
        "crates/grafeo-wasm/Cargo.toml": '[package]\nname = "grafeo-wasm"\n',
        "crates/grafeo-wasm/tests/web.rs": "",
    }
    for rel, text in files.items():
        write(tmp_path, rel, text)
    found = check_policy.test_binary_findings(tmp_path, sorted(files))
    assert all(f.rule == "T7" for f in found)
    assert [(f.path, f.line, f.message.split(";")[0]) for f in found] == [
        (
            "crates/grafeo-core/tests/forgotten.rs",
            None,
            "this test file is never built",
        ),
        ("crates/grafeo-core/tests/twice.rs", None, "this test file is built twice"),
        (
            "crates/grafeo-core/Cargo.toml",
            14,
            'name = "unexplained" has no comment saying why it is separate',
        ),
    ]


def write_lf(root: Path, rel: str, text: str) -> None:
    """Writes `text` as the repository holds it, with line feeds on every platform."""
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(text.encode())


def t7_found(tmp_path: Path, files: dict[str, str]) -> list[tuple[str | None, str]]:
    for rel, text in files.items():
        write_lf(tmp_path, rel, text)
    found = check_policy.test_binary_findings(tmp_path, sorted(files))
    return [(f.path, f.message.split(";")[0]) for f in found]


MAIN_ONLY = """[package]
name = "grafeo-core"
autotests = false

[[test]]
name = "main"
path = "tests/main.rs"
"""


@pytest.mark.parametrize(
    "declaration",
    [
        "pub mod a_file;",
        "pub(crate) mod a_file;",
        "  mod  a_file ;",
        "pub  mod\ta_file;",
    ],
)
def test_t7_a_module_may_be_written_any_way_rust_takes(
    tmp_path: Path, declaration: str
) -> None:
    assert (
        t7_found(
            tmp_path,
            {
                "crates/grafeo-core/Cargo.toml": MAIN_ONLY,
                "crates/grafeo-core/tests/main.rs": f"{declaration}\n",
                "crates/grafeo-core/tests/a_file.rs": "",
            },
        )
        == []
    )


def test_t7_a_module_in_a_comment_builds_nothing(tmp_path: Path) -> None:
    assert t7_found(
        tmp_path,
        {
            "crates/grafeo-core/Cargo.toml": MAIN_ONLY,
            "crates/grafeo-core/tests/main.rs": "// mod a_file;\n",
            "crates/grafeo-core/tests/a_file.rs": "",
        },
    ) == [("crates/grafeo-core/tests/a_file.rs", "this test file is never built")]


@pytest.mark.parametrize(
    "commented",
    [
        "/*\nmod a_file;\n*/\n",
        "/* outer\n/* inner */\nmod a_file;\n*/\n",
    ],
    ids=["block", "nested"],
)
def test_t7_a_module_in_a_block_comment_builds_nothing(
    tmp_path: Path, commented: str
) -> None:
    assert t7_found(
        tmp_path,
        {
            "crates/grafeo-core/Cargo.toml": MAIN_ONLY,
            "crates/grafeo-core/tests/main.rs": commented,
            "crates/grafeo-core/tests/a_file.rs": "",
        },
    ) == [("crates/grafeo-core/tests/a_file.rs", "this test file is never built")]


def test_t7_a_module_after_a_comment_is_built(tmp_path: Path) -> None:
    assert (
        t7_found(
            tmp_path,
            {
                "crates/grafeo-core/Cargo.toml": MAIN_ONLY,
                "crates/grafeo-core/tests/main.rs": (
                    "// see /* here\n/* a note */\nmod a_file;\n"
                ),
                "crates/grafeo-core/tests/a_file.rs": "",
            },
        )
        == []
    )


def test_t7_a_target_with_no_path_is_tests_of_its_name(tmp_path: Path) -> None:
    manifest = MAIN_ONLY + '\n# Counts allocations.\n[[test]]\nname = "counted"\n'
    assert (
        t7_found(
            tmp_path,
            {
                "crates/grafeo-core/Cargo.toml": manifest,
                "crates/grafeo-core/tests/main.rs": "",
                "crates/grafeo-core/tests/counted.rs": "",
            },
        )
        == []
    )


def test_t7_a_target_elsewhere_does_not_build_a_test_file_of_its_stem(
    tmp_path: Path,
) -> None:
    manifest = (
        MAIN_ONLY + '\n# Elsewhere.\n[[test]]\nname = "other"\npath = "src/foo.rs"\n'
    )
    assert t7_found(
        tmp_path,
        {
            "crates/grafeo-core/Cargo.toml": manifest,
            "crates/grafeo-core/src/foo.rs": "",
            "crates/grafeo-core/tests/main.rs": "",
            "crates/grafeo-core/tests/foo.rs": "",
        },
    ) == [("crates/grafeo-core/tests/foo.rs", "this test file is never built")]


def test_t7_a_main_no_target_builds_is_never_built(tmp_path: Path) -> None:
    manifest = '[package]\nname = "grafeo-core"\nautotests = false\n'
    assert t7_found(
        tmp_path,
        {
            "crates/grafeo-core/Cargo.toml": manifest,
            "crates/grafeo-core/tests/main.rs": "",
        },
    ) == [("crates/grafeo-core/tests/main.rs", "this test file is never built")]


@pytest.mark.parametrize(
    "entry",
    [
        '[[test]]\npath = "tests/main.rs"\nname = "main"\n',
        "[[test]]\nname = 'main'\npath = 'tests/main.rs'\n",
        '[[test]]\nharness = true\nname = "main"\npath = "tests/main.rs"\n',
    ],
)
def test_t7_the_main_target_needs_no_comment_in_any_order(
    tmp_path: Path, entry: str
) -> None:
    manifest = f'[package]\nname = "grafeo-core"\nautotests = false\n\n{entry}'
    assert (
        t7_found(
            tmp_path,
            {
                "crates/grafeo-core/Cargo.toml": manifest,
                "crates/grafeo-core/tests/main.rs": "",
            },
        )
        == []
    )


def test_t7_a_separate_target_needs_its_comment_in_any_order(tmp_path: Path) -> None:
    manifest = MAIN_ONLY + '\n[[test]]\npath = "tests/counted.rs"\nname = "counted"\n'
    found = t7_found(
        tmp_path,
        {
            "crates/grafeo-core/Cargo.toml": manifest,
            "crates/grafeo-core/tests/main.rs": "",
            "crates/grafeo-core/tests/counted.rs": "",
        },
    )
    assert len(found) == 1
    assert "has no comment saying why it is separate" in found[0][1]


def test_t7_holds_for_this_repository() -> None:
    root = SCRIPT.parents[1]
    files = check_policy.git(root, "ls-files").splitlines()
    assert check_policy.test_binary_findings(root, files) == []


# ------------------------------------------------------------------ T6 stability markers

STABILITY_DOC = """# API Stability

## Experimental APIs

| API | Why it is experimental |
| --- | --- |
| `Db::run_streaming` and `Stream`, Python `stream()` | New |
| The `grafeo::probe` module and `probe::read_probe` | New |

## Stable APIs

- `Db::run` is stable
"""

FACADE = """//! The facade.
//!
//! ## Stability
//!
//! Stable unless marked.

pub use grafeo_engine::probe;
pub use grafeo_engine::session;

/// Its own module.
///
/// # Stability
///
/// Stable.
pub mod store {}
"""

SESSION = """//! Sessions.
//!
//! # Stability
//!
//! Stable unless marked.

pub struct Db;

impl Db {
    /// Runs a query.
    pub fn run(&self) {}

    /// Runs a query as a stream.
    ///
    /// # Stability: Experimental
    ///
    /// New.
    #[must_use]
    pub fn run_streaming(&self) -> Stream {
        Stream
    }
}

/// A stream of rows.
///
/// # Stability: Experimental
///
/// New.
pub struct Stream;
"""

PROBE = """//! Probes.
//!
//! # Stability: Experimental
//!
//! New.

/// Reads a probe.
///
/// # Stability: Experimental
pub fn read_probe() {}
"""


def stability_tree(root: Path, **overrides: str) -> list[str]:
    """The T6 findings of a facade with an engine, as `path:line message` lines."""
    files = {
        "docs/project/stability.md": STABILITY_DOC,
        "crates/grafeo/src/lib.rs": FACADE,
        "crates/grafeo-engine/src/session/mod.rs": SESSION,
        "crates/grafeo-engine/src/probe.rs": PROBE,
    }
    files.update(overrides)
    for rel, text in files.items():
        write(root, rel, text)
    found = check_policy.stability_findings(root, sorted(files))
    assert all(f.rule == "T6" for f in found)
    return [f"{f.path}:{f.line} {f.message.split(';')[0]}" for f in found]


def test_t6_the_table_and_the_markers_agree(tmp_path: Path) -> None:
    assert stability_tree(tmp_path) == []


def test_t6_a_field_after_an_experimental_field_keeps_its_own_docs(
    tmp_path: Path,
) -> None:
    write(
        tmp_path,
        "crates/grafeo-engine/src/result.rs",
        "/// A result.\npub struct Result {\n"
        "    /// Its profile.\n    ///\n    /// # Stability: Experimental\n"
        "    pub profile: Option<u8>,\n"
        "    /// What it holds.\n    pub kind: u8,\n"
        "    #[serde(default)]\n    /// Tagged.\n    ///\n    /// # Stability: Experimental\n"
        "    #[allow(\n        clippy::all,\n    )]\n    pub tagged: u8,\n}\n",
    )
    items, _ = check_policy.rust_items(tmp_path, ["crates/grafeo-engine/src/result.rs"])
    marked = {item.name: item.experimental for item in items if item.kind == "field"}
    assert marked == {"profile": True, "kind": False, "tagged": True}


def test_t6_an_undocumented_field_after_an_experimental_field_is_stable(
    tmp_path: Path,
) -> None:
    write(
        tmp_path,
        "crates/grafeo-engine/src/result.rs",
        "/// A result.\npub struct Result {\n"
        "    /// Its profile.\n    ///\n    /// # Stability: Experimental\n"
        "    pub profile: Option<u8>,\n    pub kind: u8,\n}\n",
    )
    items, _ = check_policy.rust_items(tmp_path, ["crates/grafeo-engine/src/result.rs"])
    marked = {item.name: item.experimental for item in items if item.kind == "field"}
    assert marked == {"profile": True, "kind": False}


def test_t6_a_table_entry_needs_its_marker(tmp_path: Path) -> None:
    unmarked = SESSION.replace(
        "/// A stream of rows.\n///\n/// # Stability: Experimental\n///\n/// New.\n",
        "/// A stream of rows.\n",
    )
    assert stability_tree(
        tmp_path, **{"crates/grafeo-engine/src/session/mod.rs": unmarked}
    ) == [
        (
            "crates/grafeo-engine/src/session/mod.rs:25 `Stream` is in the Experimental table "
            "but has no `# Stability: Experimental` section"
        )
    ]


def test_t6_a_marker_needs_its_table_entry(tmp_path: Path) -> None:
    marked = SESSION.replace(
        "    /// Runs a query.\n",
        "    /// Runs a query.\n    ///\n    /// # Stability: Experimental\n",
    )
    assert stability_tree(
        tmp_path, **{"crates/grafeo-engine/src/session/mod.rs": marked}
    ) == [
        (
            "crates/grafeo-engine/src/session/mod.rs:13 `run` is marked experimental but not in "
            "the Experimental table of docs/project/stability.md"
        )
    ]


def test_t6_a_table_entry_must_exist(tmp_path: Path) -> None:
    doc = STABILITY_DOC.replace(
        "`Db::run_streaming` and", "`Db::run_streaming`, `Db::run_gone` and"
    )
    assert stability_tree(tmp_path, **{"docs/project/stability.md": doc}) == [
        "docs/project/stability.md:7 `Db::run_gone` is not defined in the facade's crates"
    ]


def test_t6_the_member_of_another_type_does_not_count(tmp_path: Path) -> None:
    other = SESSION.replace("impl Db {", "impl Other {")
    found = stability_tree(
        tmp_path, **{"crates/grafeo-engine/src/session/mod.rs": other}
    )
    assert (
        "docs/project/stability.md:7 `Db::run_streaming` is not defined in the facade's crates"
        in found
    )


def test_t6_an_experimental_module_needs_its_table_entry(tmp_path: Path) -> None:
    doc = STABILITY_DOC.replace(
        "| The `grafeo::probe` module and `probe::read_probe` | New |\n", ""
    )
    found = stability_tree(tmp_path, **{"docs/project/stability.md": doc})
    assert found == [
        (
            "crates/grafeo-engine/src/probe.rs:10 `read_probe` is marked experimental but not "
            "in the Experimental table of docs/project/stability.md"
        ),
        (
            "crates/grafeo-engine/src/probe.rs:3 module `probe` is marked experimental but not "
            "in the Experimental table"
        ),
    ]


def test_t6_the_facade_and_its_modules_say_what_is_stable(tmp_path: Path) -> None:
    facade = FACADE.replace(
        "//!\n//! ## Stability\n//!\n//! Stable unless marked.\n", ""
    ).replace("///\n/// # Stability\n///\n/// Stable.\n", "")
    session = SESSION.replace(
        "//!\n//! # Stability\n//!\n//! Stable unless marked.\n", ""
    )
    found = stability_tree(
        tmp_path,
        **{
            "crates/grafeo/src/lib.rs": facade,
            "crates/grafeo-engine/src/session/mod.rs": session,
        },
    )
    assert found == [
        "crates/grafeo/src/lib.rs:1 the crate documentation has no `# Stability` section",
        "crates/grafeo/src/lib.rs:4 re-exported module `session` has no `# Stability` section",
        "crates/grafeo/src/lib.rs:7 module `store` has no `# Stability` section",
    ]


def test_t6_missing_stability_page_is_a_finding(tmp_path: Path) -> None:
    write(tmp_path, "crates/grafeo/src/lib.rs", FACADE)
    found = check_policy.stability_findings(tmp_path, ["crates/grafeo/src/lib.rs"])
    assert any(f.rule == "T6" and "stability" in f.message for f in found)


def test_t6_holds_for_this_repository() -> None:
    root = SCRIPT.parents[1]
    files = check_policy.git(root, "ls-files").splitlines()
    assert check_policy.stability_findings(root, files) == []


# ------------------------------------------------------------------ T8 Node.js package

NODE_TARGETS = {
    "x86_64-apple-darwin": "darwin-x64",
    "aarch64-apple-darwin": "darwin-arm64",
    "x86_64-pc-windows-msvc": "win32-x64-msvc",
    "x86_64-unknown-linux-gnu": "linux-x64-gnu",
    "aarch64-unknown-linux-gnu": "linux-arm64-gnu",
    "aarch64-unknown-linux-musl": "linux-arm64-musl",
}


def node_package(
    root: Path,
    targets: list[str] | None = None,
    built: list[str] | None = None,
    folders: dict[str, str] | None = None,
    **manifest: object,
) -> list[str]:
    """Writes a Node.js package and its release job; returns the files, as the rule gets them."""
    targets = list(NODE_TARGETS) if targets is None else targets
    built = list(NODE_TARGETS) if built is None else built
    folders = (
        {folder: f"@grafeo-db/js-{folder}" for folder in NODE_TARGETS.values()}
        if folders is None
        else folders
    )
    files = ["crates/bindings/node/package.json", ".github/workflows/release.yml"]
    write_lf(
        root,
        files[0],
        json.dumps({"name": "@grafeo-db/js", "napi": {"targets": targets}, **manifest}),
    )
    matrix = "".join(f"          - os: any\n            target: {t}\n" for t in built)
    write_lf(
        root,
        files[1],
        "jobs:\n  build-node-native:\n    strategy:\n      matrix:\n        include:\n"
        f"{matrix}    steps:\n      - run: echo\n"
        "  build-other:\n    strategy:\n      matrix:\n        include:\n"
        "          - target: wasm32-unknown-unknown\n",
    )
    for folder, name in folders.items():
        rel = f"crates/bindings/node/npm/{folder}/package.json"
        write_lf(root, rel, json.dumps({"name": name}))
        files.append(rel)
    return files


def node_findings(root: Path, files: list[str]) -> list[tuple[str, str]]:
    found = check_policy.node_package_findings(root, sorted(files))
    assert all(f.rule == "T8" for f in found)
    return [(f.path, f.message.split(";")[0]) for f in found]


def test_t8_a_repository_with_no_node_package_reports_nothing(tmp_path: Path) -> None:
    assert check_policy.node_package_findings(tmp_path, []) == []


def test_t8_a_package_in_step_reports_nothing(tmp_path: Path) -> None:
    assert node_findings(tmp_path, node_package(tmp_path)) == []


def test_t8_the_manifest_lists_no_platform_packages(tmp_path: Path) -> None:
    files = node_package(
        tmp_path, optionalDependencies={"@grafeo-db/js-darwin-x64": "1.2.3"}
    )
    assert node_findings(tmp_path, files) == [
        ("crates/bindings/node/package.json", "lists optional dependencies")
    ]


def test_t8_a_target_the_release_does_not_build(tmp_path: Path) -> None:
    built = [t for t in NODE_TARGETS if t != "aarch64-unknown-linux-musl"]
    files = node_package(tmp_path, built=built)
    assert node_findings(tmp_path, files) == [
        (".github/workflows/release.yml", "does not build aarch64-unknown-linux-musl")
    ]


def test_t8_a_build_with_no_target_in_the_manifest(tmp_path: Path) -> None:
    targets = [t for t in NODE_TARGETS if t != "aarch64-apple-darwin"]
    folders = {
        folder: f"@grafeo-db/js-{folder}"
        for target, folder in NODE_TARGETS.items()
        if target != "aarch64-apple-darwin"
    }
    files = node_package(tmp_path, targets=targets, folders=folders)
    assert node_findings(tmp_path, files) == [
        ("crates/bindings/node/package.json", "has no napi target aarch64-apple-darwin")
    ]


def test_t8_a_target_with_no_known_folder(tmp_path: Path) -> None:
    extra = "riscv64gc-unknown-linux-gnu"
    files = node_package(
        tmp_path, targets=[*NODE_TARGETS, extra], built=[*NODE_TARGETS, extra]
    )
    assert node_findings(tmp_path, files) == [
        ("crates/bindings/node/package.json", f"no known npm folder for {extra}")
    ]


def test_t8_a_target_with_no_folder(tmp_path: Path) -> None:
    folders = {
        folder: f"@grafeo-db/js-{folder}"
        for folder in NODE_TARGETS.values()
        if folder != "linux-x64-gnu"
    }
    assert node_findings(tmp_path, node_package(tmp_path, folders=folders)) == [
        ("crates/bindings/node/npm/linux-x64-gnu", "this folder is missing")
    ]


def test_t8_a_folder_no_target_builds(tmp_path: Path) -> None:
    folders = {folder: f"@grafeo-db/js-{folder}" for folder in NODE_TARGETS.values()}
    folders["linux-riscv64-gnu"] = "@grafeo-db/js-linux-riscv64-gnu"
    assert node_findings(tmp_path, node_package(tmp_path, folders=folders)) == [
        (
            "crates/bindings/node/npm/linux-riscv64-gnu",
            "no napi target builds this folder",
        )
    ]


def test_t8_a_folder_with_another_name(tmp_path: Path) -> None:
    folders = {folder: f"@grafeo-db/js-{folder}" for folder in NODE_TARGETS.values()}
    folders["linux-x64-gnu"] = "@grafeo-db/js-linux-x64"
    assert node_findings(tmp_path, node_package(tmp_path, folders=folders)) == [
        (
            "crates/bindings/node/npm/linux-x64-gnu/package.json",
            "its name is not @grafeo-db/js-linux-x64-gnu",
        )
    ]


def test_t8_a_release_with_no_build_job_builds_nothing(tmp_path: Path) -> None:
    files = node_package(tmp_path)
    write_lf(
        tmp_path, ".github/workflows/release.yml", "jobs:\n  other:\n    steps: []\n"
    )
    found = node_findings(tmp_path, files)
    assert len(found) == len(NODE_TARGETS)
    assert all(message.startswith("does not build") for _, message in found)


def test_t8_only_the_node_build_job_counts(tmp_path: Path) -> None:
    # The other job's wasm32 target in `node_package` is not a Node.js target.
    assert node_findings(tmp_path, node_package(tmp_path)) == []


def test_t8_a_file_deeper_in_a_folder_is_not_a_folder(tmp_path: Path) -> None:
    files = node_package(tmp_path)
    rel = "crates/bindings/node/npm/linux-x64-gnu/sub/package.json"
    write_lf(tmp_path, rel, "{}")
    assert node_findings(tmp_path, [*files, rel]) == []


def test_t8_the_repository_is_in_step() -> None:
    root = Path(__file__).resolve().parents[2]
    result = subprocess.run(
        [
            "git",
            "ls-files",
            "crates/bindings/node/npm",
            "crates/bindings/node/package.json",
        ],
        cwd=root,
        capture_output=True,
        text=True,
        check=True,
    )
    files = result.stdout.splitlines()
    assert check_policy.node_package_findings(root, files) == []


def test_t8_a_folder_with_no_manifest_is_a_folder(tmp_path: Path) -> None:
    files = node_package(tmp_path)
    rel = "crates/bindings/node/npm/linux-riscv64-gnu/README.md"
    write_lf(tmp_path, rel, "")
    assert node_findings(tmp_path, [*files, rel]) == [
        (
            "crates/bindings/node/npm/linux-riscv64-gnu",
            "no napi target builds this folder",
        )
    ]


# ------------------------------------------------------------------ T9: expected failures

# T9: an expected failure names the spec it is held against and the issue that fixes it, in each
# of its three forms: the gtest `xfail:` key, pytest's xfail mark, and the Rust `xfail(...)`
# helper. `issue` is `#N` or `fix in X.Y.Z`, the version not below the first `## [X.Y.Z]` heading
# of CHANGELOG.md (the release being made); a pytest mark is also strict and names the error it
# expects, so a fixed test reports itself (XPASS) and a crash is never taken for the failure.

T9_CHANGELOG = "# Changelog\n\n## [Unreleased]\n\n## [0.6.2] - Unreleased\n\n## [0.6.1] - 2026-10-30\n"

T9_GTEST = """meta:
  model: lpg
  section: probes

tests:
  - name: a_numbered_issue
    xfail:
      spec: "ISO/IEC 39075 20.2"
      issue: "#748"
    query: "RETURN 1 AS v"

  - name: the_release_being_made
    xfail:
      spec: "ISO/IEC 39075 20.2"
      issue: "fix in 0.6.2"
    query: "RETURN 1 AS v"

  - name: a_later_release
    xfail:
      spec: "openCypher 9, 6.3"
      issue: "fix in 0.7.0"
    query: "RETURN 1 AS v"

  - name: not_an_xfail
    query: "RETURN 1 AS v"
    expect:
      rows:
        - [1]

  - name: an_empty_spec
    xfail:
      spec: ""
      issue: "#748"
    query: "RETURN 1 AS v"

  - name: no_spec
    xfail:
      issue: "#748"
    query: "RETURN 1 AS v"

  - name: no_issue
    xfail:
      spec: "ISO/IEC 39075 20.2"
    query: "RETURN 1 AS v"

  - name: no_issue_yet
    xfail:
      spec: "ISO/IEC 39075 20.2"
      issue: "none yet"
    query: "RETURN 1 AS v"

  - name: not_a_number
    xfail:
      spec: "ISO/IEC 39075 20.2"
      issue: "#12a"
    query: "RETURN 1 AS v"

  - name: a_release_already_made
    xfail:
      spec: "ISO/IEC 39075 20.2"
      issue: "fix in 0.6.1"
    query: "RETURN 1 AS v"

  - name: an_unquoted_number
    xfail:
      spec: "ISO/IEC 39075 20.2"
      issue: #748
    query: "RETURN 1 AS v"
"""

T9_PYTEST = """import pytest


@pytest.mark.xfail(strict=True, raises=AssertionError, reason="spec: ISO/IEC 39075 20.2; issue: #748")
def test_a_numbered_issue():
    assert False


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="spec: openCypher 9, 6.3; issue: fix in 0.6.2",
)
def test_written_over_lines():
    assert False


@pytest.mark.parametrize(
    "v",
    [
        1,
        pytest.param(
            2,
            marks=pytest.mark.xfail(
                strict=True, raises=AssertionError, reason="spec: SQL:2023 9.1; issue: #19"
            ),
        ),
    ],
)
def test_a_param(v):
    assert v == 1


@pytest.mark.xfail(reason="Spatial types not implemented")
def test_the_old_form():
    assert False


@pytest.mark.xfail(raises=AssertionError, reason="spec: ISO/IEC 39075 20.2; issue: #748")
def test_not_strict():
    assert False


@pytest.mark.xfail(strict=True, reason="spec: ISO/IEC 39075 20.2; issue: #748")
def test_no_raises():
    assert False


@pytest.mark.xfail(strict=True, raises=AssertionError, reason="spec: ; issue: #748")
def test_an_empty_spec():
    assert False


@pytest.mark.xfail(strict=True, raises=AssertionError, reason="spec: ISO/IEC 39075 20.2; issue: soon")
def test_no_issue_yet():
    assert False


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="spec: ISO/IEC 39075 20.2; issue: fix in 0.6.1",
)
def test_a_release_already_made_over_lines():
    assert False


@pytest.mark.parametrize("v", [pytest.param(3, marks=pytest.mark.xfail(reason="later"))])
def test_an_old_param(v):
    assert False


def test_an_imperative_xfail():
    pytest.xfail("not yet")
"""

T9_RUST = """/// Asserts the found value differs from the spec's while the bug is open (`xfail`).
fn xfail<T: PartialEq + std::fmt::Debug>(spec: &str, issue: &str, found: T, expected: T) {
    assert_ne!(found, expected, "{spec}, {issue}: fixed");
}

#[test]
fn a_numbered_issue() {
    xfail("ISO/IEC 39075 20.2", "#748", 1, 2);
}

#[test]
fn written_over_lines() {
    xfail(
        "openCypher 9, 6.3",
        "fix in 0.7.0",
        1,
        2,
    );
}

#[test]
fn a_spec_with_a_line_continuation() {
    xfail(
        "ISO/IEC 39075 \\
         20.2",
        "#748",
        1,
        2,
    );
}

#[test]
fn an_xfail_after_a_string_continued_over_a_line() {
    assert!(true, "a message \\
        over two lines");
    xfail("ISO/IEC 39075 20.2", "none yet", 1, 2);
}

#[test]
fn an_empty_spec() {
    xfail("", "#748", 1, 2);
}

#[test]
fn no_issue_yet() {
    xfail("ISO/IEC 39075 20.2", "none yet", 1, 2);
}

#[test]
fn a_release_already_made_over_lines() {
    xfail(
        "ISO/IEC 39075 20.2",
        "fix in 0.6.1",
        1,
        2,
    );
}

#[test]
fn not_a_literal() {
    let spec = "ISO/IEC 39075 20.2";
    xfail(spec, "#748", 1, 2);
}
"""

T9_FILES = {
    "CHANGELOG.md": T9_CHANGELOG,
    "tests/spec/lpg/gql/xfail_rows.gtest": T9_GTEST,
    "crates/bindings/python/tests/test_xfail_rows.py": T9_PYTEST,
    "crates/grafeo-engine/tests/xfail_rows.rs": T9_RUST,
}


def t9_line(text: str, after: str, needle: str) -> int:
    """The 1-based line of the first `needle` at or after the first line holding `after`."""
    lines = text.splitlines()
    start = next(i for i, line in enumerate(lines) if after in line)
    return next(i for i in range(start, len(lines)) if needle in lines[i]) + 1


def t9_found(tmp_path: Path, files: dict[str, str]) -> list[tuple[str, int | None]]:
    for rel, text in files.items():
        write_lf(tmp_path, rel, text)
    found = check_policy.xfail_findings(tmp_path, sorted(files))
    assert all(f.rule == "T9" for f in found), found
    return sorted((f.path, f.line) for f in found)


def test_t9_a_gtest_xfail_names_its_spec_and_a_valid_issue(tmp_path: Path) -> None:
    gtest = "tests/spec/lpg/gql/xfail_rows.gtest"
    found = [row for row in t9_found(tmp_path, T9_FILES) if row[0] == gtest]
    assert found == sorted(
        [
            (gtest, t9_line(T9_GTEST, "name: an_empty_spec", "spec:")),
            (gtest, t9_line(T9_GTEST, "name: no_spec", "xfail:")),
            (gtest, t9_line(T9_GTEST, "name: no_issue", "xfail:")),
            (gtest, t9_line(T9_GTEST, "name: no_issue_yet", "issue:")),
            (gtest, t9_line(T9_GTEST, "name: not_a_number", "issue:")),
            (gtest, t9_line(T9_GTEST, "name: a_release_already_made", "issue:")),
            # Unquoted, `#748` starts a YAML comment: the runners read no issue.
            (gtest, t9_line(T9_GTEST, "name: an_unquoted_number", "issue:")),
        ]
    )


def test_t9_a_pytest_xfail_is_strict_names_its_error_its_spec_and_a_valid_issue(
    tmp_path: Path,
) -> None:
    test = "crates/bindings/python/tests/test_xfail_rows.py"
    found = [row for row in t9_found(tmp_path, T9_FILES) if row[0] == test]
    assert found == sorted(
        [
            (test, t9_line(T9_PYTEST, 'reason="Spatial types', "xfail(")),
            (test, t9_line(T9_PYTEST, "xfail(raises=AssertionError", "xfail(")),
            (test, t9_line(T9_PYTEST, 'xfail(strict=True, reason="spec', "xfail(")),
            (test, t9_line(T9_PYTEST, 'reason="spec: ; issue', "reason=")),
            (test, t9_line(T9_PYTEST, "issue: soon", "reason=")),
            (test, t9_line(T9_PYTEST, "issue: fix in 0.6.1", "reason=")),
            (
                test,
                t9_line(T9_PYTEST, 'marks=pytest.mark.xfail(reason="later")', "xfail("),
            ),
            (test, t9_line(T9_PYTEST, 'pytest.xfail("not yet")', "xfail(")),
        ]
    )


def test_t9_a_rust_xfail_names_its_spec_and_a_valid_issue_as_literals(
    tmp_path: Path,
) -> None:
    rust = "crates/grafeo-engine/tests/xfail_rows.rs"
    found = [row for row in t9_found(tmp_path, T9_FILES) if row[0] == rust]
    assert found == sorted(
        [
            (rust, t9_line(T9_RUST, "fn an_empty_spec", 'xfail("", ')),
            (rust, t9_line(T9_RUST, "fn no_issue_yet", "xfail(")),
            (
                rust,
                t9_line(
                    T9_RUST,
                    "fn an_xfail_after_a_string_continued_over_a_line",
                    "xfail(",
                ),
            ),
            (
                rust,
                t9_line(
                    T9_RUST, "fn a_release_already_made_over_lines", '"fix in 0.6.1"'
                ),
            ),
            (rust, t9_line(T9_RUST, "fn not_a_literal", "xfail(spec")),
        ]
    )


def test_t9_without_a_release_heading_in_the_changelog_the_rule_cannot_check(
    tmp_path: Path,
) -> None:
    files = {
        "CHANGELOG.md": "# Changelog\n\n## [Unreleased]\n\nNothing yet.\n",
        "tests/spec/lpg/gql/one.gtest": T9_GTEST.split("  - name: not_an_xfail")[0],
    }
    assert t9_found(tmp_path, files) == [("CHANGELOG.md", None)]


def test_t9_the_changelog_matters_only_for_a_placeholder_version(
    tmp_path: Path,
) -> None:
    """The heading is read only to judge a `fix in X.Y.Z`: with numbered issues alone neither a
    missing heading nor a missing CHANGELOG is a finding, and a placeholder with no CHANGELOG at
    all is the same finding as one with no heading."""
    numbered = T9_GTEST.split("  - name: the_release_being_made")[0]
    placeholder = T9_GTEST.split("  - name: a_later_release")[0]
    gtest = "tests/spec/lpg/gql/one.gtest"
    no_heading = "# Changelog\n\n## [Unreleased]\n"
    assert t9_found(tmp_path / "a", {"CHANGELOG.md": no_heading, gtest: numbered}) == []
    assert t9_found(tmp_path / "b", {gtest: numbered}) == []
    assert t9_found(tmp_path / "c", {gtest: placeholder}) == [("CHANGELOG.md", None)]


def test_t9_the_floor_is_the_first_release_heading(tmp_path: Path) -> None:
    gtest = "tests/spec/lpg/gql/one.gtest"
    text = """tests:
  - name: the_release_being_made
    xfail:
      spec: "ISO/IEC 39075 20.2"
      issue: "fix in 0.7.0"
    query: "RETURN 1 AS v"
"""
    files = {
        "CHANGELOG.md": "## [0.7.0] - Unreleased\n\n## [0.6.2] - 2026-11-10\n",
        gtest: text,
    }
    assert t9_found(tmp_path, files) == []
    files["CHANGELOG.md"] = "## [0.7.1] - Unreleased\n\n## [0.7.0] - 2026-12-01\n"
    assert t9_found(tmp_path, files) == [(gtest, t9_line(text, "name:", "issue:"))]


def test_t9_the_harness_probes_are_fixtures_not_expected_failures(
    tmp_path: Path,
) -> None:
    # tests/spec-probes holds the gtest harness's own fixtures, some refused on
    # purpose (an xfail without an issue): T9 judges the spec suite, not them. The
    # match is on a whole path component, as the runners' `probe` key is.
    files = {"CHANGELOG.md": T9_CHANGELOG}
    probe = "tests/spec-probes/xfail/rows/rows.gtest"
    near = [
        "tests/my-spec-probes/rows.gtest",
        "tests/spec/spec-probes-notes/rows.gtest",
    ]
    files[probe] = T9_GTEST
    for rel in near:
        files[rel] = T9_GTEST
    paths = {path for path, _ in t9_found(tmp_path, files)}
    assert paths == set(near)


def test_t9_the_repository_is_in_step() -> None:
    root = Path(__file__).resolve().parents[2]
    files = subprocess.run(
        ["git", "ls-files"], cwd=root, capture_output=True, text=True, check=True
    ).stdout.splitlines()
    assert check_policy.xfail_findings(root, files) == []


# ------------------------------------------------------------------ T10

STORAGE_TOKIO = """0tokio v1.54.1
1grafeo-storage v0.6.1 (/repo/crates/grafeo-storage)
2grafeo-engine v0.6.1 (/repo/crates/grafeo-engine)
3grafeo v0.6.1 (/repo/crates/grafeo)
"""

PYTHON_TOKIO = """0tokio v1.54.1
1grafeo-python v0.6.1 (/repo/crates/bindings/python)
1pyo3-async-runtimes v0.30.0
2grafeo-python v0.6.1 (/repo/crates/bindings/python) (*)
1grafeo-storage v0.6.1 (/repo/crates/grafeo-storage)
2grafeo-engine v0.6.1 (/repo/crates/grafeo-engine)
3grafeo-python v0.6.1 (/repo/crates/bindings/python) (*)
"""


def runtime(trees: dict) -> list[str]:
    """T10 messages with `trees[(package, features, crate)]` as cargo's output, a reached control
    unless the key says otherwise."""
    control = check_policy.RUNTIME_CONTROL
    trees = {control: STORAGE_TOKIO, **trees}
    return [
        f"{f.rule} {f.message}"
        for f in check_policy.runtime_findings(
            lambda package, features, crate: trees.get((package, features, crate))
        )
    ]


def test_t10_inverse_chains_name_each_direct_dependent_with_a_path_from_the_root() -> (
    None
):
    assert check_policy.inverse_chains(PYTHON_TOKIO, "grafeo-python") == {
        "grafeo-python": ["grafeo-python", "tokio"],
        "pyo3-async-runtimes": ["grafeo-python", "pyo3-async-runtimes", "tokio"],
        "grafeo-storage": ["grafeo-python", "grafeo-engine", "grafeo-storage", "tokio"],
    }


def test_t10_clean_builds_pass() -> None:
    assert runtime({}) == []


def test_t10_the_wal_reaching_tokio_in_the_embedded_profile_names_the_path() -> None:
    assert runtime({("grafeo", "embedded", "tokio"): STORAGE_TOKIO}) == [
        "T10 grafeo with --features embedded reaches tokio through "
        "grafeo -> grafeo-engine -> grafeo-storage -> tokio",
    ]


def test_t10_a_binding_may_depend_on_tokio_itself_but_not_through_storage() -> None:
    assert runtime({("grafeo-python", None, "tokio"): PYTHON_TOKIO}) == [
        "T10 grafeo-python with its default features reaches tokio through "
        "grafeo-python -> grafeo-engine -> grafeo-storage -> tokio",
    ]


def test_t10_a_control_that_reaches_nothing_is_an_error() -> None:
    assert runtime({check_policy.RUNTIME_CONTROL: None}) == [
        "T10 grafeo with --features async-storage reaches no tokio: the check reads nothing; "
        "update RUNTIME_CONTROL",
    ]


def test_t10_every_rule_names_a_workspace_crate_and_its_features() -> None:
    import re

    root = Path(__file__).resolve().parents[2]
    for package, features, _, _ in check_policy.RUNTIME_RULES:
        manifests = [
            path
            for path in root.glob("crates/**/Cargo.toml")
            if re.search(
                r'\[package\]\s+name = "' + re.escape(package) + '"',
                path.read_text(encoding="utf-8"),
            )
        ]
        assert manifests, package
        if features is not None:
            text = manifests[0].read_text(encoding="utf-8")
            for feature in features.split(","):
                assert f"\n{feature} = " in text, (package, feature)


# ------------------------------------------------------------------ T11

# `cargo tree -p grafeo-python --no-default-features --features lpg -e features
# -i grafeo-engine --prefix depth`, cut down: the binding depends on
# grafeo-bindings-common with its default features, whose `embedded` turns on the
# engine's vector-index and algos.
PYTHON_LPG_FEATURES = """0grafeo-engine v0.6.1 (/repo/crates/grafeo-engine)
1grafeo-bindings-common v0.6.1 (/repo/crates/bindings/common)
2grafeo-python v0.6.1 (/repo/crates/bindings/python)
1grafeo-engine feature "algos"
2grafeo-bindings-common feature "algos"
3grafeo-bindings-common feature "embedded"
4grafeo-bindings-common feature "default"
5grafeo-python v0.6.1 (/repo/crates/bindings/python) (*)
1grafeo-engine feature "gql"
2grafeo-python feature "gql"
3grafeo-python feature "lpg"
2grafeo-bindings-common feature "gql"
3grafeo-bindings-common feature "embedded" (*)
1grafeo-engine feature "regex"
2grafeo-python feature "lpg" (*)
1grafeo-engine feature "vector-index"
2grafeo-bindings-common feature "vector-index"
3grafeo-bindings-common feature "ai"
4grafeo-bindings-common feature "embedded" (*)
2grafeo-engine feature "hybrid-search"
3grafeo-bindings-common feature "hybrid-search"
4grafeo-bindings-common feature "ai" (*)
"""

# The same build once the binding forwards only what it enables.
PYTHON_LPG_CLEAN = """0grafeo-engine v0.6.1 (/repo/crates/grafeo-engine)
1grafeo-python v0.6.1 (/repo/crates/bindings/python)
1grafeo-engine feature "gql"
2grafeo-python feature "gql"
3grafeo-python feature "lpg"
1grafeo-engine feature "regex"
2grafeo-python feature "lpg" (*)
"""

# The control build: the full profile reports vector-index itself.
PYTHON_FULL_FEATURES = """0grafeo-engine v0.6.1 (/repo/crates/grafeo-engine)
1grafeo-python v0.6.1 (/repo/crates/bindings/python)
1grafeo-engine feature "vector-index"
2grafeo-python feature "vector-index"
3grafeo-python feature "ai"
4grafeo-python feature "full"
"""

PYTHON_MANIFEST = """[package]
name = "grafeo-python"

[features]
default = ["embedded"]
gql = ["grafeo-engine/gql"]
sparql = ["grafeo-engine/sparql", "triple-store"]
vector-index = ["grafeo-engine/vector-index"]
algos = ["grafeo-engine/algos"]
hybrid-search = ["grafeo-engine/hybrid-search"]
triple-store = ["grafeo-engine/triple-store", "grafeo-engine/regex"]
compact-store = []
ai = ["vector-index", "hybrid-search"]
lpg = ["gql", "storage", "grafeo-engine/regex"]
storage = ["grafeo-engine/storage"]

[lints]
workspace = true
"""


def profiles(trees: dict) -> list[str]:
    """T11 messages with `trees[(package, features)]` as cargo's output, the control
    build reporting vector-index unless the key says otherwise."""
    trees = {check_policy.PROFILE_CONTROL[:2]: PYTHON_FULL_FEATURES, **trees}
    manifests = {"grafeo-python": PYTHON_MANIFEST}
    return [
        f"{f.rule} {f.message}"
        for f in check_policy.profile_findings(
            lambda package, features: trees.get((package, features)), manifests
        )
    ]


def test_t11_a_binding_reports_each_feature_it_forwards_by_the_same_name() -> None:
    # A feature counts when its list names the engine feature of its own name
    # (`storage` too); a group (`ai`), a profile (`lpg`), an engine feature of
    # another name (`regex`) or an empty one (`compact-store`) does not.
    assert check_policy.reportable_features(PYTHON_MANIFEST) == {
        "gql",
        "sparql",
        "vector-index",
        "algos",
        "hybrid-search",
        "triple-store",
        "storage",
    }


def test_t11_the_tree_gives_each_engine_feature_its_direct_enablers() -> None:
    engine, own = check_policy.compiled_features(PYTHON_LPG_FEATURES, "grafeo-python")
    assert engine == {
        "algos": ["grafeo-bindings-common/algos"],
        "gql": ["grafeo-python/gql", "grafeo-bindings-common/gql"],
        "regex": ["grafeo-python/lpg"],
        "vector-index": [
            "grafeo-bindings-common/vector-index",
            "grafeo-engine/hybrid-search",
        ],
    }
    assert own == {"gql", "lpg"}


def test_t11_a_profile_compiling_an_engine_feature_it_leaves_off_names_the_enabler() -> (
    None
):
    assert profiles({("grafeo-python", "lpg"): PYTHON_LPG_FEATURES}) == [
        "T11 grafeo-python with --features lpg compiles the engine's algos, which its "
        "own algos feature leaves off: enabled by grafeo-bindings-common/algos",
        "T11 grafeo-python with --features lpg compiles the engine's vector-index, "
        "which its own vector-index feature leaves off: enabled by "
        "grafeo-bindings-common/vector-index, grafeo-engine/hybrid-search",
    ]


def test_t11_a_profile_compiling_only_what_it_enables_passes() -> None:
    assert profiles({("grafeo-python", "lpg"): PYTHON_LPG_CLEAN}) == []
    assert profiles({}) == [], "only the builds cargo gives a tree for are judged"


def test_t11_a_control_that_reports_nothing_is_an_error() -> None:
    package, features, feature = check_policy.PROFILE_CONTROL
    assert profiles({(package, features): None}) == [
        f"T11 {package} with --features {features} compiles no engine {feature}: "
        "the check reads nothing; update PROFILE_CONTROL",
    ]
    assert profiles({(package, features): PYTHON_LPG_CLEAN}) != []


def test_t11_every_binding_and_every_profile_it_defines_is_checked() -> None:
    # The class: each binding crate that depends on the engine, with its default
    # build and every persona or deployment profile its manifest defines.
    root = Path(__file__).resolve().parents[2]
    # T12's profile names, less a group (languages), a deprecated alias (browser) and the
    # server profile, which no binding builds.
    names = check_policy.PROFILE_FEATURES - {"languages", "browser", "server"}
    expected = set()
    for manifest in sorted(root.glob("crates/bindings/*/Cargo.toml")):
        text = manifest.read_text(encoding="utf-8")
        package = text.split('name = "', 1)[1].split('"', 1)[0]
        if "\ngrafeo-engine = " not in text or package == "grafeo-bindings-common":
            continue
        expected.add((package, None))
        expected |= {(package, name) for name in names if f"\n{name} = [" in text}
    assert len({package for package, _ in expected}) >= 4, expected
    assert set(check_policy.PROFILE_BUILDS) == expected
    assert check_policy.PROFILE_CONTROL[:2] in expected


def test_t10_every_facade_profile_without_async_io_has_a_rule() -> None:
    """Each persona and deployment profile of the facade that does not turn on
    `async-storage` (directly or through another feature) is a T10 build: a tokio
    dependency added to it must not pass unseen. The async ones (enterprise, server
    and what builds on them) are left out, as tokio is theirs."""
    import tomllib

    root = Path(__file__).resolve().parents[2]
    manifest = tomllib.loads(
        (root / "crates/grafeo/Cargo.toml").read_text(encoding="utf-8")
    )
    table = manifest["features"]

    def turns_on(feature: str, seen: set[str]) -> set[str]:
        for item in table.get(feature, []):
            if "/" not in item and item not in seen:
                seen.add(item)
                turns_on(item, seen)
        return seen

    names = [
        "lpg",
        "rdf",
        "analytics",
        "ai",
        "edge",
        "enterprise",
        "embedded",
        "browser",
        "server",
        "full",
    ]
    profiles = [name for name in names if name in table]
    assert len(profiles) >= 8, profiles
    without_async = {
        name for name in profiles if "async-storage" not in turns_on(name, set())
    }
    assert {"lpg", "edge", "embedded"} <= without_async
    assert "enterprise" not in without_async
    ruled = {
        features
        for package, features, crate, _ in check_policy.RUNTIME_RULES
        if package == "grafeo" and crate == "tokio"
    }
    assert sorted(without_async - ruled) == []


# --------------------------------------------------------------------- T12


def profile_cfg_findings(
    repo: Path, rel: str, text: str
) -> list[tuple[str, int | None, str]]:
    write(repo, rel, text)
    return [
        (f.path, f.line, f.message.split(";")[0])
        for f in check_policy.binding_profile_cfg_findings(repo, [rel])
    ]


WASM_LIB = "crates/bindings/wasm/src/lib.rs"


def test_t12_a_capability_gate_reports_nothing(tmp_path: Path) -> None:
    text = (
        '#[cfg(feature = "rdf-model")]\n'
        "fn import_rdf() {}\n"
        '#[cfg(all(feature = "sparql", feature = "vector-index"))]\n'
        "fn search() {}\n"
        'const LPG: bool = cfg!(feature = "lpg-model");\n'
    )
    assert profile_cfg_findings(tmp_path, WASM_LIB, text) == []


@pytest.mark.parametrize(
    "name",
    [
        "lpg",
        "rdf",
        "ai",
        "analytics",
        "edge",
        "browser",
        "full",
        "languages",
        "embedded",
        "server",
    ],
)
def test_t12_every_profile_and_group_is_named(tmp_path: Path, name: str) -> None:
    text = f'fn a() {{}}\n#[cfg(feature = "{name}")]\nfn b() {{}}\n'
    assert profile_cfg_findings(tmp_path, WASM_LIB, text) == [
        (WASM_LIB, 2, f"gates on the profile or group `{name}`")
    ]


def test_t12_every_form_of_cfg_is_read(tmp_path: Path) -> None:
    text = (
        '#[cfg(any(feature = "gql", feature = "rdf"))]\n'
        'let on = cfg!(feature = "full");\n'
        '#[cfg_attr(feature = "ai", allow(unused))]\n'
        '#![cfg(not(feature = "edge"))]\n'
    )
    assert [line for _, line, _ in profile_cfg_findings(tmp_path, WASM_LIB, text)] == [
        1,
        2,
        3,
        4,
    ]


def test_t12_a_condition_over_several_lines_is_read_at_its_start(
    tmp_path: Path,
) -> None:
    text = 'fn a() {}\n#[cfg(all(\n    feature = "gql",\n    feature = "languages",\n))]\nfn b() {}\n'
    assert profile_cfg_findings(tmp_path, WASM_LIB, text) == [
        (WASM_LIB, 2, "gates on the profile or group `languages`")
    ]


def test_t12_comments_and_strings_outside_cfg_are_not_gates(tmp_path: Path) -> None:
    text = (
        '// #[cfg(feature = "rdf")] was the old gate\n'
        '/* cfg(feature = "full") */\n'
        'let note = "feature = \\"rdf\\"";\n'
        "fn configure() {}\n"
    )
    assert profile_cfg_findings(tmp_path, WASM_LIB, text) == []


@pytest.mark.parametrize(
    "rel",
    [
        "crates/bindings/python/src/database.rs",
        "crates/bindings/node/src/database.rs",
        "crates/bindings/c/src/database.rs",
        "crates/bindings/wasm/src/lib.rs",
    ],
)
def test_t12_covers_each_binding(tmp_path: Path, rel: str) -> None:
    text = '#[cfg(feature = "rdf")]\nfn a() {}\n'
    assert len(profile_cfg_findings(tmp_path, rel, text)) == 1


@pytest.mark.parametrize(
    "rel",
    [
        "crates/grafeo/src/lib.rs",
        "crates/grafeo-engine/src/database/mod.rs",
        "crates/bindings/wasm/tests/web.rs",
        "crates/bindings/python/build.rs",
    ],
)
def test_t12_leaves_other_code_alone(tmp_path: Path, rel: str) -> None:
    """The facade and the engine define the profiles; tests and build scripts are not a
    binding's compiled surface."""
    text = '#[cfg(feature = "full")]\nfn a() {}\n'
    assert profile_cfg_findings(tmp_path, rel, text) == []


# ------------------------------------------------- T12 and T7: the shared Rust scanner


@pytest.mark.parametrize(
    "literal",
    [
        'let s = "#[cfg(feature = \\"rdf\\")]";\n',
        'let s = r#"#[cfg(feature = "rdf")]"#;\n',
        'let s = b"#[cfg(feature = \\"rdf\\")]";\n',
        'let s = br#"#[cfg(feature = "rdf")]"#;\n',
    ],
    ids=["normal", "raw", "byte", "raw-byte"],
)
def test_t12_a_gate_inside_a_string_literal_is_no_finding(
    tmp_path: Path, literal: str
) -> None:
    assert profile_cfg_findings(tmp_path, WASM_LIB, "fn a() {}\n" + literal) == []


def test_t12_two_slashes_inside_a_string_start_no_comment(tmp_path: Path) -> None:
    text = 'let url = "https://grafeo.dev"; #[cfg(feature = "full")]\nfn a() {}\n'
    assert profile_cfg_findings(tmp_path, WASM_LIB, text) == [
        (WASM_LIB, 1, "gates on the profile or group `full`")
    ]


def test_t12_a_finding_after_a_block_comment_names_its_line(tmp_path: Path) -> None:
    text = '/*\n a note\n over lines\n*/\n#[cfg(feature = "rdf")]\nfn a() {}\n'
    assert profile_cfg_findings(tmp_path, WASM_LIB, text) == [
        (WASM_LIB, 5, "gates on the profile or group `rdf`")
    ]


def test_t12_a_string_over_lines_keeps_the_line_count(tmp_path: Path) -> None:
    text = 'let s = "one\ntwo\nthree";\n#[cfg(feature = "edge")]\nfn a() {}\n'
    assert profile_cfg_findings(tmp_path, WASM_LIB, text) == [
        (WASM_LIB, 4, "gates on the profile or group `edge`")
    ]


def test_t7_a_module_inside_a_string_builds_nothing(tmp_path: Path) -> None:
    assert t7_found(
        tmp_path,
        {
            "crates/grafeo-core/Cargo.toml": MAIN_ONLY,
            "crates/grafeo-core/tests/main.rs": 'const S: &str = "mod a_file;";\n',
            "crates/grafeo-core/tests/a_file.rs": "",
        },
    ) == [("crates/grafeo-core/tests/a_file.rs", "this test file is never built")]


def test_t7_two_slashes_inside_a_string_hide_no_module(tmp_path: Path) -> None:
    assert (
        t7_found(
            tmp_path,
            {
                "crates/grafeo-core/Cargo.toml": MAIN_ONLY,
                "crates/grafeo-core/tests/main.rs": (
                    'const URL: &str = "https://grafeo.dev"; mod a_file;\n'
                ),
                "crates/grafeo-core/tests/a_file.rs": "",
            },
        )
        == []
    )


# ------------------------------------------------- T13: the C header, its Go copy, the Go import list

C_SRC = "crates/bindings/c/src/lib.rs"
C_HEADER = "crates/bindings/c/grafeo.h"
GO_HEADER = "crates/bindings/go/grafeo.h"
GO_DEF = "crates/bindings/go/grafeo_c.def"

C_EXPORTS = """#[unsafe(no_mangle)]
pub extern "C" fn grafeo_open(path: *const c_char) -> *mut GrafeoDatabase {
    todo!()
}

/// Not an export: no `no_mangle`.
pub extern "C" fn grafeo_helper() {}

macro_rules! counter {
    ($(#[$doc:meta])* $name:ident, $field:ident) => {
        $(#[$doc])*
        #[unsafe(no_mangle)]
        pub extern "C" fn $name(result: *const GrafeoResult) -> u64 {
            0
        }
    };
}

counter!(
    /// Nodes made.
    grafeo_result_nodes_created,
    nodes_created
);
"""

HEADER = """#ifndef GRAFEO_H
#define GRAFEO_H
typedef struct GrafeoDatabase GrafeoDatabase;
GrafeoDatabase* grafeo_open(const char* path);
uint64_t grafeo_result_nodes_created(const GrafeoResult* result);
#endif
"""

DEF = """;
; Definition file of grafeo_c.dll
LIBRARY grafeo_c.dll
EXPORTS
grafeo_open
grafeo_result_nodes_created
"""


def t13_found(tmp_path: Path, files: dict[str, str]) -> list[tuple[str | None, str]]:
    tree = {C_SRC: C_EXPORTS, C_HEADER: HEADER, GO_HEADER: HEADER, GO_DEF: DEF}
    tree.update(files)
    for rel, text in tree.items():
        if text is not None:
            write_lf(tmp_path, rel, text)
    present = sorted(rel for rel, text in tree.items() if text is not None)
    return [
        (f.path, f.message) for f in check_policy.c_header_findings(tmp_path, present)
    ]


def test_t13_headers_and_import_list_that_agree_report_nothing(tmp_path: Path) -> None:
    assert t13_found(tmp_path, {}) == []


def test_t13_a_go_header_that_differs_from_the_c_header_is_a_finding(
    tmp_path: Path,
) -> None:
    changed = HEADER.replace("#endif", "/* a note only in Go's copy */\n#endif")
    found = t13_found(tmp_path, {GO_HEADER: changed})
    assert [path for path, _ in found] == [GO_HEADER]
    assert C_HEADER in found[0][1], "names the header it must equal"


def test_t13_line_endings_alone_are_no_difference(tmp_path: Path) -> None:
    crlf = HEADER.replace("\n", "\r\n")
    write_lf(tmp_path, GO_HEADER, "")
    (tmp_path / GO_HEADER).write_bytes(crlf.encode())
    for rel, text in {C_SRC: C_EXPORTS, C_HEADER: HEADER, GO_DEF: DEF}.items():
        write_lf(tmp_path, rel, text)
    present = sorted([C_SRC, C_HEADER, GO_HEADER, GO_DEF])
    assert check_policy.c_header_findings(tmp_path, present) == []


def test_t13_an_export_the_header_does_not_declare_is_a_finding(tmp_path: Path) -> None:
    source = C_EXPORTS + (
        '\n#[unsafe(no_mangle)]\npub extern "C" fn grafeo_backup_full(db: *mut GrafeoDatabase) '
        "-> i32 {\n    0\n}\n"
    )
    found = t13_found(tmp_path, {C_SRC: source, GO_DEF: DEF + "grafeo_backup_full\n"})
    assert len(found) == 1, found
    assert found[0][0] == C_HEADER and "grafeo_backup_full" in found[0][1]


def test_t13_an_export_made_by_a_macro_counts_as_an_export(tmp_path: Path) -> None:
    without = HEADER.replace(
        "uint64_t grafeo_result_nodes_created(const GrafeoResult* result);\n", ""
    )
    found = t13_found(tmp_path, {C_HEADER: without, GO_HEADER: without})
    assert [
        (path, "grafeo_result_nodes_created" in message) for path, message in found
    ] == [(C_HEADER, True)]


def test_t13_a_declaration_with_no_export_is_a_finding(tmp_path: Path) -> None:
    extra = HEADER.replace(
        "#endif", "int32_t grafeo_close(GrafeoDatabase* db);\n#endif"
    )
    found = t13_found(tmp_path, {C_HEADER: extra, GO_HEADER: extra})
    assert len(found) == 1, found
    assert found[0][0] == C_HEADER and "grafeo_close" in found[0][1]


def test_t13_a_function_without_no_mangle_is_no_export(tmp_path: Path) -> None:
    extra = HEADER.replace("#endif", "void grafeo_helper(void);\n#endif")
    found = t13_found(tmp_path, {C_HEADER: extra, GO_HEADER: extra})
    assert [path for path, _ in found] == [C_HEADER]
    assert "grafeo_helper" in found[0][1]


def test_t13_the_go_import_list_names_exactly_the_exports(tmp_path: Path) -> None:
    missing = DEF.replace("grafeo_result_nodes_created\n", "")
    found = t13_found(tmp_path, {GO_DEF: missing})
    assert [
        (path, "grafeo_result_nodes_created" in message) for path, message in found
    ] == [(GO_DEF, True)]
    stale = DEF + "grafeo_gone\n"
    found = t13_found(tmp_path, {GO_DEF: stale})
    assert [(path, "grafeo_gone" in message) for path, message in found] == [
        (GO_DEF, True)
    ]


def test_t13_a_declaration_inside_a_comment_declares_nothing(tmp_path: Path) -> None:
    commented = HEADER.replace(
        "#endif", "/* call grafeo_close(db) before grafeo_free_database(db) */\n#endif"
    )
    assert t13_found(tmp_path, {C_HEADER: commented, GO_HEADER: commented}) == []


def test_t13_has_a_hint() -> None:
    assert "T13" in check_policy.HINTS


@pytest.mark.parametrize(
    "commented",
    [
        '// #[unsafe(no_mangle)]\n// pub extern "C" fn grafeo_old() {}\n',
        '/*\n#[unsafe(no_mangle)]\npub extern "C" fn grafeo_old() {}\n*/\n',
        '/// #[unsafe(no_mangle)] pub extern "C" fn grafeo_old() {}\n',
    ],
    ids=["line", "block", "doc"],
)
def test_t13_a_commented_out_export_is_no_export(
    tmp_path: Path, commented: str
) -> None:
    assert t13_found(tmp_path, {C_SRC: C_EXPORTS + commented}) == []


@pytest.mark.parametrize("missing", [C_HEADER, GO_HEADER, GO_DEF])
def test_t13_a_missing_header_or_import_list_is_a_finding(
    tmp_path: Path, missing: str
) -> None:
    found = t13_found(tmp_path, {missing: None})
    assert [path for path, _ in found] == [missing], found


# T14 (#763): the CLI's default build compiles every engine feature that writes data
# which the `grafeo` crate's default build compiles, so the default CLI opens every file
# the default library writes. `cli_coverage_findings(tree)` judges the two default builds,
# `tree(package, None)` giving `cargo tree -e features -i grafeo-engine` of the package's
# defaults, as T11's `profile_findings` does.

FACADE_DEFAULT = """0grafeo-engine v0.6.2 (/repo/crates/grafeo-engine)
1grafeo v0.6.2 (/repo/crates/grafeo)
1grafeo-engine feature "gql"
2grafeo feature "gql"
3grafeo feature "embedded"
4grafeo feature "default"
1grafeo-engine feature "vector-index"
2grafeo feature "vector-index"
3grafeo feature "ai"
4grafeo feature "embedded" (*)
1grafeo-engine feature "text-index"
2grafeo feature "text-index"
3grafeo feature "ai" (*)
1grafeo-engine feature "cdc"
2grafeo feature "cdc"
3grafeo feature "ai" (*)
1grafeo-engine feature "parallel"
2grafeo feature "embedded" (*)
1grafeo-engine feature "arrow-export"
2grafeo feature "embedded" (*)
"""

# The CLI of 0.6.2: GQL and storage, none of the index features.
CLI_DEFAULT_BEFORE = """0grafeo-engine v0.6.2 (/repo/crates/grafeo-engine)
1grafeo-cli v0.6.2 (/repo/crates/grafeo-cli)
1grafeo-engine feature "gql"
2grafeo-cli feature "gql"
3grafeo-cli feature "default"
1grafeo-engine feature "storage"
2grafeo-cli v0.6.2 (/repo/crates/grafeo-cli) (*)
"""

CLI_DEFAULT_COVERING = """0grafeo-engine v0.6.2 (/repo/crates/grafeo-engine)
1grafeo-cli v0.6.2 (/repo/crates/grafeo-cli)
1grafeo-engine feature "gql"
2grafeo-cli feature "gql"
3grafeo-cli feature "default"
1grafeo-engine feature "vector-index"
2grafeo-cli feature "vector-index"
3grafeo-cli feature "ai"
4grafeo-cli feature "default" (*)
1grafeo-engine feature "text-index"
2grafeo-cli feature "text-index"
3grafeo-cli feature "ai" (*)
1grafeo-engine feature "cdc"
2grafeo-cli feature "cdc"
3grafeo-cli feature "ai" (*)
"""


def cli_coverage(facade: str | None, cli: str | None) -> list[check_policy.Finding]:
    trees = {"grafeo": facade, "grafeo-cli": cli}
    return check_policy.cli_coverage_findings(
        lambda package, features: trees.get(package) if features is None else None
    )


def test_t14_a_cli_default_without_a_data_feature_of_the_facade_names_each() -> None:
    findings = cli_coverage(FACADE_DEFAULT, CLI_DEFAULT_BEFORE)
    assert {f.rule for f in findings} == {"T14"}, findings
    for feature in ["vector-index", "text-index", "cdc"]:
        assert sum(feature in f.message for f in findings) == 1, (feature, findings)


def test_t14_a_cli_default_covering_the_facade_passes() -> None:
    assert cli_coverage(FACADE_DEFAULT, CLI_DEFAULT_COVERING) == []


def test_t14_features_that_write_nothing_are_not_required() -> None:
    # `parallel` and `arrow-export` change how a build runs or exports, not what a
    # file holds: the CLI may leave them off.
    messages = " ".join(
        f.message for f in cli_coverage(FACADE_DEFAULT, CLI_DEFAULT_COVERING)
    )
    assert "parallel" not in messages and "arrow-export" not in messages


def test_t14_a_build_without_a_tree_is_an_error_not_a_pass() -> None:
    # A check that reads nothing must not report success (a renamed package, a
    # cargo failure).
    for facade, cli in [(None, CLI_DEFAULT_COVERING), (FACADE_DEFAULT, None)]:
        findings = cli_coverage(facade, cli)
        assert [f.rule for f in findings] == ["T14"], findings


def test_t14_the_repository_passes() -> None:
    root = Path(__file__).resolve().parents[2]
    findings = check_policy.cli_coverage_findings(
        lambda package, features: check_policy.cargo_tree_features(
            root, package, features
        )
    )
    assert findings == [], findings


T9_PASSES_IN = """meta:
  language: cypher

tests:
  - name: a_lift_with_its_spec_and_issue
    xfail:
      spec: "openCypher TCK 2024.3 Return1: [1]"
      issue: fix in 0.6.4
      passes_in: [node, wasm]
    query: RETURN 1.0 AS f
  - name: a_lift_without_its_issue
    xfail:
      spec: "openCypher TCK 2024.3 Return1: [2]"
      passes_in: [node, wasm]
    query: RETURN 1 AS i
"""


def test_t9_a_gtest_xfail_with_passes_in_still_names_its_spec_and_issue(
    tmp_path: Path,
) -> None:
    gtest = "tests/spec/lpg/cypher/passes_in.gtest"
    files = {"CHANGELOG.md": T9_CHANGELOG, gtest: T9_PASSES_IN}
    assert t9_found(tmp_path, files) == [
        (gtest, t9_line(T9_PASSES_IN, "name: a_lift_without_its_issue", "xfail:"))
    ]


T15_INCLUDE = ["datasets/tools/**/*.ts", "packages/grafeo-datasets-npm/test/**/*.ts"]


def t15_found(
    files: list[str],
    include: list[str] = T15_INCLUDE,
    configs: list[check_policy.TsConfig] | None = None,
) -> list[str]:
    configs = (
        configs if configs is not None else [check_policy.TsConfig(tuple(include))]
    )
    return [
        f.path
        for f in check_policy.javascript_findings(files, configs)
        if f.rule == "T15"
    ]


def test_t15_typescript_and_the_files_that_stay_javascript_report_nothing() -> None:
    files = [
        "datasets/tools/build.ts",
        "datasets/tools/lib/model.ts",
        "packages/grafeo-datasets-npm/test/package.test.ts",
        "crates/bindings/node/index.js",
        "crates/bindings/wasm/grafeo_wasm.js",
        "docs/javascripts/mathjax.js",
    ]
    assert t15_found(files) == []


@pytest.mark.parametrize(
    "path",
    [
        "datasets/tools/new-tool.mjs",
        "scripts/helper.js",
        "crates/bindings/node/lib/util.cjs",
        "site/app.jsx",
    ],
)
def test_t15_a_new_javascript_file_is_a_finding(path: str) -> None:
    assert t15_found([path, "datasets/tools/build.ts"]) == [path]


def test_t15_a_file_that_stays_javascript_is_named_exactly() -> None:
    # A neighbour of an allowed file, or the allowed name in another folder, is new JavaScript.
    files = ["crates/bindings/node/index2.js", "packages/other/bin/grafeo.js"]
    assert t15_found(files) == files


@pytest.mark.parametrize(
    "path",
    [
        "scripts/tool.ts",
        "scripts/page.tsx",
        "tests/spec/runners/node/parser.ts",
        "datasets/tool.ts",
        "packages/grafeo-datasets-npm/src/index.mts",
        "datasets/tools/old.cts",
    ],
)
def test_t15_typescript_outside_the_tsconfig_include_is_a_finding(path: str) -> None:
    # A converted folder that the type check does not cover would never be type-checked.
    assert t15_found([path, "datasets/tools/build.ts"]) == [path]


def test_t15_a_declaration_file_needs_no_include() -> None:
    files = ["crates/bindings/node/index.d.ts", "crates/bindings/wasm/grafeo_wasm.d.ts"]
    assert t15_found(files) == []


def test_t15_a_double_star_matches_no_folder_and_a_star_stays_in_one() -> None:
    include = ["a/**/*.ts", "b/*.ts"]
    assert t15_found(["a/x.ts", "a/b/c/x.ts", "b/x.ts", "b/c/x.ts"], include) == [
        "b/c/x.ts"
    ]


def test_t15_the_repository_has_no_javascript_outside_the_list() -> None:
    root = SCRIPT.parents[1]
    files = subprocess.run(
        ["git", "ls-files"], cwd=root, check=True, capture_output=True, text=True
    ).stdout.splitlines()
    configs = check_policy.read_tsconfigs(root)
    assert all(config.include for config in configs), configs
    assert t15_found(files, configs=configs) == []


def test_t15_a_tsconfig_reads_past_whole_line_comments(tmp_path: Path) -> None:
    (tmp_path / "tsconfig.json").write_text(
        '{\n  "compilerOptions": {\n    // why the setting below is there\n'
        '    "strict": true\n  },\n  "include": ["a/**/*.ts"],\n  "exclude": ["a/old"]\n}\n',
        encoding="utf-8",
    )
    assert check_policy.read_tsconfig(
        tmp_path, "tsconfig.json"
    ) == check_policy.TsConfig(("a/**/*.ts",), ("a/old",))


def test_t15_a_nested_tsconfig_globs_from_its_own_folder(tmp_path: Path) -> None:
    folder = tmp_path / "tests" / "wasm"
    folder.mkdir(parents=True)
    (folder / "tsconfig.json").write_text(
        '{"extends": "../../tsconfig.json", "include": ["*.ts", "../node/*.ts"]}',
        encoding="utf-8",
    )
    assert check_policy.read_tsconfig(
        tmp_path, "tests/wasm/tsconfig.json"
    ) == check_policy.TsConfig(("tests/wasm/*.ts", "tests/node/*.ts"))


def test_t15_a_file_one_tsconfig_covers_is_covered() -> None:
    # The root config leaves the WASM runners to their own config, which covers them.
    configs = [
        check_policy.TsConfig(("datasets/**/*.ts", "tests/**/*.ts"), ("tests/wasm",)),
        check_policy.TsConfig(("tests/wasm/*.ts",)),
    ]
    files = ["datasets/a.ts", "tests/node/b.ts", "tests/wasm/c.ts"]
    assert t15_found(files, configs=configs) == []


def test_t15_an_excluded_file_no_other_tsconfig_covers_is_a_finding() -> None:
    configs = [
        check_policy.TsConfig(("tests/**/*.ts",), ("tests/wasm", "tests/x/*.ts"))
    ]
    files = ["tests/node/b.ts", "tests/wasm/c.ts", "tests/x/d.ts"]
    assert t15_found(files, configs=configs) == ["tests/wasm/c.ts", "tests/x/d.ts"]


def test_t15_a_bare_folder_include_covers_the_folder() -> None:
    configs = [check_policy.TsConfig(("datasets/tools",))]
    assert t15_found(
        ["datasets/tools/a.ts", "datasets/tools/lib/b.ts", "datasets/c.ts"],
        configs=configs,
    ) == ["datasets/c.ts"]
