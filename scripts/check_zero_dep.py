#!/usr/bin/env python3
"""Zero-dependency policy checker for the Vveslin workspace.

Enforces, using only the Python 3.12 standard library:

  * root ``Cargo.toml`` declares ``version = "0.0.0"`` (when a
    ``[workspace.package]`` table is present) and has no external deps;
  * every ``crates/*/Cargo.toml`` pins ``version = "0.0.0"`` (or inherits a
    ``"0.0.0"`` workspace version) and depends *only* on internal
    ``vveslin-*`` path dependencies with no version / git / registry keys;
  * ``Cargo.lock`` (when present) contains only ``vveslin``/``vveslin-*``
    packages;
  * ``crates/*/src/lib.rs`` has ``#![forbid(unsafe_code)]`` unless the crate
    is one of the four audited FFI crates, which instead must carry
    ``#![deny(clippy::undocumented_unsafe_blocks)]``;
  * every ``.py`` file under ``python/vveslin/`` imports only stdlib or
    ``vveslin`` modules and never touches ``eval``/``exec``/``pickle``/
    ``subprocess``/``os.system``.

Exit code 0 means the policy holds, 1 means at least one violation.
"""

from __future__ import annotations

import argparse
import ast
import re
import sys
import tomllib
from pathlib import Path

EXPECTED_CRATE_COUNT = 27
WORKSPACE_VERSION = "0.0.0"

# Crates permitted to contain `unsafe` code; they must instead document it.
UNSAFE_ALLOWED_CRATES = frozenset(
    {
        "vveslin-os-sys",
        "vveslin-ffi",
        "vveslin-noodle",
        "vveslin-tensor",
    }
)

FORBID_UNSAFE = "#![forbid(unsafe_code)]"
DENY_UNDOCUMENTED = "#![deny(clippy::undocumented_unsafe_blocks)]"

# Tolerant matchers: allow arbitrary whitespace inside the attribute.
FORBID_UNSAFE_RE = re.compile(r"#!\s*\[\s*forbid\s*\(\s*unsafe_code\s*\)\s*\]")
DENY_UNDOCUMENTED_RE = re.compile(
    r"#!\s*\[\s*deny\s*\(\s*clippy\s*::\s*undocumented_unsafe_blocks\s*\)\s*\]"
)

DEP_TABLES = ("dependencies", "dev-dependencies", "build-dependencies")
FORBIDDEN_DEP_KEYS = ("version", "git", "registry", "branch", "tag", "rev")

# Names that must never be imported or referenced: eval/exec are builtins,
# pickle/subprocess are dangerous stdlib modules.
BANNED_PY_NAMES = frozenset({"eval", "exec", "pickle", "subprocess"})
BANNED_PY_MODULES = frozenset({"pickle", "subprocess"})
BANNED_PY_ATTRS = frozenset({("os", "system")})

ANSI_RED = "\033[31m"
ANSI_GREEN = "\033[32m"
ANSI_YELLOW = "\033[33m"
ANSI_RESET = "\033[0m"


class Report:
    """Collects violations and prints them as they are found."""

    def __init__(self) -> None:
        self.errors: list[str] = []
        self.checked_crates = 0
        self.checked_py = 0
        self.checked_lock = 0

    def fail(self, where: str | Path, message: str) -> None:
        entry = f"{where}: {message}"
        self.errors.append(entry)
        print(f"{ANSI_RED}FAIL{ANSI_RESET} {entry}", file=sys.stderr)

    @property
    def ok(self) -> bool:
        return not self.errors


def load_toml(path: Path, report: Report) -> dict | None:
    """Parse a TOML file, reporting (not raising) on malformed input."""
    try:
        with path.open("rb") as handle:
            return tomllib.load(handle)
    except (OSError, tomllib.TOMLDecodeError) as exc:
        report.fail(path, f"cannot parse TOML: {exc}")
        return None


def version_is_zero(value: object) -> bool:
    return isinstance(value, str) and value.strip() == WORKSPACE_VERSION


def workspace_version(root: dict | None) -> str | None:
    if not isinstance(root, dict):
        return None
    package = root.get("workspace", {}).get("package")
    if isinstance(package, dict):
        candidate = package.get("version")
        if isinstance(candidate, str):
            return candidate
    return None


def check_root_manifest(
    root_toml: Path, report: Report, *, required: bool = True
) -> str | None:
    """Validate the root manifest; return the declared workspace version."""
    if not root_toml.is_file():
        if required:
            report.fail(root_toml, "missing root Cargo.toml")
        else:
            print(f"{ANSI_YELLOW}SKIP{ANSI_RESET} Cargo.toml not present yet (--partial)")
        return None

    data = load_toml(root_toml, report)
    if data is None:
        return None

    declared = workspace_version(data)
    if declared is not None and not version_is_zero(declared):
        report.fail(
            root_toml,
            f'[workspace.package] version is {declared!r}, expected "{WORKSPACE_VERSION}"',
        )

    # Root manifests may hold [dependencies] / [workspace.dependencies];
    # any entry must still be an internal path dependency.
    for table_name in DEP_TABLES:
        table = data.get(table_name)
        if isinstance(table, dict):
            for name, spec in table.items():
                check_dep_spec(root_toml, name, spec, report)

    ws_deps = data.get("workspace", {}).get("dependencies")
    if isinstance(ws_deps, dict):
        for name, spec in ws_deps.items():
            check_dep_spec(root_toml, name, spec, report)

    return declared


def check_dep_spec(where: Path, name: str, spec: object, report: Report) -> None:
    """A dependency must be an internal `vveslin-*` path dep, nothing else."""
    if not name.startswith("vveslin-") and name != "vveslin":
        report.fail(where, f"dependency {name!r} is not an internal vveslin-* crate")
        return

    if isinstance(spec, str):
        # Bare version requirement, e.g. `vveslin-core = "1.0"`.
        report.fail(where, f"dependency {name!r} uses a version requirement {spec!r}")
        return

    if not isinstance(spec, dict):
        report.fail(where, f"dependency {name!r} has an unsupported spec {spec!r}")
        return

    if "path" not in spec:
        report.fail(where, f"dependency {name!r} is missing a `path` key")
    for key in FORBIDDEN_DEP_KEYS:
        if key in spec:
            report.fail(
                where,
                f"dependency {name!r} must not set `{key}` (found {spec[key]!r})",
            )


def crate_version_ok(package: dict, ws_version: str | None) -> tuple[bool, str]:
    """Validate the crate's version field; return (ok, explanation).

    Handles both spellings of workspace inheritance:
      * ``version = { workspace = true }``  -> nested table
      * ``version.workspace = true``        -> dotted key, same nested table
    """
    if "version" not in package:
        return False, 'missing version (need "0.0.0" or workspace inheritance)'

    version = package["version"]

    if isinstance(version, str):
        if version_is_zero(version):
            return True, ""
        return False, f'version is {version!r}, expected "{WORKSPACE_VERSION}"'

    if isinstance(version, dict):
        if version.get("workspace") is True:
            if ws_version is None:
                # No workspace version declared; cannot verify inheritance.
                return True, ""
            if version_is_zero(ws_version):
                return True, ""
            return False, f"inherits workspace version {ws_version!r}, not \"0.0.0\""
        return False, f"version table has no `workspace = true` ({version!r})"

    return False, f"unsupported version value {version!r}"


def check_crate_manifest(
    manifest: Path, crate_dir: Path, ws_version: str | None, report: Report
) -> None:
    data = load_toml(manifest, report)
    if data is None:
        return

    package = data.get("package")
    if not isinstance(package, dict):
        report.fail(manifest, "missing [package] table")
    else:
        expected_name = crate_dir.name
        declared_name = package.get("name")
        if declared_name is not None and declared_name != expected_name:
            report.fail(
                manifest,
                f"package name {declared_name!r} does not match directory {expected_name!r}",
            )

        ok, reason = crate_version_ok(package, ws_version)
        if not ok:
            report.fail(manifest, reason)

    for table_name in DEP_TABLES:
        table = data.get(table_name)
        if table is None:
            continue
        if not isinstance(table, dict):
            report.fail(manifest, f"[{table_name}] is not a table")
            continue
        for name, spec in table.items():
            check_dep_spec(manifest, name, spec, report)


def check_cargo_lock(lock_path: Path, report: Report) -> None:
    if not lock_path.is_file():
        print(f"{ANSI_YELLOW}SKIP{ANSI_RESET} Cargo.lock not present yet")
        return

    data = load_toml(lock_path, report)
    if data is None:
        return

    packages = data.get("package", [])
    if not isinstance(packages, list):
        report.fail(lock_path, "`[[package]]` entries are malformed")
        return

    for entry in packages:
        if not isinstance(entry, dict):
            report.fail(lock_path, f"malformed package entry: {entry!r}")
            continue
        name = entry.get("name")
        if not isinstance(name, str):
            report.fail(lock_path, f"package entry without a name: {entry!r}")
            continue
        if not (name.startswith("vveslin-") or name == "vveslin"):
            report.fail(lock_path, f"external package locked: {name!r}")
        report.checked_lock += 1


def check_lib_rs(crate_dir: Path, report: Report) -> None:
    lib_rs = crate_dir / "src" / "lib.rs"
    if not lib_rs.is_file():
        report.fail(lib_rs, "missing src/lib.rs")
        return

    try:
        source = lib_rs.read_text(encoding="utf-8")
    except OSError as exc:
        report.fail(lib_rs, f"cannot read file: {exc}")
        return

    crate = crate_dir.name
    if crate in UNSAFE_ALLOWED_CRATES:
        if not DENY_UNDOCUMENTED_RE.search(source):
            report.fail(lib_rs, f"missing {DENY_UNDOCUMENTED}")
    else:
        if not FORBID_UNSAFE_RE.search(source):
            report.fail(lib_rs, f"missing {FORBID_UNSAFE}")


def collect_crate_dirs(crates_root: Path) -> list[Path]:
    return sorted(
        entry
        for entry in crates_root.iterdir()
        if entry.is_dir() and (entry / "Cargo.toml").is_file()
    )


def module_is_allowed(module: str | None) -> bool:
    """A module path is allowed if it is stdlib or a vveslin module."""
    if module is None or module == "":
        return True
    root = module.split(".", 1)[0]
    if root == "vveslin":
        return True
    return root in sys.stdlib_module_names


def dotted_name(node: ast.AST) -> str | None:
    """Render an Attribute/Name chain as a dotted string."""
    parts: list[str] = []
    cursor = node
    while isinstance(cursor, ast.Attribute):
        parts.append(cursor.attr)
        cursor = cursor.value
    if isinstance(cursor, ast.Name):
        parts.append(cursor.id)
        return ".".join(reversed(parts))
    return None


def check_python_file(path: Path, report: Report) -> None:
    try:
        source = path.read_text(encoding="utf-8")
    except OSError as exc:
        report.fail(path, f"cannot read file: {exc}")
        return

    try:
        tree = ast.parse(source, filename=str(path))
    except SyntaxError as exc:
        report.fail(path, f"syntax error: {exc}")
        return

    report.checked_py += 1

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".", 1)[0]
                if root in BANNED_PY_MODULES:
                    report.fail(
                        path, f"forbidden import {alias.name!r} (line {node.lineno})"
                    )
                elif not module_is_allowed(alias.name):
                    report.fail(
                        path,
                        f"non-stdlib import {alias.name!r} (line {node.lineno})",
                    )
        elif isinstance(node, ast.ImportFrom):
            if node.level and node.level > 0:
                continue  # relative import, always fine
            root = (node.module or "").split(".", 1)[0]
            if root in BANNED_PY_MODULES:
                report.fail(
                    path,
                    f"forbidden import from {node.module!r} (line {node.lineno})",
                )
            elif not module_is_allowed(node.module):
                report.fail(
                    path,
                    f"non-stdlib import from {node.module!r} (line {node.lineno})",
                )
            for alias in node.names:
                if alias.name in BANNED_PY_NAMES:
                    combined = f"{node.module}.{alias.name}" if node.module else alias.name
                    report.fail(
                        path,
                        f"forbidden import {combined!r} (line {node.lineno})",
                    )
        elif isinstance(node, ast.Name):
            if node.id in BANNED_PY_NAMES:
                report.fail(
                    path,
                    f"forbidden name {node.id!r} used (line {node.lineno})",
                )
        elif isinstance(node, ast.Attribute):
            chain = dotted_name(node)
            if chain is None:
                continue
            if chain.split(".", 1)[0] in BANNED_PY_MODULES:
                report.fail(path, f"forbidden module {chain!r} used (line {node.lineno})")
                continue
            for head, attr in BANNED_PY_ATTRS:
                if chain == f"{head}.{attr}":
                    report.fail(
                        path,
                        f"forbidden call {chain!r} used (line {node.lineno})",
                    )


def check_python_tree(python_root: Path, report: Report) -> None:
    package_root = python_root / "vveslin"
    if not package_root.is_dir():
        print(f"{ANSI_YELLOW}SKIP{ANSI_RESET} python/vveslin/ not present")
        return
    for path in sorted(package_root.rglob("*.py")):
        check_python_file(path, report)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Enforce Vveslin's zero-dependency, safe-code policy.",
    )
    parser.add_argument(
        "--partial",
        action="store_true",
        help=(
            "allow an incomplete workspace: check whatever crates exist and "
            "exit 0 if crates/ has not been created yet"
        ),
    )
    parser.add_argument(
        "--root",
        default=None,
        help="workspace root (defaults to the parent of this script's directory)",
    )
    args = parser.parse_args(argv)

    root = Path(args.root).resolve() if args.root else Path(__file__).resolve().parent.parent
    crates_root = root / "crates"

    print(f"Checking zero-dependency policy under {root}")
    report = Report()

    ws_version = check_root_manifest(
        root / "Cargo.toml", report, required=not args.partial
    )

    if not crates_root.is_dir():
        if args.partial:
            print(f"{ANSI_YELLOW}SKIP{ANSI_RESET} crates/ does not exist yet (--partial)")
            check_cargo_lock(root / "Cargo.lock", report)
            check_python_tree(root / "python", report)
            return summarise(report)
        report.fail(crates_root, "crates/ directory is missing")
        return summarise(report)

    crate_dirs = collect_crate_dirs(crates_root)
    report.checked_crates = len(crate_dirs)

    if not args.partial and len(crate_dirs) != EXPECTED_CRATE_COUNT:
        report.fail(
            crates_root,
            f"found {len(crate_dirs)} crates, expected {EXPECTED_CRATE_COUNT}",
        )
    elif args.partial and len(crate_dirs) < EXPECTED_CRATE_COUNT:
        print(
            f"{ANSI_YELLOW}NOTE{ANSI_RESET} {len(crate_dirs)}/{EXPECTED_CRATE_COUNT} "
            "crates present (--partial)"
        )

    for crate_dir in crate_dirs:
        check_crate_manifest(crate_dir / "Cargo.toml", crate_dir, ws_version, report)
        check_lib_rs(crate_dir, report)

    check_cargo_lock(root / "Cargo.lock", report)
    check_python_tree(root / "python", report)

    return summarise(report)


def summarise(report: Report) -> int:
    if report.ok:
        print(
            f"{ANSI_GREEN}PASS{ANSI_RESET} "
            f"crates={report.checked_crates} "
            f"lock_entries={report.checked_lock} "
            f"py_files={report.checked_py} "
            "violations=0"
        )
        return 0

    print(
        f"{ANSI_RED}FAIL{ANSI_RESET} "
        f"crates={report.checked_crates} "
        f"lock_entries={report.checked_lock} "
        f"py_files={report.checked_py} "
        f"violations={len(report.errors)}",
        file=sys.stderr,
    )
    for entry in report.errors:
        print(f"  - {entry}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
