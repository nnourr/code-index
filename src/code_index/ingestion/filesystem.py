"""Filesystem discovery: walk a repo, respect .gitignore, produce File/Folder nodes."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

import pathspec

from code_index.config import EdgeType, SUPPORTED_EXTENSIONS
from code_index.graph.models import Edge, Node, make_node_id

# Directories that are always skipped regardless of .gitignore.
_ALWAYS_SKIP_DIRS: set[str] = {
    ".git",
    ".code-index",
    ".gitnexus",
    "node_modules",
    "__pycache__",
    "dist",
    "build",
}

# Fallback test patterns when no config is found.
_DEFAULT_TEST_DIR_NAMES: set[str] = {
    "tests",
    "test",
    "__tests__",
    "e2e",
    "spec",
    "specs",
    "fixtures",
}

_DEFAULT_TEST_FILE_RE = re.compile(
    r"("
    r"^test_.*\.py$"        # pytest: test_foo.py
    r"|.*_test\.py$"        # pytest: foo_test.py
    r"|^conftest\.py$"      # pytest fixtures
    r"|.*\.test\.[jt]sx?$"  # jest: foo.test.ts
    r"|.*\.spec\.[jt]sx?$"  # jest: foo.spec.ts
    r"|.*\.stories\.[jt]sx?$"  # storybook
    r")",
    re.IGNORECASE,
)


def _load_ignore_patterns(repo_root: Path) -> pathspec.PathSpec:
    """Load .gitignore and .code-indexignore patterns from *repo_root*."""
    lines: list[str] = []
    for name in (".gitignore", ".code-indexignore"):
        ignore_file = repo_root / name
        if ignore_file.is_file():
            lines.extend(ignore_file.read_text(encoding="utf-8").splitlines())
    return pathspec.PathSpec.from_lines("gitwildmatch", lines)


def _detect_test_patterns(repo_root: Path) -> tuple[set[str], re.Pattern | None]:
    """Read pytest/jest/vitest configs to discover test directories and file patterns.

    Returns ``(test_dirs, test_file_regex)``.
    """
    test_dirs: set[str] = set()
    file_patterns: list[str] = []

    # ── pytest ────────────────────────────────────────────────────
    _read_pytest_config(repo_root, test_dirs)

    # ── jest / vitest ─────────────────────────────────────────────
    _read_jest_config(repo_root, test_dirs, file_patterns)

    # Also check subdirectories (monorepo apps)
    for child in repo_root.iterdir():
        if child.is_dir() and not child.name.startswith(".") and child.name not in _ALWAYS_SKIP_DIRS:
            _read_jest_config(child, test_dirs, file_patterns)

    # If nothing was found, use defaults
    if not test_dirs and not file_patterns:
        return _DEFAULT_TEST_DIR_NAMES, _DEFAULT_TEST_FILE_RE

    # Merge discovered dirs with known defaults that exist on disk
    for d in _DEFAULT_TEST_DIR_NAMES:
        if (repo_root / d).is_dir():
            test_dirs.add(d)

    # Build combined regex
    if file_patterns:
        combined = "|".join(f"({p})" for p in file_patterns)
        try:
            test_re = re.compile(combined, re.IGNORECASE)
        except re.error:
            test_re = _DEFAULT_TEST_FILE_RE
    else:
        test_re = _DEFAULT_TEST_FILE_RE

    return test_dirs, test_re


def _read_pytest_config(repo_root: Path, test_dirs: set[str]) -> None:
    """Extract test directories from pyproject.toml, pytest.ini, or setup.cfg.

    NOTE: pytest ``testpaths`` specifies *where pytest searches for tests*, not
    that the entire directory is tests. We only add a testpath as a test_dir if
    the directory name itself looks test-like (e.g. "tests", "test").  We always
    add ``norecursedirs`` entries, as those are explicitly excluded by the project.
    """
    # pyproject.toml
    pyproject = repo_root / "pyproject.toml"
    if pyproject.is_file():
        try:
            import tomllib
        except ModuleNotFoundError:
            try:
                import tomli as tomllib  # type: ignore[no-redef]
            except ModuleNotFoundError:
                tomllib = None

        if tomllib:
            try:
                data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
                pytest_opts = data.get("tool", {}).get("pytest", {}).get("ini_options", {})
                # testpaths: only add if the leaf dir name is test-like
                for tp in pytest_opts.get("testpaths", []):
                    leaf = Path(tp).name
                    if leaf in _DEFAULT_TEST_DIR_NAMES:
                        test_dirs.add(tp)
                    # Also check for /tests/ subdirectories within the testpath
                    tp_path = repo_root / tp
                    if tp_path.is_dir():
                        for child in tp_path.iterdir():
                            if child.is_dir() and child.name in _DEFAULT_TEST_DIR_NAMES:
                                test_dirs.add(str(Path(tp) / child.name))
                # norecursedirs: always add
                for nr in pytest_opts.get("norecursedirs", []):
                    test_dirs.add(nr)
            except Exception:
                pass

    # pytest.ini
    ini = repo_root / "pytest.ini"
    if ini.is_file():
        try:
            for line in ini.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if line.startswith("testpaths"):
                    _, _, val = line.partition("=")
                    for part in val.strip().split():
                        test_dirs.add(part)
        except Exception:
            pass

    # setup.cfg [tool:pytest]
    setup_cfg = repo_root / "setup.cfg"
    if setup_cfg.is_file():
        try:
            in_section = False
            for line in setup_cfg.read_text(encoding="utf-8").splitlines():
                if line.strip() == "[tool:pytest]":
                    in_section = True
                    continue
                if in_section and line.startswith("["):
                    break
                if in_section and line.strip().startswith("testpaths"):
                    _, _, val = line.partition("=")
                    for part in val.strip().split():
                        test_dirs.add(part)
        except Exception:
            pass


def _read_jest_config(search_dir: Path, test_dirs: set[str], file_patterns: list[str]) -> None:
    """Extract test patterns from jest.config.js/ts or package.json."""
    # package.json jest section
    pkg = search_dir / "package.json"
    if pkg.is_file():
        try:
            data = json.loads(pkg.read_text(encoding="utf-8"))
            jest = data.get("jest", {})
            for m in jest.get("testMatch", []):
                # Convert jest glob to something useful
                # e.g. "**/__tests__/**/*.[jt]s?(x)" -> __tests__ dir
                if "__tests__" in m:
                    test_dirs.add("__tests__")
                if ".test." in m:
                    file_patterns.append(r".*\.test\.[jt]sx?$")
                if ".spec." in m:
                    file_patterns.append(r".*\.spec\.[jt]sx?$")
            for p in jest.get("testPathIgnorePatterns", []):
                # <rootDir>/e2e/ -> e2e
                clean = p.replace("<rootDir>/", "").rstrip("/")
                if clean and clean != "node_modules":
                    test_dirs.add(clean)
        except Exception:
            pass

    # jest.config.js/ts — look for testPathIgnorePatterns
    for name in ("jest.config.js", "jest.config.ts", "jest.config.mjs"):
        cfg = search_dir / name
        if cfg.is_file():
            try:
                text = cfg.read_text(encoding="utf-8")
                # Extract testPathIgnorePatterns entries
                for m in re.finditer(r'testPathIgnorePatterns.*?\[([^\]]+)\]', text, re.DOTALL):
                    for item in re.findall(r'"([^"]+)"|\'([^\']+)\'', m.group(1)):
                        val = item[0] or item[1]
                        clean = val.replace("<rootDir>/", "").rstrip("/")
                        if clean and clean != "node_modules":
                            test_dirs.add(clean)
                # Also check for e2e dirs
                if "/e2e/" in text or "'e2e'" in text:
                    test_dirs.add("e2e")
            except Exception:
                pass

    # vitest.config.ts
    for name in ("vitest.config.ts", "vitest.config.js"):
        cfg = search_dir / name
        if cfg.is_file():
            try:
                text = cfg.read_text(encoding="utf-8")
                if "include" in text:
                    for m in re.findall(r'["\']([^"\']*\.(?:test|spec)\.[^"\']+)["\']', text):
                        file_patterns.append(m.replace("**/*", ".*").replace("*", ".*"))
            except Exception:
                pass


def _is_test_file(rel_path: str, test_dirs: set[str], test_file_re: re.Pattern) -> bool:
    """Return True if *rel_path* is a test file."""
    parts = Path(rel_path).parts

    # Check if any path component is a known test directory
    for part in parts:
        if part in test_dirs:
            return True

    # Check filename against test patterns
    filename = parts[-1] if parts else ""
    if test_file_re.search(filename):
        return True

    return False


def discover_files(
    repo_root: Path,
    extensions: dict[str, str] | None = None,
    include_tests: bool = False,
) -> list[tuple[Path, str]]:
    """Walk *repo_root*, respect .gitignore, return ``[(absolute_path, language)]``.

    Parameters
    ----------
    repo_root:
        Absolute path to the repository root.
    extensions:
        Mapping of file extension (e.g. ``".py"``) to language name.
        Defaults to :data:`code_index.config.SUPPORTED_EXTENSIONS`.
    include_tests:
        If False (default), test files are excluded based on pytest/jest/vitest
        config and common naming conventions.
    """
    if extensions is None:
        extensions = SUPPORTED_EXTENSIONS

    spec = _load_ignore_patterns(repo_root)

    test_dirs: set[str] = set()
    test_file_re = _DEFAULT_TEST_FILE_RE
    if not include_tests:
        test_dirs, test_file_re = _detect_test_patterns(repo_root)

    result: list[tuple[Path, str]] = []

    for dirpath_str, dirnames, filenames in os.walk(repo_root):
        # Prune hidden dirs and well-known junk directories in-place so
        # os.walk never descends into them.
        dirnames[:] = [
            d
            for d in dirnames
            if not d.startswith(".") and d not in _ALWAYS_SKIP_DIRS
        ]

        dir_path = Path(dirpath_str)
        rel_dir = dir_path.relative_to(repo_root)

        # Also prune directories matched by .gitignore patterns.
        dirnames[:] = [
            d
            for d in dirnames
            if not spec.match_file(str(rel_dir / d) + "/")
        ]

        # Prune test directories
        if not include_tests:
            dirnames[:] = [
                d for d in dirnames
                if d not in test_dirs
            ]

        for fname in filenames:
            ext = os.path.splitext(fname)[1]
            if ext not in extensions:
                continue

            abs_path = dir_path / fname
            rel_path = abs_path.relative_to(repo_root)
            rel_str = str(rel_path)

            if spec.match_file(rel_str):
                continue

            # Skip test files
            if not include_tests and _is_test_file(rel_str, test_dirs, test_file_re):
                continue

            result.append((abs_path, extensions[ext]))

    result.sort(key=lambda t: t[0])
    return result


def create_file_folder_nodes(
    repo_root: Path,
    files: list[tuple[Path, str]],
) -> tuple[list[Node], list[Edge]]:
    """Create File and Folder :class:`Node` objects plus CONTAINS edges.

    Returns ``(nodes, edges)`` where:
    * One *File* node per source file (paths stored relative to *repo_root*).
    * One *Folder* node per directory that (transitively) contains at least one
      source file.
    * CONTAINS edges: Folder -> File, Folder -> child Folder.
    """
    nodes: list[Node] = []
    edges: list[Edge] = []
    folder_ids: dict[str, str] = {}  # relative folder string -> node id

    def _ensure_folder(rel_folder: Path) -> str:
        """Return the node id for *rel_folder*, creating it (and ancestors) if needed."""
        key = str(rel_folder)
        if key in folder_ids:
            return folder_ids[key]

        node_id = make_node_id(key, rel_folder.name or ".", "Folder", 0)
        folder_ids[key] = node_id
        nodes.append(
            Node(
                id=node_id,
                name=rel_folder.name or ".",
                label="Folder",
                file_path=key,
            )
        )

        # Ensure parent folder exists and create CONTAINS edge.
        parent = rel_folder.parent
        if parent != rel_folder:  # not the root "."
            parent_id = _ensure_folder(parent)
            edges.append(
                Edge(source_id=parent_id, target_id=node_id, type=EdgeType.CONTAINS)
            )

        return node_id

    for abs_path, language in files:
        rel_path = abs_path.relative_to(repo_root)
        rel_str = str(rel_path)

        file_id = make_node_id(rel_str, rel_path.name, "File", 0)
        nodes.append(
            Node(
                id=file_id,
                name=rel_path.name,
                label="File",
                file_path=rel_str,
                language=language,
            )
        )

        # Ensure parent folder node and add CONTAINS edge.
        folder_id = _ensure_folder(rel_path.parent)
        edges.append(
            Edge(source_id=folder_id, target_id=file_id, type=EdgeType.CONTAINS)
        )

    return nodes, edges
