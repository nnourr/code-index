"""Tests for import resolution: Python absolute/relative, TS relative, unresolvable."""

from __future__ import annotations

from pathlib import Path

import pytest

from code_index.ingestion.import_resolver import (
    resolve_python_import,
    resolve_typescript_import,
)
from code_index.ingestion.parser_base import ParsedImport


# ---------------------------------------------------------------------------
# Python import resolution
# ---------------------------------------------------------------------------


class TestPythonAbsoluteImport:
    """Absolute imports: dots -> path segments relative to repo root."""

    def test_simple_module(self, tmp_path: Path) -> None:
        """``import utils`` -> ``<repo>/utils.py``."""
        (tmp_path / "utils.py").write_text("# utils")
        all_files = {str(tmp_path / "utils.py")}

        imp = ParsedImport(
            module_path="utils",
            imported_names=None,
            alias=None,
            is_relative=False,
            line=1,
        )
        result = resolve_python_import(
            imp, tmp_path / "main.py", all_files, tmp_path
        )
        assert result == str(tmp_path / "utils.py")

    def test_dotted_module(self, tmp_path: Path) -> None:
        """``from pkg.sub import X`` -> ``<repo>/pkg/sub.py``."""
        pkg_dir = tmp_path / "pkg"
        pkg_dir.mkdir()
        (pkg_dir / "sub.py").write_text("# sub")
        all_files = {str(pkg_dir / "sub.py")}

        imp = ParsedImport(
            module_path="pkg.sub",
            imported_names=["X"],
            alias=None,
            is_relative=False,
            line=1,
        )
        result = resolve_python_import(
            imp, tmp_path / "main.py", all_files, tmp_path
        )
        assert result == str(pkg_dir / "sub.py")

    def test_package_init(self, tmp_path: Path) -> None:
        """``import pkg`` -> ``<repo>/pkg/__init__.py``."""
        pkg_dir = tmp_path / "pkg"
        pkg_dir.mkdir()
        (pkg_dir / "__init__.py").write_text("# init")
        all_files = {str(pkg_dir / "__init__.py")}

        imp = ParsedImport(
            module_path="pkg",
            imported_names=None,
            alias=None,
            is_relative=False,
            line=1,
        )
        result = resolve_python_import(
            imp, tmp_path / "main.py", all_files, tmp_path
        )
        assert result == str(pkg_dir / "__init__.py")


class TestPythonRelativeImport:
    """Relative imports: dot-counting + path traversal."""

    def test_single_dot(self, tmp_path: Path) -> None:
        """``from .sibling import X`` resolves to sibling in same dir."""
        pkg = tmp_path / "pkg"
        pkg.mkdir()
        (pkg / "sibling.py").write_text("# sibling")
        source_file = pkg / "main.py"
        all_files = {str(pkg / "sibling.py")}

        imp = ParsedImport(
            module_path=".sibling",
            imported_names=["X"],
            alias=None,
            is_relative=True,
            line=1,
        )
        result = resolve_python_import(imp, source_file, all_files, tmp_path)
        assert result == str(pkg / "sibling.py")

    def test_double_dot(self, tmp_path: Path) -> None:
        """``from ..utils import Y`` goes up one directory."""
        pkg = tmp_path / "pkg" / "sub"
        pkg.mkdir(parents=True)
        (tmp_path / "pkg" / "utils.py").write_text("# utils")
        source_file = pkg / "mod.py"
        all_files = {str(tmp_path / "pkg" / "utils.py")}

        imp = ParsedImport(
            module_path="..utils",
            imported_names=["Y"],
            alias=None,
            is_relative=True,
            line=1,
        )
        result = resolve_python_import(imp, source_file, all_files, tmp_path)
        assert result == str(tmp_path / "pkg" / "utils.py")

    def test_bare_dot_init(self, tmp_path: Path) -> None:
        """``from . import Z`` resolves to ``__init__.py`` in same dir."""
        pkg = tmp_path / "pkg"
        pkg.mkdir()
        (pkg / "__init__.py").write_text("# init")
        source_file = pkg / "mod.py"
        all_files = {str(pkg / "__init__.py")}

        imp = ParsedImport(
            module_path=".",
            imported_names=["Z"],
            alias=None,
            is_relative=True,
            line=1,
        )
        result = resolve_python_import(imp, source_file, all_files, tmp_path)
        assert result == str(pkg / "__init__.py")


class TestPythonUnresolvable:
    """External / non-existent imports return None."""

    def test_external_package(self, tmp_path: Path) -> None:
        imp = ParsedImport(
            module_path="requests",
            imported_names=None,
            alias=None,
            is_relative=False,
            line=1,
        )
        result = resolve_python_import(
            imp, tmp_path / "main.py", set(), tmp_path
        )
        assert result is None

    def test_nonexistent_relative(self, tmp_path: Path) -> None:
        imp = ParsedImport(
            module_path=".missing",
            imported_names=["X"],
            alias=None,
            is_relative=True,
            line=1,
        )
        result = resolve_python_import(
            imp, tmp_path / "main.py", set(), tmp_path
        )
        assert result is None


# ---------------------------------------------------------------------------
# TypeScript import resolution
# ---------------------------------------------------------------------------


class TestTypeScriptRelativeImport:
    """Relative TS imports with extension probing."""

    def test_ts_extension(self, tmp_path: Path) -> None:
        """``import { X } from './utils'`` -> ``<dir>/utils.ts``."""
        (tmp_path / "utils.ts").write_text("// utils")
        all_files = {str(tmp_path / "utils.ts")}

        imp = ParsedImport(
            module_path="./utils",
            imported_names=["X"],
            alias=None,
            is_relative=True,
            line=1,
        )
        result = resolve_typescript_import(
            imp, tmp_path / "index.ts", all_files, tmp_path
        )
        assert result == str(tmp_path / "utils.ts")

    def test_index_file(self, tmp_path: Path) -> None:
        """``import { X } from './components'`` -> ``<dir>/components/index.ts``."""
        comp_dir = tmp_path / "components"
        comp_dir.mkdir()
        (comp_dir / "index.ts").write_text("// index")
        all_files = {str(comp_dir / "index.ts")}

        imp = ParsedImport(
            module_path="./components",
            imported_names=["X"],
            alias=None,
            is_relative=True,
            line=1,
        )
        result = resolve_typescript_import(
            imp, tmp_path / "app.ts", all_files, tmp_path
        )
        assert result == str(comp_dir / "index.ts")

    def test_js_extension_fallback(self, tmp_path: Path) -> None:
        """Falls back to .js if .ts not found."""
        (tmp_path / "lib.js").write_text("// lib")
        all_files = {str(tmp_path / "lib.js")}

        imp = ParsedImport(
            module_path="./lib",
            imported_names=None,
            alias=None,
            is_relative=True,
            line=1,
        )
        result = resolve_typescript_import(
            imp, tmp_path / "index.ts", all_files, tmp_path
        )
        assert result == str(tmp_path / "lib.js")


class TestTypeScriptUnresolvable:
    """Bare specifiers (external packages) return None."""

    def test_bare_specifier(self, tmp_path: Path) -> None:
        imp = ParsedImport(
            module_path="react",
            imported_names=["useState"],
            alias=None,
            is_relative=False,
            line=1,
        )
        result = resolve_typescript_import(
            imp, tmp_path / "app.ts", set(), tmp_path
        )
        assert result is None

    def test_scoped_package(self, tmp_path: Path) -> None:
        imp = ParsedImport(
            module_path="@angular/core",
            imported_names=["Component"],
            alias=None,
            is_relative=False,
            line=1,
        )
        result = resolve_typescript_import(
            imp, tmp_path / "app.ts", set(), tmp_path
        )
        assert result is None

    def test_nonexistent_relative(self, tmp_path: Path) -> None:
        imp = ParsedImport(
            module_path="./does_not_exist",
            imported_names=None,
            alias=None,
            is_relative=True,
            line=1,
        )
        result = resolve_typescript_import(
            imp, tmp_path / "index.ts", set(), tmp_path
        )
        assert result is None
