"""Tests for Python and TypeScript parsers against fixture files."""

from __future__ import annotations

from pathlib import Path

import pytest

from code_index.ingestion.python_parser import PythonParser

# Check if the tree-sitter Query API is compatible (older versions have .matches())
try:
    from code_index.ingestion.python_parser import IMPORT_QUERY

    _HAS_QUERY_MATCHES = hasattr(IMPORT_QUERY, "matches")
except (ImportError, AttributeError):
    _HAS_QUERY_MATCHES = False

_skip_py_parser = pytest.mark.skipif(
    not _HAS_QUERY_MATCHES,
    reason="tree-sitter Query.matches() API not available in installed version",
)

try:
    from code_index.ingestion.typescript_parser import TypeScriptParser

    _HAS_TS_PARSER = True
except (ImportError, AttributeError):
    TypeScriptParser = None  # type: ignore[assignment,misc]
    _HAS_TS_PARSER = False

_skip_ts = pytest.mark.skipif(
    not _HAS_TS_PARSER,
    reason="tree-sitter-typescript not available or incompatible",
)


# ---------------------------------------------------------------------------
# Python parser
# ---------------------------------------------------------------------------


@_skip_py_parser
class TestPythonParserUtils:
    """Parse sample_python/utils.py and verify extracted symbols."""

    @pytest.fixture(autouse=True)
    def parse(self, sample_python_dir: Path) -> None:
        parser = PythonParser()
        source_path = sample_python_dir / "utils.py"
        source = source_path.read_text()
        self.result = parser.parse_file(source_path, source)

    def test_symbol_count(self) -> None:
        # helper_function, format_output, _internal_helper
        assert len(self.result.symbols) >= 3

    def test_function_names(self) -> None:
        names = {s.name for s in self.result.symbols}
        assert "helper_function" in names
        assert "format_output" in names
        assert "_internal_helper" in names

    def test_all_symbols_are_functions(self) -> None:
        for s in self.result.symbols:
            assert s.kind == "Function"

    def test_export_detection_via_all(self) -> None:
        by_name = {s.name: s for s in self.result.symbols}
        # __all__ = ["helper_function", "format_output"]
        assert by_name["helper_function"].is_exported is True
        assert by_name["format_output"].is_exported is True
        assert by_name["_internal_helper"].is_exported is False

    def test_docstrings_extracted(self) -> None:
        by_name = {s.name: s for s in self.result.symbols}
        assert by_name["helper_function"].docstring is not None
        assert "Process input" in by_name["helper_function"].docstring

    def test_signatures_present(self) -> None:
        by_name = {s.name: s for s in self.result.symbols}
        sig = by_name["helper_function"].signature
        assert sig is not None
        assert "input_str" in sig


@_skip_py_parser
class TestPythonParserModels:
    """Parse sample_python/models.py and verify classes, methods, heritage."""

    @pytest.fixture(autouse=True)
    def parse(self, sample_python_dir: Path) -> None:
        parser = PythonParser()
        source_path = sample_python_dir / "models.py"
        source = source_path.read_text()
        self.result = parser.parse_file(source_path, source)

    def test_classes_found(self) -> None:
        class_names = {s.name for s in self.result.symbols if s.kind == "Class"}
        assert "BaseModel" in class_names
        assert "UserModel" in class_names

    def test_methods_nested(self) -> None:
        user_model = next(s for s in self.result.symbols if s.name == "UserModel")
        method_names = {c.name for c in user_model.children}
        assert "validate" in method_names

    def test_heritage_extracted(self) -> None:
        assert len(self.result.heritage) >= 1
        parents = {h.parent_name for h in self.result.heritage}
        # UserModel extends BaseModel, possibly also ABC
        assert "BaseModel" in parents or "ABC" in parents

    def test_heritage_child_name(self) -> None:
        user_heritage = [h for h in self.result.heritage if h.child_name == "UserModel"]
        assert len(user_heritage) >= 1


@_skip_py_parser
class TestPythonParserMain:
    """Parse sample_python/main.py and verify imports and calls."""

    @pytest.fixture(autouse=True)
    def parse(self, sample_python_dir: Path) -> None:
        parser = PythonParser()
        source_path = sample_python_dir / "main.py"
        source = source_path.read_text()
        self.result = parser.parse_file(source_path, source)

    def test_imports_found(self) -> None:
        assert len(self.result.imports) >= 2

    def test_import_module_paths(self) -> None:
        modules = {imp.module_path for imp in self.result.imports}
        assert "utils" in modules
        assert "models" in modules

    def test_imported_names(self) -> None:
        all_imported = set()
        for imp in self.result.imports:
            if imp.imported_names:
                all_imported.update(imp.imported_names)
        assert "helper_function" in all_imported
        assert "UserModel" in all_imported

    def test_calls_extracted(self) -> None:
        assert len(self.result.calls) >= 1
        callee_names = {c.callee_name for c in self.result.calls}
        assert "helper_function" in callee_names

    def test_method_calls(self) -> None:
        method_calls = {c.callee_name for c in self.result.calls if c.receiver}
        assert "validate" in method_calls

    def test_symbols_found(self) -> None:
        # main function
        names = {s.name for s in self.result.symbols}
        assert "main" in names


# ---------------------------------------------------------------------------
# TypeScript parser
# ---------------------------------------------------------------------------


@_skip_ts
class TestTypeScriptParserUtils:
    """Parse sample_typescript/utils.ts."""

    @pytest.fixture(autouse=True)
    def parse(self, sample_typescript_dir: Path) -> None:
        parser = TypeScriptParser("typescript")
        source_path = sample_typescript_dir / "utils.ts"
        source = source_path.read_text()
        self.result = parser.parse_file(source_path, source)

    def test_function_symbols(self) -> None:
        names = {s.name for s in self.result.symbols}
        assert "helperFunction" in names
        assert "formatOutput" in names

    def test_function_kinds(self) -> None:
        for s in self.result.symbols:
            assert s.kind == "Function"

    def test_export_detected(self) -> None:
        by_name = {s.name: s for s in self.result.symbols}
        assert by_name["helperFunction"].is_exported is True
        assert by_name["formatOutput"].is_exported is True

    def test_jsdoc_extracted(self) -> None:
        by_name = {s.name: s for s in self.result.symbols}
        doc = by_name["helperFunction"].docstring
        assert doc is not None
        assert "Process input" in doc

    def test_signatures_present(self) -> None:
        by_name = {s.name: s for s in self.result.symbols}
        sig = by_name["helperFunction"].signature
        assert sig is not None
        assert "input" in sig


@_skip_ts
class TestTypeScriptParserModels:
    """Parse sample_typescript/models.ts."""

    @pytest.fixture(autouse=True)
    def parse(self, sample_typescript_dir: Path) -> None:
        parser = TypeScriptParser("typescript")
        source_path = sample_typescript_dir / "models.ts"
        source = source_path.read_text()
        self.result = parser.parse_file(source_path, source)

    def test_classes_found(self) -> None:
        class_names = {s.name for s in self.result.symbols if s.kind == "Class"}
        assert "BaseModel" in class_names
        assert "UserModel" in class_names

    def test_interface_found(self) -> None:
        iface_names = {s.name for s in self.result.symbols if s.kind == "Interface"}
        assert "Validatable" in iface_names

    def test_heritage_extends(self) -> None:
        extends = [h for h in self.result.heritage if h.kind == "extends"]
        parent_names = {h.parent_name for h in extends}
        assert "BaseModel" in parent_names

    def test_heritage_implements(self) -> None:
        implements = [h for h in self.result.heritage if h.kind == "implements"]
        parent_names = {h.parent_name for h in implements}
        assert "Validatable" in parent_names

    def test_heritage_child_is_usermodel(self) -> None:
        user_heritage = [h for h in self.result.heritage if h.child_name == "UserModel"]
        assert len(user_heritage) >= 2  # extends BaseModel + implements Validatable

    def test_methods_nested(self) -> None:
        user_model = next(
            (s for s in self.result.symbols if s.name == "UserModel"), None
        )
        assert user_model is not None
        method_names = {c.name for c in user_model.children}
        assert "validate" in method_names


@_skip_ts
class TestTypeScriptParserIndex:
    """Parse sample_typescript/index.ts for imports and calls."""

    @pytest.fixture(autouse=True)
    def parse(self, sample_typescript_dir: Path) -> None:
        parser = TypeScriptParser("typescript")
        source_path = sample_typescript_dir / "index.ts"
        source = source_path.read_text()
        self.result = parser.parse_file(source_path, source)

    def test_imports_found(self) -> None:
        assert len(self.result.imports) >= 2

    def test_relative_imports(self) -> None:
        relative = [imp for imp in self.result.imports if imp.is_relative]
        assert len(relative) >= 2

    def test_import_module_paths(self) -> None:
        modules = {imp.module_path for imp in self.result.imports}
        assert "./utils" in modules
        assert "./models" in modules

    def test_imported_names(self) -> None:
        all_imported = set()
        for imp in self.result.imports:
            if imp.imported_names:
                all_imported.update(imp.imported_names)
        assert "helperFunction" in all_imported
        assert "UserModel" in all_imported

    def test_calls_extracted(self) -> None:
        callee_names = {c.callee_name for c in self.result.calls}
        assert "helperFunction" in callee_names

    def test_exported_function(self) -> None:
        names = {s.name for s in self.result.symbols}
        assert "main" in names
        main_sym = next(s for s in self.result.symbols if s.name == "main")
        assert main_sym.is_exported is True


@_skip_ts
class TestTypeScriptParserTypes:
    """Parse sample_typescript/types.ts for interface and type alias."""

    @pytest.fixture(autouse=True)
    def parse(self, sample_typescript_dir: Path) -> None:
        parser = TypeScriptParser("typescript")
        source_path = sample_typescript_dir / "types.ts"
        source = source_path.read_text()
        self.result = parser.parse_file(source_path, source)

    def test_interface_found(self) -> None:
        names = {s.name for s in self.result.symbols}
        assert "Config" in names

    def test_type_alias_found(self) -> None:
        names = {s.name for s in self.result.symbols}
        assert "Result" in names

    def test_all_exported(self) -> None:
        for s in self.result.symbols:
            assert s.is_exported is True
