"""Python source parser built on tree-sitter-python."""

from __future__ import annotations

from pathlib import Path

import tree_sitter_python as tspython
from tree_sitter import Language, Parser, Query, QueryCursor

from code_index.ingestion.parser_base import (
    BaseParser,
    ParsedCall,
    ParsedHeritage,
    ParsedImport,
    ParsedSymbol,
    ParseResult,
)

PY_LANGUAGE = Language(tspython.language())


def _make_query(lang: Language, pattern: str) -> Query:
    """Create a tree-sitter Query using the v0.25+ constructor API."""
    return Query(lang, pattern)


class _MatchableQuery:
    """Thin wrapper giving Query objects a .matches(node) convenience method."""

    def __init__(self, lang: Language, pattern: str) -> None:
        self._query = _make_query(lang, pattern)

    def matches(self, node):
        return QueryCursor(self._query).matches(node)


# ── Tree-sitter queries ──────────────────────────────────────────────

FUNCTION_QUERY = _MatchableQuery(
    PY_LANGUAGE,
    """
    (function_definition
      name: (identifier) @fn_name
      parameters: (parameters) @fn_params
      return_type: (type)? @fn_return
      body: (block) @fn_body) @fn_def
    """,
)

CLASS_QUERY = _MatchableQuery(
    PY_LANGUAGE,
    """
    (class_definition
      name: (identifier) @cls_name
      superclasses: (argument_list)? @cls_bases
      body: (block) @cls_body) @cls_def
    """,
)

IMPORT_QUERY = _MatchableQuery(
    PY_LANGUAGE,
    """
    [
      (import_statement) @import_stmt
      (import_from_statement) @import_from_stmt
    ]
    """,
)

CALL_QUERY = _MatchableQuery(
    PY_LANGUAGE,
    """
    (call
      function: [
        (identifier) @call_name
        (attribute
          object: (_) @call_receiver
          attribute: (identifier) @call_attr)
      ]
      arguments: (argument_list) @call_args) @call_expr
    """,
)

DECORATOR_QUERY = _MatchableQuery(
    PY_LANGUAGE,
    """
    (decorator) @decorator
    """,
)


# ── Helpers ───────────────────────────────────────────────────────────


def _node_text(node, source_bytes: bytes) -> str:
    """Return the source text for a tree-sitter node."""
    return source_bytes[node.start_byte : node.end_byte].decode("utf-8")


def _extract_docstring(body_node, source_bytes: bytes) -> str | None:
    """If the first statement of *body_node* is a string literal, return it."""
    if body_node.child_count == 0:
        return None
    first = body_node.child(0)
    if first is None:
        return None
    if first.type == "expression_statement":
        expr = first.child(0)
        if expr is not None and expr.type == "string":
            raw = _node_text(expr, source_bytes)
            # Strip triple-quote delimiters
            for delim in ('"""', "'''"):
                if raw.startswith(delim) and raw.endswith(delim):
                    return raw[3:-3].strip()
            # Single-quoted string used as docstring
            if (raw.startswith('"') and raw.endswith('"')) or (
                raw.startswith("'") and raw.endswith("'")
            ):
                return raw[1:-1].strip()
            return raw
    return None


def _build_signature(
    fn_node, name_node, params_node, return_node, source_bytes: bytes
) -> str:
    """Build a human-readable signature string."""
    sig = f"def {_node_text(name_node, source_bytes)}({_node_text(params_node, source_bytes)})"
    if return_node is not None:
        sig += f" -> {_node_text(return_node, source_bytes)}"
    return sig


def _detect_all_exports(tree, source_bytes: bytes) -> set[str] | None:
    """Return the set of names in ``__all__``, or *None* if not defined."""
    # Walk top-level assignments looking for __all__ = [...]
    root = tree.root_node
    for child in root.children:
        if child.type == "expression_statement":
            expr = child.child(0)
            if expr is not None and expr.type == "assignment":
                left = expr.child_by_field_name("left")
                right = expr.child_by_field_name("right")
                if (
                    left is not None
                    and left.type == "identifier"
                    and _node_text(left, source_bytes) == "__all__"
                    and right is not None
                    and right.type == "list"
                ):
                    names: set[str] = set()
                    for el in right.children:
                        if el.type == "string":
                            raw = _node_text(el, source_bytes)
                            # Strip quotes
                            name = raw.strip("\"'")
                            if name:
                                names.add(name)
                    return names
    return None


def _count_args(args_node) -> int:
    """Count the number of arguments in a call's argument_list."""
    count = 0
    for child in args_node.children:
        if child.type not in ("(", ")", ","):
            count += 1
    return count


# ── Parser ────────────────────────────────────────────────────────────


class PythonParser(BaseParser):
    """Parse Python source files using tree-sitter."""

    def __init__(self) -> None:
        self._parser = Parser(PY_LANGUAGE)

    def get_language(self) -> str:
        return "python"

    def parse_file(self, file_path: Path, source: str) -> ParseResult:
        source_bytes = source.encode("utf-8")
        tree = self._parser.parse(source_bytes)

        all_exports = _detect_all_exports(tree, source_bytes)

        symbols = self._extract_symbols(tree, source_bytes, all_exports)
        imports = self._extract_imports(tree, source_bytes)
        calls = self._extract_calls(tree, source_bytes)
        heritage = self._extract_heritage(tree, source_bytes)

        return ParseResult(
            symbols=symbols,
            imports=imports,
            calls=calls,
            heritage=heritage,
        )

    # ── Symbol extraction ──────────────────────────────────────────

    def _extract_symbols(
        self,
        tree,
        source_bytes: bytes,
        all_exports: set[str] | None,
    ) -> list[ParsedSymbol]:
        """Extract functions and classes (including nested) from the AST."""
        root = tree.root_node
        return self._extract_symbols_from_node(root, source_bytes, all_exports, parent_name=None)

    def _extract_symbols_from_node(
        self,
        node,
        source_bytes: bytes,
        all_exports: set[str] | None,
        parent_name: str | None,
    ) -> list[ParsedSymbol]:
        symbols: list[ParsedSymbol] = []

        for child in node.children:
            if child.type == "decorated_definition":
                # The actual definition is the last child of decorated_definition
                inner = child.children[-1] if child.child_count > 0 else None
                if inner is not None and inner.type in (
                    "function_definition",
                    "class_definition",
                ):
                    sym = self._process_definition(
                        inner, source_bytes, all_exports, parent_name, decorated_node=child
                    )
                    if sym is not None:
                        symbols.append(sym)
            elif child.type == "function_definition":
                sym = self._process_definition(
                    child, source_bytes, all_exports, parent_name
                )
                if sym is not None:
                    symbols.append(sym)
            elif child.type == "class_definition":
                sym = self._process_definition(
                    child, source_bytes, all_exports, parent_name
                )
                if sym is not None:
                    symbols.append(sym)

        return symbols

    def _process_definition(
        self,
        node,
        source_bytes: bytes,
        all_exports: set[str] | None,
        parent_name: str | None,
        decorated_node=None,
    ) -> ParsedSymbol | None:
        name_node = node.child_by_field_name("name")
        if name_node is None:
            return None
        name = _node_text(name_node, source_bytes)

        # Determine kind
        if node.type == "class_definition":
            kind = "Class"
        elif parent_name is not None and node.type == "function_definition":
            kind = "Method"
        else:
            kind = "Function"

        # Use decorated_node span if available, otherwise the definition node
        outer = decorated_node if decorated_node is not None else node
        start_line = outer.start_point[0] + 1
        end_line = outer.end_point[0] + 1
        content = _node_text(outer, source_bytes)

        # Signature
        signature: str | None = None
        if node.type == "function_definition":
            params_node = node.child_by_field_name("parameters")
            return_node = node.child_by_field_name("return_type")
            if params_node is not None:
                signature = _build_signature(node, name_node, params_node, return_node, source_bytes)

        # Docstring
        body_node = node.child_by_field_name("body")
        docstring: str | None = None
        if body_node is not None:
            docstring = _extract_docstring(body_node, source_bytes)

        # Export detection
        if all_exports is not None:
            is_exported = name in all_exports
        else:
            is_exported = not name.startswith("_")

        # Recurse for children (nested classes/functions, methods)
        children: list[ParsedSymbol] = []
        if body_node is not None:
            children = self._extract_symbols_from_node(
                body_node, source_bytes, all_exports, parent_name=name
            )

        return ParsedSymbol(
            name=name,
            kind=kind,
            start_line=start_line,
            end_line=end_line,
            signature=signature,
            docstring=docstring,
            content=content,
            is_exported=is_exported,
            parent_name=parent_name,
            children=children,
        )

    # ── Import extraction ──────────────────────────────────────────

    def _extract_imports(self, tree, source_bytes: bytes) -> list[ParsedImport]:
        imports: list[ParsedImport] = []
        matches = IMPORT_QUERY.matches(tree.root_node)

        for _pattern_idx, captures in matches:
            for capture_name, nodes in captures.items():
                for stmt_node in nodes:
                    if capture_name == "import_stmt":
                        imports.extend(self._parse_import_stmt(stmt_node, source_bytes))
                    elif capture_name == "import_from_stmt":
                        imports.extend(self._parse_import_from_stmt(stmt_node, source_bytes))

        return imports

    def _parse_import_stmt(self, node, source_bytes: bytes) -> list[ParsedImport]:
        """Parse ``import foo, bar as baz``."""
        results: list[ParsedImport] = []
        line = node.start_point[0] + 1

        for child in node.children:
            if child.type == "dotted_name":
                module = _node_text(child, source_bytes)
                results.append(
                    ParsedImport(
                        module_path=module,
                        imported_names=None,
                        alias=None,
                        is_relative=False,
                        line=line,
                    )
                )
            elif child.type == "aliased_import":
                dotted = child.child_by_field_name("name")
                alias_node = child.child_by_field_name("alias")
                if dotted is not None:
                    module = _node_text(dotted, source_bytes)
                    alias = _node_text(alias_node, source_bytes) if alias_node else None
                    results.append(
                        ParsedImport(
                            module_path=module,
                            imported_names=None,
                            alias=alias,
                            is_relative=False,
                            line=line,
                        )
                    )

        return results

    def _parse_import_from_stmt(self, node, source_bytes: bytes) -> list[ParsedImport]:
        """Parse ``from .foo import bar, baz as qux``."""
        line = node.start_point[0] + 1

        # Determine module path and relativity.
        module_name_node = node.child_by_field_name("module_name")
        is_relative = False
        module_path = ""

        # Count leading dots for relative imports.
        for child in node.children:
            if child.type == "relative_import":
                is_relative = True
                module_path = _node_text(child, source_bytes)
                break
            if child.type == "dotted_name":
                module_path = _node_text(child, source_bytes)
                break

        if module_name_node is not None:
            module_path = _node_text(module_name_node, source_bytes)
            # Check for leading dots in siblings
            for child in node.children:
                if child.type == "import_prefix":
                    prefix = _node_text(child, source_bytes)
                    is_relative = len(prefix.strip()) > 0 or "." in prefix
                    module_path = prefix + module_path
                    break

        # If no module name, check for dots alone (from . import X)
        if not module_path:
            for child in node.children:
                text = _node_text(child, source_bytes)
                if child.type == "import_prefix" or text.startswith("."):
                    is_relative = True
                    module_path = text
                    break

        # Detect relative: any path starting with "."
        if module_path.startswith("."):
            is_relative = True

        # Collect imported names.
        imported_names: list[str] = []
        alias: str | None = None

        for child in node.children:
            if child.type == "dotted_name" and child != module_name_node:
                imported_names.append(_node_text(child, source_bytes))
            elif child.type == "aliased_import":
                name_node = child.child_by_field_name("name")
                alias_node = child.child_by_field_name("alias")
                if name_node is not None:
                    imported_names.append(_node_text(name_node, source_bytes))
                if alias_node is not None:
                    alias = _node_text(alias_node, source_bytes)
            elif child.type == "wildcard_import":
                imported_names.append("*")

        return [
            ParsedImport(
                module_path=module_path,
                imported_names=imported_names if imported_names else None,
                alias=alias,
                is_relative=is_relative,
                line=line,
            )
        ]

    # ── Call extraction ────────────────────────────────────────────

    def _extract_calls(self, tree, source_bytes: bytes) -> list[ParsedCall]:
        calls: list[ParsedCall] = []
        matches = CALL_QUERY.matches(tree.root_node)

        for _pattern_idx, captures in matches:
            call_name: str | None = None
            receiver: str | None = None
            args_node = None

            for capture_name, nodes in captures.items():
                for n in nodes:
                    if capture_name == "call_name":
                        call_name = _node_text(n, source_bytes)
                    elif capture_name == "call_attr":
                        call_name = _node_text(n, source_bytes)
                    elif capture_name == "call_receiver":
                        receiver = _node_text(n, source_bytes)
                    elif capture_name == "call_args":
                        args_node = n

            if call_name is not None:
                line = captures.get("call_expr", [None])
                call_node = line[0] if line else None
                line_num = (call_node.start_point[0] + 1) if call_node else 0
                arg_count = _count_args(args_node) if args_node else 0

                calls.append(
                    ParsedCall(
                        callee_name=call_name,
                        receiver=receiver,
                        line=line_num,
                        arg_count=arg_count,
                    )
                )

        return calls

    # ── Heritage extraction ────────────────────────────────────────

    def _extract_heritage(self, tree, source_bytes: bytes) -> list[ParsedHeritage]:
        heritage: list[ParsedHeritage] = []
        matches = CLASS_QUERY.matches(tree.root_node)

        for _pattern_idx, captures in matches:
            cls_name: str | None = None
            bases_node = None

            for capture_name, nodes in captures.items():
                for n in nodes:
                    if capture_name == "cls_name":
                        cls_name = _node_text(n, source_bytes)
                    elif capture_name == "cls_bases":
                        bases_node = n

            if cls_name is not None and bases_node is not None:
                for child in bases_node.children:
                    if child.type in ("identifier", "dotted_name", "attribute"):
                        parent_name = _node_text(child, source_bytes)
                        heritage.append(
                            ParsedHeritage(
                                child_name=cls_name,
                                parent_name=parent_name,
                                kind="extends",
                            )
                        )

        return heritage
