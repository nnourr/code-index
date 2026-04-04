"""TypeScript/JavaScript source parser built on tree-sitter-typescript."""

from __future__ import annotations

from pathlib import Path

import tree_sitter_javascript as tsjavascript
import tree_sitter_typescript as tstypescript
from tree_sitter import Language, Parser, Query, QueryCursor

from code_index.ingestion.parser_base import (
    BaseParser,
    ParsedCall,
    ParsedHeritage,
    ParsedImport,
    ParsedSymbol,
    ParseResult,
)

TS_LANGUAGE = Language(tstypescript.language_typescript())
JS_LANGUAGE = Language(tsjavascript.language())


class _MatchableQuery:
    """Thin wrapper giving Query objects a .matches(node) convenience method."""

    def __init__(self, lang: Language, pattern: str) -> None:
        self._query = Query(lang, pattern)

    def matches(self, node):
        return QueryCursor(self._query).matches(node)


# ── Tree-sitter queries (TypeScript) ────────────────────────────────

FUNCTION_QUERY_TS = _MatchableQuery(
    TS_LANGUAGE,
    """
    [
      (function_declaration
        name: (identifier) @fn_name
        parameters: (formal_parameters) @fn_params
        return_type: (type_annotation)? @fn_return
        body: (statement_block) @fn_body) @fn_def

      (lexical_declaration
        (variable_declarator
          name: (identifier) @arrow_name
          value: (arrow_function
            parameters: (formal_parameters) @arrow_params
            return_type: (type_annotation)? @arrow_return
            body: (_) @arrow_body) @arrow_fn)) @arrow_decl
    ]
    """,
)

CLASS_QUERY_TS = _MatchableQuery(
    TS_LANGUAGE,
    """
    (class_declaration
      name: (type_identifier) @cls_name
      (class_heritage)? @cls_heritage
      body: (class_body) @cls_body) @cls_def
    """,
)

INTERFACE_QUERY_TS = _MatchableQuery(
    TS_LANGUAGE,
    """
    (interface_declaration
      name: (type_identifier) @iface_name
      body: (interface_body) @iface_body) @iface_def
    """,
)

IMPORT_QUERY_TS = _MatchableQuery(
    TS_LANGUAGE,
    """
    (import_statement
      (import_clause)? @import_clause
      source: (string) @import_source) @import_stmt
    """,
)

EXPORT_QUERY_TS = _MatchableQuery(
    TS_LANGUAGE,
    """
    (export_statement) @export_stmt
    """,
)

CALL_QUERY_TS = _MatchableQuery(
    TS_LANGUAGE,
    """
    (call_expression
      function: [
        (identifier) @call_name
        (member_expression
          object: (_) @call_receiver
          property: (property_identifier) @call_attr)
      ]
      arguments: (arguments) @call_args) @call_expr
    """,
)

ENUM_QUERY_TS = _MatchableQuery(
    TS_LANGUAGE,
    """
    (enum_declaration
      name: (identifier) @enum_name
      body: (enum_body) @enum_body) @enum_def
    """,
)

TYPE_ALIAS_QUERY_TS = _MatchableQuery(
    TS_LANGUAGE,
    """
    (type_alias_declaration
      name: (type_identifier) @type_name
      value: (_) @type_value) @type_def
    """,
)

# ── Tree-sitter queries (JavaScript) ────────────────────────────────

FUNCTION_QUERY_JS = _MatchableQuery(
    JS_LANGUAGE,
    """
    [
      (function_declaration
        name: (identifier) @fn_name
        parameters: (formal_parameters) @fn_params
        body: (statement_block) @fn_body) @fn_def

      (lexical_declaration
        (variable_declarator
          name: (identifier) @arrow_name
          value: (arrow_function
            parameters: (formal_parameters) @arrow_params
            body: (_) @arrow_body) @arrow_fn)) @arrow_decl
    ]
    """,
)

CLASS_QUERY_JS = _MatchableQuery(
    JS_LANGUAGE,
    """
    (class_declaration
      name: (identifier) @cls_name
      (class_heritage)? @cls_heritage
      body: (class_body) @cls_body) @cls_def
    """,
)

IMPORT_QUERY_JS = _MatchableQuery(
    JS_LANGUAGE,
    """
    (import_statement
      (import_clause)? @import_clause
      source: (string) @import_source) @import_stmt
    """,
)

EXPORT_QUERY_JS = _MatchableQuery(
    JS_LANGUAGE,
    """
    (export_statement) @export_stmt
    """,
)

CALL_QUERY_JS = _MatchableQuery(
    JS_LANGUAGE,
    """
    (call_expression
      function: [
        (identifier) @call_name
        (member_expression
          object: (_) @call_receiver
          property: (property_identifier) @call_attr)
      ]
      arguments: (arguments) @call_args) @call_expr
    """,
)


# ── Helpers ──────────────────────────────────────────────────────────


def _node_text(node, source_bytes: bytes) -> str:
    """Return the source text for a tree-sitter node."""
    return source_bytes[node.start_byte : node.end_byte].decode("utf-8")


def _extract_jsdoc(node, source_bytes: bytes) -> str | None:
    """Return the JSDoc comment immediately preceding *node*, if any.

    Also checks the parent's prev_named_sibling when *node* is wrapped
    inside an ``export_statement``.
    """
    # Check the node itself, then fall back to its export_statement parent
    candidates = [node]
    if node.parent is not None and node.parent.type == "export_statement":
        candidates.append(node.parent)

    for candidate in candidates:
        prev = candidate.prev_named_sibling
        if prev is not None and prev.type == "comment":
            text = _node_text(prev, source_bytes)
            if text.startswith("/**"):
                # Strip the /** ... */ delimiters
                inner = text[3:]
                if inner.endswith("*/"):
                    inner = inner[:-2]
                # Clean up leading * on each line
                lines = inner.split("\n")
                cleaned: list[str] = []
                for line in lines:
                    stripped = line.strip()
                    if stripped.startswith("* "):
                        cleaned.append(stripped[2:])
                    elif stripped.startswith("*"):
                        cleaned.append(stripped[1:].strip())
                    else:
                        cleaned.append(stripped)
                return "\n".join(cleaned).strip()
    return None


def _build_ts_signature(
    name: str, params_text: str, return_text: str | None, is_arrow: bool = False
) -> str:
    """Build a human-readable signature string for TS/JS functions."""
    if is_arrow:
        sig = f"const {name} = ({params_text})"
    else:
        sig = f"function {name}({params_text})"
    if return_text is not None:
        sig += f"{return_text}"
    return sig


def _detect_exports(tree, source_bytes: bytes, export_query) -> set[str]:
    """Return the set of names that appear in export statements."""
    exported: set[str] = set()
    matches = export_query.matches(tree.root_node)

    for _pattern_idx, captures in matches:
        for _capture_name, nodes in captures.items():
            for node in nodes:
                text = _node_text(node, source_bytes)
                # export default X
                if "export default" in text:
                    exported.add("default")
                # module.exports = X
                if "module.exports" in text:
                    exported.add("module.exports")
                # Walk children for named exports
                for child in node.children:
                    if child.type in (
                        "function_declaration",
                        "class_declaration",
                        "lexical_declaration",
                        "variable_declaration",
                        "interface_declaration",
                        "enum_declaration",
                        "type_alias_declaration",
                    ):
                        name_node = child.child_by_field_name("name")
                        if name_node is not None:
                            exported.add(_node_text(name_node, source_bytes))
                        # For lexical_declaration, dig into variable_declarator
                        if child.type in ("lexical_declaration", "variable_declaration"):
                            for vc in child.children:
                                if vc.type == "variable_declarator":
                                    vn = vc.child_by_field_name("name")
                                    if vn is not None:
                                        exported.add(_node_text(vn, source_bytes))
                    elif child.type == "export_clause":
                        # export { A, B as C }
                        for spec in child.children:
                            if spec.type == "export_specifier":
                                name_child = spec.child_by_field_name("name")
                                if name_child is not None:
                                    exported.add(_node_text(name_child, source_bytes))

    # Also detect top-level `export` keyword on declarations
    root = tree.root_node
    for child in root.children:
        if child.type == "export_statement":
            for inner in child.children:
                if inner.type in (
                    "function_declaration",
                    "class_declaration",
                    "lexical_declaration",
                    "variable_declaration",
                    "interface_declaration",
                    "enum_declaration",
                    "type_alias_declaration",
                ):
                    name_node = inner.child_by_field_name("name")
                    if name_node is not None:
                        exported.add(_node_text(name_node, source_bytes))
                    if inner.type in ("lexical_declaration", "variable_declaration"):
                        for vc in inner.children:
                            if vc.type == "variable_declarator":
                                vn = vc.child_by_field_name("name")
                                if vn is not None:
                                    exported.add(_node_text(vn, source_bytes))

    return exported


def _is_exported_node(node, source_bytes: bytes) -> bool:
    """Check if a node's parent is an export_statement."""
    parent = node.parent
    if parent is not None and parent.type == "export_statement":
        return True
    return False


def _count_args(args_node) -> int:
    """Count the number of arguments in a call's arguments node."""
    count = 0
    for child in args_node.children:
        if child.type not in ("(", ")", ","):
            count += 1
    return count


def _parse_class_heritage(heritage_node, source_bytes: bytes) -> list[tuple[str, str]]:
    """Parse class_heritage node, returning list of (parent_name, kind) tuples.

    *kind* is ``"extends"`` or ``"implements"``.
    """
    results: list[tuple[str, str]] = []
    if heritage_node is None:
        return results

    def _extract_name(node) -> str | None:
        """Extract the base name from an identifier-like node."""
        if node.type in ("identifier", "type_identifier", "member_expression"):
            return _node_text(node, source_bytes)
        if node.type == "generic_type":
            name_child = node.child(0)
            if name_child is not None:
                return _node_text(name_child, source_bytes)
        return None

    for child in heritage_node.children:
        # tree-sitter-typescript >=0.23 wraps in extends_clause / implements_clause
        if child.type == "extends_clause":
            for inner in child.children:
                name = _extract_name(inner)
                if name is not None:
                    results.append((name, "extends"))
        elif child.type == "implements_clause":
            for inner in child.children:
                name = _extract_name(inner)
                if name is not None:
                    results.append((name, "implements"))
        else:
            # Fallback for older grammar versions: direct children
            text = _node_text(child, source_bytes)
            if text == "extends":
                pass  # handled by clause above
            elif text == "implements":
                pass
            else:
                name = _extract_name(child)
                if name is not None:
                    results.append((name, "extends"))

    return results


def _detect_language_from_extension(file_path: Path) -> str:
    """Auto-detect language based on file extension."""
    ext = file_path.suffix.lower()
    if ext in (".ts", ".tsx"):
        return "typescript"
    if ext in (".js", ".jsx", ".mjs", ".cjs"):
        return "javascript"
    return "typescript"


# ── Parser ───────────────────────────────────────────────────────────


class TypeScriptParser(BaseParser):
    """Parse TypeScript and JavaScript source files using tree-sitter."""

    def __init__(self, language: str = "typescript") -> None:
        self._language_name = language
        if language == "javascript":
            self._ts_language = JS_LANGUAGE
            self._function_query = FUNCTION_QUERY_JS
            self._class_query = CLASS_QUERY_JS
            self._interface_query = None
            self._import_query = IMPORT_QUERY_JS
            self._export_query = EXPORT_QUERY_JS
            self._call_query = CALL_QUERY_JS
            self._enum_query = None
            self._type_alias_query = None
        else:
            self._ts_language = TS_LANGUAGE
            self._function_query = FUNCTION_QUERY_TS
            self._class_query = CLASS_QUERY_TS
            self._interface_query = INTERFACE_QUERY_TS
            self._import_query = IMPORT_QUERY_TS
            self._export_query = EXPORT_QUERY_TS
            self._call_query = CALL_QUERY_TS
            self._enum_query = ENUM_QUERY_TS
            self._type_alias_query = TYPE_ALIAS_QUERY_TS

        self._parser = Parser(self._ts_language)

    def get_language(self) -> str:
        return self._language_name

    def parse_file(self, file_path: Path, source: str) -> ParseResult:
        # Auto-detect language from file extension if needed
        detected = _detect_language_from_extension(file_path)
        if detected != self._language_name:
            parser = TypeScriptParser(language=detected)
            return parser.parse_file(file_path, source)

        source_bytes = source.encode("utf-8")
        tree = self._parser.parse(source_bytes)

        exported_names = _detect_exports(tree, source_bytes, self._export_query)

        symbols = self._extract_symbols(tree, source_bytes, exported_names)
        imports = self._extract_imports(tree, source_bytes)
        calls = self._extract_calls(tree, source_bytes)
        heritage = self._extract_heritage(tree, source_bytes)

        return ParseResult(
            symbols=symbols,
            imports=imports,
            calls=calls,
            heritage=heritage,
        )

    # ── Symbol extraction ─────────────────────────────────────────

    def _extract_symbols(
        self,
        tree,
        source_bytes: bytes,
        exported_names: set[str],
    ) -> list[ParsedSymbol]:
        """Extract functions, classes, interfaces, enums, and type aliases."""
        root = tree.root_node
        symbols: list[ParsedSymbol] = []

        symbols.extend(self._extract_functions(root, source_bytes, exported_names))
        symbols.extend(self._extract_classes(root, source_bytes, exported_names))

        if self._interface_query is not None:
            symbols.extend(self._extract_interfaces(root, source_bytes, exported_names))
        if self._enum_query is not None:
            symbols.extend(self._extract_enums(root, source_bytes, exported_names))
        if self._type_alias_query is not None:
            symbols.extend(self._extract_type_aliases(root, source_bytes, exported_names))

        return symbols

    def _extract_functions(
        self,
        root_node,
        source_bytes: bytes,
        exported_names: set[str],
    ) -> list[ParsedSymbol]:
        symbols: list[ParsedSymbol] = []
        matches = self._function_query.matches(root_node)

        for _pattern_idx, captures in matches:
            # Regular function declarations
            fn_name_nodes = captures.get("fn_name", [])
            fn_params_nodes = captures.get("fn_params", [])
            fn_return_nodes = captures.get("fn_return", [])
            fn_def_nodes = captures.get("fn_def", [])
            fn_body_nodes = captures.get("fn_body", [])

            if fn_name_nodes and fn_def_nodes:
                name = _node_text(fn_name_nodes[0], source_bytes)
                params_text = _node_text(fn_params_nodes[0], source_bytes) if fn_params_nodes else "()"
                # Strip enclosing parens for signature display
                if params_text.startswith("(") and params_text.endswith(")"):
                    params_text = params_text[1:-1]
                return_text = _node_text(fn_return_nodes[0], source_bytes) if fn_return_nodes else None

                def_node = fn_def_nodes[0]
                start_line = def_node.start_point[0] + 1
                end_line = def_node.end_point[0] + 1
                content = _node_text(def_node, source_bytes)
                docstring = _extract_jsdoc(def_node, source_bytes)
                is_exported = name in exported_names or _is_exported_node(def_node, source_bytes)
                signature = _build_ts_signature(name, params_text, return_text)

                # Extract methods from function body (not typical, but for consistency)
                children: list[ParsedSymbol] = []

                symbols.append(
                    ParsedSymbol(
                        name=name,
                        kind="Function",
                        start_line=start_line,
                        end_line=end_line,
                        signature=signature,
                        docstring=docstring,
                        content=content,
                        is_exported=is_exported,
                        parent_name=None,
                        children=children,
                    )
                )
                continue

            # Arrow functions assigned to variables
            arrow_name_nodes = captures.get("arrow_name", [])
            arrow_params_nodes = captures.get("arrow_params", [])
            arrow_return_nodes = captures.get("arrow_return", [])
            arrow_decl_nodes = captures.get("arrow_decl", [])

            if arrow_name_nodes and arrow_decl_nodes:
                name = _node_text(arrow_name_nodes[0], source_bytes)
                params_text = _node_text(arrow_params_nodes[0], source_bytes) if arrow_params_nodes else "()"
                if params_text.startswith("(") and params_text.endswith(")"):
                    params_text = params_text[1:-1]
                return_text = _node_text(arrow_return_nodes[0], source_bytes) if arrow_return_nodes else None

                decl_node = arrow_decl_nodes[0]
                start_line = decl_node.start_point[0] + 1
                end_line = decl_node.end_point[0] + 1
                content = _node_text(decl_node, source_bytes)
                docstring = _extract_jsdoc(decl_node, source_bytes)
                is_exported = name in exported_names or _is_exported_node(decl_node, source_bytes)
                signature = _build_ts_signature(name, params_text, return_text, is_arrow=True)

                symbols.append(
                    ParsedSymbol(
                        name=name,
                        kind="Function",
                        start_line=start_line,
                        end_line=end_line,
                        signature=signature,
                        docstring=docstring,
                        content=content,
                        is_exported=is_exported,
                        parent_name=None,
                        children=[],
                    )
                )

        return symbols

    def _extract_classes(
        self,
        root_node,
        source_bytes: bytes,
        exported_names: set[str],
    ) -> list[ParsedSymbol]:
        symbols: list[ParsedSymbol] = []
        matches = self._class_query.matches(root_node)

        for _pattern_idx, captures in matches:
            cls_name_nodes = captures.get("cls_name", [])
            cls_body_nodes = captures.get("cls_body", [])
            cls_def_nodes = captures.get("cls_def", [])

            if not cls_name_nodes or not cls_def_nodes:
                continue

            name = _node_text(cls_name_nodes[0], source_bytes)
            def_node = cls_def_nodes[0]
            start_line = def_node.start_point[0] + 1
            end_line = def_node.end_point[0] + 1
            content = _node_text(def_node, source_bytes)
            docstring = _extract_jsdoc(def_node, source_bytes)
            is_exported = name in exported_names or _is_exported_node(def_node, source_bytes)

            # Extract methods from class body
            children: list[ParsedSymbol] = []
            if cls_body_nodes:
                children = self._extract_methods(cls_body_nodes[0], source_bytes, name)

            symbols.append(
                ParsedSymbol(
                    name=name,
                    kind="Class",
                    start_line=start_line,
                    end_line=end_line,
                    signature=None,
                    docstring=docstring,
                    content=content,
                    is_exported=is_exported,
                    parent_name=None,
                    children=children,
                )
            )

        return symbols

    def _extract_methods(
        self,
        class_body_node,
        source_bytes: bytes,
        class_name: str,
    ) -> list[ParsedSymbol]:
        """Extract method definitions from a class body."""
        methods: list[ParsedSymbol] = []

        for child in class_body_node.children:
            if child.type == "method_definition":
                name_node = child.child_by_field_name("name")
                params_node = child.child_by_field_name("parameters")
                if name_node is None:
                    continue

                name = _node_text(name_node, source_bytes)
                params_text = ""
                if params_node is not None:
                    params_text = _node_text(params_node, source_bytes)
                    if params_text.startswith("(") and params_text.endswith(")"):
                        params_text = params_text[1:-1]

                return_node = child.child_by_field_name("return_type")
                return_text = _node_text(return_node, source_bytes) if return_node else None

                start_line = child.start_point[0] + 1
                end_line = child.end_point[0] + 1
                content = _node_text(child, source_bytes)
                docstring = _extract_jsdoc(child, source_bytes)
                signature = f"{name}({params_text})"
                if return_text is not None:
                    signature += f"{return_text}"

                methods.append(
                    ParsedSymbol(
                        name=name,
                        kind="Method",
                        start_line=start_line,
                        end_line=end_line,
                        signature=signature,
                        docstring=docstring,
                        content=content,
                        is_exported=True,
                        parent_name=class_name,
                        children=[],
                    )
                )

        return methods

    def _extract_interfaces(
        self,
        root_node,
        source_bytes: bytes,
        exported_names: set[str],
    ) -> list[ParsedSymbol]:
        symbols: list[ParsedSymbol] = []
        assert self._interface_query is not None
        matches = self._interface_query.matches(root_node)

        for _pattern_idx, captures in matches:
            iface_name_nodes = captures.get("iface_name", [])
            iface_def_nodes = captures.get("iface_def", [])

            if not iface_name_nodes or not iface_def_nodes:
                continue

            name = _node_text(iface_name_nodes[0], source_bytes)
            def_node = iface_def_nodes[0]
            start_line = def_node.start_point[0] + 1
            end_line = def_node.end_point[0] + 1
            content = _node_text(def_node, source_bytes)
            docstring = _extract_jsdoc(def_node, source_bytes)
            is_exported = name in exported_names or _is_exported_node(def_node, source_bytes)

            symbols.append(
                ParsedSymbol(
                    name=name,
                    kind="Interface",
                    start_line=start_line,
                    end_line=end_line,
                    signature=None,
                    docstring=docstring,
                    content=content,
                    is_exported=is_exported,
                    parent_name=None,
                    children=[],
                )
            )

        return symbols

    def _extract_enums(
        self,
        root_node,
        source_bytes: bytes,
        exported_names: set[str],
    ) -> list[ParsedSymbol]:
        symbols: list[ParsedSymbol] = []
        assert self._enum_query is not None
        matches = self._enum_query.matches(root_node)

        for _pattern_idx, captures in matches:
            enum_name_nodes = captures.get("enum_name", [])
            enum_def_nodes = captures.get("enum_def", [])

            if not enum_name_nodes or not enum_def_nodes:
                continue

            name = _node_text(enum_name_nodes[0], source_bytes)
            def_node = enum_def_nodes[0]
            start_line = def_node.start_point[0] + 1
            end_line = def_node.end_point[0] + 1
            content = _node_text(def_node, source_bytes)
            docstring = _extract_jsdoc(def_node, source_bytes)
            is_exported = name in exported_names or _is_exported_node(def_node, source_bytes)

            symbols.append(
                ParsedSymbol(
                    name=name,
                    kind="Enum",
                    start_line=start_line,
                    end_line=end_line,
                    signature=None,
                    docstring=docstring,
                    content=content,
                    is_exported=is_exported,
                    parent_name=None,
                    children=[],
                )
            )

        return symbols

    def _extract_type_aliases(
        self,
        root_node,
        source_bytes: bytes,
        exported_names: set[str],
    ) -> list[ParsedSymbol]:
        symbols: list[ParsedSymbol] = []
        assert self._type_alias_query is not None
        matches = self._type_alias_query.matches(root_node)

        for _pattern_idx, captures in matches:
            type_name_nodes = captures.get("type_name", [])
            type_def_nodes = captures.get("type_def", [])

            if not type_name_nodes or not type_def_nodes:
                continue

            name = _node_text(type_name_nodes[0], source_bytes)
            def_node = type_def_nodes[0]
            start_line = def_node.start_point[0] + 1
            end_line = def_node.end_point[0] + 1
            content = _node_text(def_node, source_bytes)
            docstring = _extract_jsdoc(def_node, source_bytes)
            is_exported = name in exported_names or _is_exported_node(def_node, source_bytes)

            symbols.append(
                ParsedSymbol(
                    name=name,
                    kind="Interface",
                    start_line=start_line,
                    end_line=end_line,
                    signature=None,
                    docstring=docstring,
                    content=content,
                    is_exported=is_exported,
                    parent_name=None,
                    children=[],
                )
            )

        return symbols

    # ── Import extraction ─────────────────────────────────────────

    def _extract_imports(self, tree, source_bytes: bytes) -> list[ParsedImport]:
        imports: list[ParsedImport] = []
        matches = self._import_query.matches(tree.root_node)

        for _pattern_idx, captures in matches:
            import_source_nodes = captures.get("import_source", [])
            import_clause_nodes = captures.get("import_clause", [])
            import_stmt_nodes = captures.get("import_stmt", [])

            if not import_source_nodes:
                continue

            source_text = _node_text(import_source_nodes[0], source_bytes)
            # Strip quotes from module path
            module_path = source_text.strip("\"'`")
            is_relative = module_path.startswith(".")
            line = import_stmt_nodes[0].start_point[0] + 1 if import_stmt_nodes else 0

            imported_names: list[str] = []
            alias: str | None = None

            if import_clause_nodes:
                clause_node = import_clause_nodes[0]
                self._collect_import_names(clause_node, source_bytes, imported_names)

            imports.append(
                ParsedImport(
                    module_path=module_path,
                    imported_names=imported_names if imported_names else None,
                    alias=alias,
                    is_relative=is_relative,
                    line=line,
                )
            )

        # Also detect require() calls as imports
        self._extract_require_imports(tree, source_bytes, imports)

        return imports

    def _collect_import_names(
        self, node, source_bytes: bytes, names: list[str]
    ) -> None:
        """Recursively collect imported names from an import_clause subtree."""
        if node.type == "identifier":
            names.append(_node_text(node, source_bytes))
        elif node.type == "import_specifier":
            name_node = node.child_by_field_name("name")
            if name_node is not None:
                names.append(_node_text(name_node, source_bytes))
        elif node.type == "namespace_import":
            # import * as foo
            for child in node.children:
                if child.type == "identifier":
                    names.append(f"* as {_node_text(child, source_bytes)}")
                    break
        else:
            for child in node.children:
                self._collect_import_names(child, source_bytes, names)

    def _extract_require_imports(
        self, tree, source_bytes: bytes, imports: list[ParsedImport]
    ) -> None:
        """Detect CommonJS require() calls and add them as imports."""
        call_matches = self._call_query.matches(tree.root_node)

        for _pattern_idx, captures in call_matches:
            call_name_nodes = captures.get("call_name", [])
            call_args_nodes = captures.get("call_args", [])
            call_expr_nodes = captures.get("call_expr", [])

            if not call_name_nodes:
                continue

            name = _node_text(call_name_nodes[0], source_bytes)
            if name != "require" or not call_args_nodes:
                continue

            args_node = call_args_nodes[0]
            # Get the first string argument
            for child in args_node.children:
                if child.type == "string":
                    module_path = _node_text(child, source_bytes).strip("\"'`")
                    line = call_expr_nodes[0].start_point[0] + 1 if call_expr_nodes else 0
                    imports.append(
                        ParsedImport(
                            module_path=module_path,
                            imported_names=None,
                            alias=None,
                            is_relative=module_path.startswith("."),
                            line=line,
                        )
                    )
                    break

    # ── Call extraction ───────────────────────────────────────────

    def _extract_calls(self, tree, source_bytes: bytes) -> list[ParsedCall]:
        calls: list[ParsedCall] = []
        matches = self._call_query.matches(tree.root_node)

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
                call_expr_nodes = captures.get("call_expr", [])
                call_node = call_expr_nodes[0] if call_expr_nodes else None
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

    # ── Heritage extraction ───────────────────────────────────────

    def _extract_heritage(self, tree, source_bytes: bytes) -> list[ParsedHeritage]:
        heritage: list[ParsedHeritage] = []
        matches = self._class_query.matches(tree.root_node)

        for _pattern_idx, captures in matches:
            cls_name_nodes = captures.get("cls_name", [])
            cls_heritage_nodes = captures.get("cls_heritage", [])

            if not cls_name_nodes:
                continue

            cls_name = _node_text(cls_name_nodes[0], source_bytes)

            if cls_heritage_nodes:
                pairs = _parse_class_heritage(cls_heritage_nodes[0], source_bytes)
                for parent_name, kind in pairs:
                    heritage.append(
                        ParsedHeritage(
                            child_name=cls_name,
                            parent_name=parent_name,
                            kind=kind,
                        )
                    )

        # Also extract interface heritage (extends)
        if self._interface_query is not None:
            iface_matches = self._interface_query.matches(tree.root_node)
            for _pattern_idx, captures in iface_matches:
                iface_name_nodes = captures.get("iface_name", [])
                iface_def_nodes = captures.get("iface_def", [])

                if not iface_name_nodes or not iface_def_nodes:
                    continue

                iface_name = _node_text(iface_name_nodes[0], source_bytes)
                def_node = iface_def_nodes[0]

                # Look for extends clause in the interface declaration
                for child in def_node.children:
                    if child.type == "extends_type_clause":
                        for type_child in child.children:
                            if type_child.type in ("type_identifier", "generic_type", "member_expression"):
                                if type_child.type == "generic_type":
                                    base = type_child.child(0)
                                    if base is not None:
                                        heritage.append(
                                            ParsedHeritage(
                                                child_name=iface_name,
                                                parent_name=_node_text(base, source_bytes),
                                                kind="extends",
                                            )
                                        )
                                else:
                                    heritage.append(
                                        ParsedHeritage(
                                            child_name=iface_name,
                                            parent_name=_node_text(type_child, source_bytes),
                                            kind="extends",
                                        )
                                    )

        return heritage
