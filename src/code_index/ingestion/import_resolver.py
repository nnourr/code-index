"""Resolve import statements to file paths and build a cross-file symbol table."""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from code_index.config import SUPPORTED_EXTENSIONS
from code_index.graph.models import Edge, KnowledgeGraph, Node, make_node_id
from code_index.ingestion.parser_base import ParsedImport, ParseResult


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------


@dataclass
class ResolvedImport:
    """A resolved cross-file import relationship."""

    source_file: str
    target_file: str
    imported_names: list[str] | None
    confidence: float = 1.0
    reason: str = "import-resolved"


@dataclass
class SymbolTable:
    """Tracks which symbols are available in which files via imports.

    Supports tiered symbol resolution:

    * **Tier 1** -- same-file symbol  (confidence ``1.0``)
    * **Tier 2** -- imported symbol   (confidence ``0.8``)
    * **Tier 3** -- global fuzzy      (confidence ``0.5``)
    """

    # file_path -> {local_name -> (source_file, original_name)}
    import_map: dict[str, dict[str, tuple[str, str]]] = field(default_factory=dict)
    # file_path -> set of symbol names defined in that file
    file_symbols: dict[str, set[str]] = field(default_factory=dict)
    # symbol_name -> [node_ids]  for fast global lookup
    _node_index: dict[str, list[str]] = field(default_factory=lambda: defaultdict(list))

    # internal reference to the graph for node access
    _graph: KnowledgeGraph | None = field(default=None, repr=False)

    def resolve(
        self, name: str, from_file: str
    ) -> list[tuple[str, str, float]]:
        """Resolve *name* from *from_file* using tiered resolution.

        Returns ``[(node_id, reason, confidence)]``.

        Tiers:

        1. Same-file symbols  -> confidence ``1.0``, reason ``"same-file"``
        2. Imported symbols   -> confidence ``0.8``, reason ``"import-resolved"``
        3. Global fuzzy match -> confidence ``0.5``, reason ``"fuzzy-global"``
        """
        results: list[tuple[str, str, float]] = []

        graph = self._graph
        if graph is None:
            return results

        # --- Tier 1: same-file symbols -----------------------------------
        if from_file in self.file_symbols and name in self.file_symbols[from_file]:
            # Use the node index for O(1) lookup by name, then filter by file.
            for node_id in self._node_index.get(name, []):
                node = graph.get_node(node_id)
                if node is not None and node.file_path == from_file:
                    results.append((node.id, "same-file", 1.0))
            if results:
                return results

        # --- Tier 2: imported symbols ------------------------------------
        file_imports = self.import_map.get(from_file, {})
        if name in file_imports:
            source_file, original_name = file_imports[name]
            for node_id in self._node_index.get(original_name, []):
                node = graph.get_node(node_id)
                if node is not None and node.file_path == source_file:
                    results.append((node.id, "import-resolved", 0.8))
            if results:
                return results

        # --- Tier 3: global fuzzy match ----------------------------------
        for node_id in self._node_index.get(name, []):
            node = graph.get_node(node_id)
            if node is not None:
                results.append((node.id, "fuzzy-global", 0.5))

        return results


# ---------------------------------------------------------------------------
# Symbol-table builder
# ---------------------------------------------------------------------------


def build_symbol_table(
    graph: KnowledgeGraph,
    parse_results: dict[str, ParseResult],
) -> SymbolTable:
    """Build a :class:`SymbolTable` from graph nodes and parse results."""

    file_symbols: dict[str, set[str]] = {}
    import_map: dict[str, dict[str, tuple[str, str]]] = {}
    node_index: dict[str, list[str]] = defaultdict(list)

    # Collect symbols defined in each file from graph nodes and build the
    # global node index (symbol_name -> [node_ids]).
    for node in graph.iter_nodes():
        if node.file_path is None:
            continue
        if node.label in ("File", "Folder"):
            continue
        file_symbols.setdefault(node.file_path, set()).add(node.name)
        node_index[node.name].append(node.id)

    # Build the import map from parse results.
    all_files = set(parse_results.keys())
    for file_path, result in parse_results.items():
        src = Path(file_path)
        for imp in result.imports:
            # Try to figure out the target file of this import.
            # We only record the mapping if we can resolve the target.
            target = _guess_target(imp, src, all_files)
            if target is None:
                continue

            local_map = import_map.setdefault(file_path, {})
            if imp.imported_names:
                for sym_name in imp.imported_names:
                    alias = imp.alias if imp.alias and len(imp.imported_names) == 1 else sym_name
                    local_map[alias] = (target, sym_name)
            else:
                # import of the whole module -- store under module base name
                base = imp.module_path.rsplit(".", 1)[-1]
                local_name = imp.alias if imp.alias else base
                local_map[local_name] = (target, base)

    return SymbolTable(
        import_map=import_map,
        file_symbols=file_symbols,
        _node_index=node_index,
        _graph=graph,
    )


def _guess_target(
    imp: ParsedImport, source_file: Path, all_files: set[str]
) -> str | None:
    """Quick heuristic: try to match an import to a known file path."""
    parts = imp.module_path.replace(".", "/")
    for ext in SUPPORTED_EXTENSIONS:
        candidate = parts + ext
        if candidate in all_files:
            return candidate
        # Also try as package init
        candidate_init = parts + "/__init__" + ext
        if candidate_init in all_files:
            return candidate_init
    # Also try relative path from the source directory.
    src_dir = source_file.parent
    for ext in SUPPORTED_EXTENSIONS:
        candidate = str(src_dir / (parts + ext))
        if candidate in all_files:
            return candidate
        candidate_init = str(src_dir / parts / ("__init__" + ext))
        if candidate_init in all_files:
            return candidate_init
    return None


# ---------------------------------------------------------------------------
# Top-level import resolver
# ---------------------------------------------------------------------------


def resolve_imports(
    graph: KnowledgeGraph,
    files: list[tuple[Path, str]],
    parse_results: dict[str, ParseResult],
    repo_root: Path,
) -> list[Edge]:
    """Resolve all imports across all files.  Returns ``IMPORTS`` edges."""

    all_file_strs: set[str] = set()
    for fpath, _language in files:
        all_file_strs.add(str(fpath))

    edges: list[Edge] = []
    seen_pairs: set[tuple[str, str]] = set()

    tsconfig_paths = load_tsconfig_paths(repo_root)

    for file_path, language in files:
        file_str = str(file_path)
        pr = parse_results.get(file_str)
        if pr is None:
            continue

        lang = _detect_language(file_path)

        for imp in pr.imports:
            if lang == "python":
                target = resolve_python_import(imp, file_path, all_file_strs, repo_root)
            elif lang in ("typescript", "javascript"):
                target = resolve_typescript_import(
                    imp, file_path, all_file_strs, repo_root, tsconfig_paths
                )
            else:
                continue

            if target is None:
                continue

            pair = (file_str, target)
            if pair in seen_pairs:
                continue
            seen_pairs.add(pair)

            # Build File-node IDs for source and target — must match
            # how filesystem.py creates them: make_node_id(rel_str, filename, "File", 0).
            source_node_id = make_node_id(file_str, Path(file_str).name, "File", 0)
            target_node_id = make_node_id(target, Path(target).name, "File", 0)

            # Only create the edge if both File nodes exist in the graph.
            if graph.get_node(source_node_id) is None or graph.get_node(target_node_id) is None:
                continue

            edges.append(
                Edge(
                    source_id=source_node_id,
                    target_id=target_node_id,
                    type="IMPORTS",
                    confidence=1.0,
                    reason="import-resolved",
                )
            )

    return edges


# ---------------------------------------------------------------------------
# Python import resolver
# ---------------------------------------------------------------------------


def resolve_python_import(
    import_stmt: ParsedImport,
    source_file: Path,
    all_files: set[str],
    repo_root: Path,
) -> str | None:
    """Resolve a Python import to a file path.

    - Relative: count dots, resolve relative to package.
    - Absolute: convert dots to path, try ``.py`` and ``__init__.py``.
    - Returns ``None`` for external packages.
    """

    module_path = import_stmt.module_path

    if import_stmt.is_relative:
        # Count leading dots to determine how many parent packages to traverse.
        dots = 0
        for ch in module_path:
            if ch == ".":
                dots += 1
            else:
                break
        remainder = module_path[dots:]

        # Start from the source file's directory.
        base = source_file.parent
        # Each dot beyond the first goes up one directory.
        for _ in range(dots - 1):
            base = base.parent

        if remainder:
            parts = remainder.replace(".", "/")
            candidate_base = base / parts
        else:
            candidate_base = base

        return _try_python_candidates(candidate_base, all_files)

    # Absolute import: convert dots to path segments relative to repo_root.
    parts = module_path.replace(".", "/")
    candidate_base = repo_root / parts

    return _try_python_candidates(candidate_base, all_files)


def _try_python_candidates(candidate_base: Path, all_files: set[str]) -> str | None:
    """Try ``<base>.py`` and ``<base>/__init__.py``."""
    py_file = str(candidate_base) + ".py"
    if py_file in all_files:
        return py_file

    init_file = str(candidate_base / "__init__.py")
    if init_file in all_files:
        return init_file

    return None


# ---------------------------------------------------------------------------
# TypeScript / JavaScript import resolver
# ---------------------------------------------------------------------------

_TS_EXTENSIONS = (".ts", ".tsx", ".js", ".jsx")


def resolve_typescript_import(
    import_stmt: ParsedImport,
    source_file: Path,
    all_files: set[str],
    repo_root: Path,
    tsconfig_paths: dict | None = None,
) -> str | None:
    """Resolve a TS/JS import to a file path.

    - Relative: try extensions ``.ts``, ``.tsx``, ``.js``, ``.jsx``, ``/index.*``.
    - Path aliases from ``tsconfig.json``.
    - Bare specifiers: skip (external).
    """

    specifier = import_stmt.module_path

    # --- Relative imports ------------------------------------------------
    if specifier.startswith("."):
        base = source_file.parent / specifier
        resolved = _try_ts_candidates(base, all_files)
        if resolved:
            return resolved
        return None

    # --- Path aliases from tsconfig.json ---------------------------------
    if tsconfig_paths:
        resolved = _resolve_ts_alias(specifier, tsconfig_paths, repo_root, all_files)
        if resolved:
            return resolved

    # --- Bare specifiers (external packages) -- skip ---------------------
    return None


def _try_ts_candidates(base: Path, all_files: set[str]) -> str | None:
    """Try appending TS/JS extensions and /index.* variants."""

    # Exact match (already has extension).
    base_str = str(base)
    if base_str in all_files:
        return base_str

    # Try adding extensions.
    for ext in _TS_EXTENSIONS:
        candidate = base_str + ext
        if candidate in all_files:
            return candidate

    # Try /index.* variants.
    for ext in _TS_EXTENSIONS:
        candidate = str(base / ("index" + ext))
        if candidate in all_files:
            return candidate

    return None


def _resolve_ts_alias(
    specifier: str,
    tsconfig_paths: dict,
    repo_root: Path,
    all_files: set[str],
) -> str | None:
    """Attempt to resolve *specifier* using tsconfig ``paths`` aliases."""

    for alias_pattern, target_patterns in tsconfig_paths.items():
        # Patterns like "@/*" -> ["src/*"]
        if alias_pattern.endswith("/*"):
            prefix = alias_pattern[:-2]
            if specifier.startswith(prefix + "/"):
                rest = specifier[len(prefix) + 1 :]
                for target_pattern in target_patterns:
                    if target_pattern.endswith("/*"):
                        target_base = target_pattern[:-2]
                    else:
                        target_base = target_pattern
                    candidate = repo_root / target_base / rest
                    result = _try_ts_candidates(candidate, all_files)
                    if result:
                        return result
        else:
            # Exact alias match.
            if specifier == alias_pattern:
                for target_pattern in target_patterns:
                    candidate = repo_root / target_pattern
                    result = _try_ts_candidates(candidate, all_files)
                    if result:
                        return result

    return None


# ---------------------------------------------------------------------------
# tsconfig.json loader
# ---------------------------------------------------------------------------


def load_tsconfig_paths(repo_root: Path) -> dict | None:
    """Load path aliases from ``tsconfig.json``.

    Returns the ``compilerOptions.paths`` dict or ``None``.
    """

    tsconfig_file = repo_root / "tsconfig.json"
    if not tsconfig_file.exists():
        return None

    try:
        with open(tsconfig_file, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (json.JSONDecodeError, OSError):
        return None

    compiler_options = data.get("compilerOptions", {})
    paths = compiler_options.get("paths")
    if not paths or not isinstance(paths, dict):
        return None

    return paths


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _detect_language(file_path: Path) -> str | None:
    """Return the language string for a file path based on its extension."""
    return SUPPORTED_EXTENSIONS.get(file_path.suffix)
