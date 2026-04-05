"""Abstract base parser and common dataclasses shared by all language parsers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path

from tree_sitter import Language, Query, QueryCursor


@dataclass
class ParsedSymbol:
    """A symbol (function, class, method, interface, ...) extracted from source."""

    name: str
    kind: str  # Function, Class, Method, Interface, Enum, ...
    start_line: int
    end_line: int
    signature: str | None
    docstring: str | None
    content: str
    is_exported: bool
    parent_name: str | None
    children: list[ParsedSymbol] = field(default_factory=list)


@dataclass
class ParsedImport:
    """An import statement."""

    module_path: str
    imported_names: list[str] | None
    alias: str | None
    is_relative: bool
    line: int


@dataclass
class ParsedCall:
    """A function/method call site."""

    callee_name: str
    receiver: str | None
    line: int
    arg_count: int


@dataclass
class ParsedHeritage:
    """An inheritance / implementation relationship."""

    child_name: str
    parent_name: str
    kind: str  # "extends" or "implements"


@dataclass
class ParseResult:
    """Aggregated parse output for a single source file."""

    symbols: list[ParsedSymbol] = field(default_factory=list)
    imports: list[ParsedImport] = field(default_factory=list)
    calls: list[ParsedCall] = field(default_factory=list)
    heritage: list[ParsedHeritage] = field(default_factory=list)


# ── Shared utilities ─────────────────────────────────────────────────


class MatchableQuery:
    """Thin wrapper giving Query objects a .matches(node) convenience method."""

    def __init__(self, lang: Language, pattern: str) -> None:
        self._query = Query(lang, pattern)

    def matches(self, node):
        return QueryCursor(self._query).matches(node)


def node_text(node, source_bytes: bytes) -> str:
    """Return the source text for a tree-sitter node."""
    return source_bytes[node.start_byte : node.end_byte].decode("utf-8")


def count_call_args(args_node) -> int:
    """Count the number of arguments in a call's argument list node."""
    count = 0
    for child in args_node.children:
        if child.type not in ("(", ")", ","):
            count += 1
    return count


def extract_calls_from_matches(
    query: MatchableQuery, root_node, source_bytes: bytes
) -> list[ParsedCall]:
    """Extract call sites from tree-sitter query matches.

    Shared by Python and TypeScript parsers — both use the same capture
    names: ``call_name``, ``call_attr``, ``call_receiver``, ``call_args``,
    ``call_expr``.
    """
    calls: list[ParsedCall] = []

    for _pattern_idx, captures in query.matches(root_node):
        call_name: str | None = None
        receiver: str | None = None
        args_node = None

        for capture_name, nodes in captures.items():
            for n in nodes:
                if capture_name == "call_name":
                    call_name = node_text(n, source_bytes)
                elif capture_name == "call_attr":
                    call_name = node_text(n, source_bytes)
                elif capture_name == "call_receiver":
                    receiver = node_text(n, source_bytes)
                elif capture_name == "call_args":
                    args_node = n

        if call_name is not None:
            call_expr_nodes = captures.get("call_expr", [])
            call_node = call_expr_nodes[0] if call_expr_nodes else None
            line_num = (call_node.start_point[0] + 1) if call_node else 0
            arg_count = count_call_args(args_node) if args_node else 0

            calls.append(
                ParsedCall(
                    callee_name=call_name,
                    receiver=receiver,
                    line=line_num,
                    arg_count=arg_count,
                )
            )

    return calls


# ── Base parser ──────────────────────────────────────────────────────


class BaseParser(ABC):
    """Language-specific parser interface."""

    @abstractmethod
    def parse_file(self, file_path: Path, source: str) -> ParseResult:
        """Parse *source* and return structured results."""
        ...

    @abstractmethod
    def get_language(self) -> str:
        """Return the language identifier (e.g. ``'python'``, ``'typescript'``)."""
        ...
