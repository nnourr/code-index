"""Abstract base parser and common dataclasses shared by all language parsers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path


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
