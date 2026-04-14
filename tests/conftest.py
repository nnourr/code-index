"""Shared pytest fixtures for code-index tests."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from code_index.graph.models import Edge, KnowledgeGraph, Node, make_node_id
from code_index.storage.db import IndexDatabase

# ---------------------------------------------------------------------------
# Path fixtures
# ---------------------------------------------------------------------------

FIXTURES_DIR = Path(__file__).parent / "fixtures"


@pytest.fixture()
def sample_python_dir() -> Path:
    """Path to the sample Python fixture directory."""
    return FIXTURES_DIR / "sample_python"


@pytest.fixture()
def sample_typescript_dir() -> Path:
    """Path to the sample TypeScript fixture directory."""
    return FIXTURES_DIR / "sample_typescript"


# ---------------------------------------------------------------------------
# Graph fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def empty_graph() -> KnowledgeGraph:
    """An empty in-memory knowledge graph."""
    return KnowledgeGraph()


@pytest.fixture()
def populated_graph() -> KnowledgeGraph:
    """A knowledge graph pre-populated with a few nodes and edges."""
    graph = KnowledgeGraph()

    n1 = Node(
        id=make_node_id("src/main.py", "main", "Function", 1),
        name="main",
        label="Function",
        file_path="src/main.py",
        start_line=1,
        end_line=10,
        language="python",
        is_exported=True,
    )
    n2 = Node(
        id=make_node_id("src/main.py", "helper", "Function", 12),
        name="helper",
        label="Function",
        file_path="src/main.py",
        start_line=12,
        end_line=20,
        language="python",
        is_exported=False,
    )
    n3 = Node(
        id=make_node_id("src/utils.py", "format_output", "Function", 1),
        name="format_output",
        label="Function",
        file_path="src/utils.py",
        start_line=1,
        end_line=5,
        language="python",
        is_exported=True,
    )

    graph.add_node(n1)
    graph.add_node(n2)
    graph.add_node(n3)

    e1 = Edge(source_id=n1.id, target_id=n2.id, type="CALLS")
    e2 = Edge(source_id=n1.id, target_id=n3.id, type="IMPORTS")
    graph.add_edge(e1)
    graph.add_edge(e2)

    return graph


# ---------------------------------------------------------------------------
# Database fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def tmp_db(tmp_path: Path) -> IndexDatabase:
    """A temporary SQLite-backed IndexDatabase (auto-initialised, auto-closed)."""
    db = IndexDatabase(tmp_path / "test.db")
    db.initialize()
    yield db  # type: ignore[misc]
    db.close()
