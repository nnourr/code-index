"""Tests for code_index.graph.models and code_index.storage.db round-trip."""

from __future__ import annotations

from pathlib import Path

import pytest

from code_index.graph.models import Edge, KnowledgeGraph, Node, make_node_id
from code_index.storage.db import IndexDatabase


# ---------------------------------------------------------------------------
# KnowledgeGraph -- add / get / iterate
# ---------------------------------------------------------------------------


class TestKnowledgeGraphBasics:
    def test_add_and_get_node(self, empty_graph: KnowledgeGraph) -> None:
        node = Node(id="n1", name="foo", label="Function")
        empty_graph.add_node(node)
        assert empty_graph.get_node("n1") is node
        assert empty_graph.node_count == 1

    def test_get_missing_node_returns_none(self, empty_graph: KnowledgeGraph) -> None:
        assert empty_graph.get_node("nonexistent") is None

    def test_add_node_replaces_existing(self, empty_graph: KnowledgeGraph) -> None:
        n1 = Node(id="n1", name="foo", label="Function")
        n2 = Node(id="n1", name="bar", label="Class")
        empty_graph.add_node(n1)
        empty_graph.add_node(n2)
        assert empty_graph.node_count == 1
        assert empty_graph.get_node("n1").name == "bar"

    def test_iter_nodes(self, populated_graph: KnowledgeGraph) -> None:
        names = {n.name for n in populated_graph.iter_nodes()}
        assert names == {"main", "helper", "format_output"}

    def test_iter_edges(self, populated_graph: KnowledgeGraph) -> None:
        types = [e.type for e in populated_graph.iter_edges()]
        assert sorted(types) == ["CALLS", "IMPORTS"]

    def test_node_count_and_edge_count(self, populated_graph: KnowledgeGraph) -> None:
        assert populated_graph.node_count == 3
        assert populated_graph.edge_count == 2


# ---------------------------------------------------------------------------
# Edge indexing
# ---------------------------------------------------------------------------


class TestEdgeIndexing:
    def test_edges_by_source(self, populated_graph: KnowledgeGraph) -> None:
        main_id = make_node_id("src/main.py", "main", "Function", 1)
        edges = populated_graph.get_edges_from(main_id)
        assert len(edges) == 2

    def test_edges_by_target(self, populated_graph: KnowledgeGraph) -> None:
        helper_id = make_node_id("src/main.py", "helper", "Function", 12)
        edges = populated_graph.get_edges_to(helper_id)
        assert len(edges) == 1
        assert edges[0].type == "CALLS"

    def test_edges_by_type(self, populated_graph: KnowledgeGraph) -> None:
        calls = populated_graph.get_edges_by_type("CALLS")
        assert len(calls) == 1
        imports = populated_graph.get_edges_by_type("IMPORTS")
        assert len(imports) == 1

    def test_edges_by_type_missing(self, populated_graph: KnowledgeGraph) -> None:
        assert populated_graph.get_edges_by_type("EXTENDS") == []


# ---------------------------------------------------------------------------
# remove_nodes_by_file
# ---------------------------------------------------------------------------


class TestRemoveNodesByFile:
    def test_removes_nodes_and_edges(self, populated_graph: KnowledgeGraph) -> None:
        removed = populated_graph.remove_nodes_by_file("src/main.py")
        assert removed == 2
        assert populated_graph.node_count == 1
        # All edges touched main.py nodes, so they should all be gone.
        assert populated_graph.edge_count == 0

    def test_remove_nonexistent_file(self, populated_graph: KnowledgeGraph) -> None:
        removed = populated_graph.remove_nodes_by_file("does/not/exist.py")
        assert removed == 0
        assert populated_graph.node_count == 3

    def test_edges_rebuilt_correctly(self) -> None:
        """Removing one file should preserve edges between surviving nodes."""
        graph = KnowledgeGraph()
        n_a = Node(id="a", name="a", label="Function", file_path="fileA.py")
        n_b = Node(id="b", name="b", label="Function", file_path="fileB.py")
        n_c = Node(id="c", name="c", label="Function", file_path="fileC.py")
        graph.add_node(n_a)
        graph.add_node(n_b)
        graph.add_node(n_c)

        graph.add_edge(Edge(source_id="a", target_id="b", type="CALLS"))
        graph.add_edge(Edge(source_id="b", target_id="c", type="CALLS"))

        graph.remove_nodes_by_file("fileA.py")
        assert graph.node_count == 2
        assert graph.edge_count == 1
        remaining = list(graph.iter_edges())[0]
        assert remaining.source_id == "b"
        assert remaining.target_id == "c"


# ---------------------------------------------------------------------------
# SQLite round-trip
# ---------------------------------------------------------------------------


class TestSQLiteRoundTrip:
    def test_insert_and_reload_nodes(
        self, populated_graph: KnowledgeGraph, tmp_db: IndexDatabase
    ) -> None:
        """Insert nodes/edges via CRUD methods and reload into a KnowledgeGraph."""
        nodes = list(populated_graph.iter_nodes())
        edges = list(populated_graph.iter_edges())
        tmp_db.insert_nodes(nodes)
        tmp_db.insert_edges(edges)

        reloaded = tmp_db.load_graph_to_memory()

        assert reloaded.node_count == populated_graph.node_count
        assert reloaded.edge_count == populated_graph.edge_count

        for original in populated_graph.iter_nodes():
            copy = reloaded.get_node(original.id)
            assert copy is not None
            assert copy.name == original.name
            assert copy.label == original.label
            assert copy.file_path == original.file_path
            assert copy.is_exported == original.is_exported

    def test_node_keywords_survive_roundtrip(self, tmp_db: IndexDatabase) -> None:
        node = Node(
            id="kw1",
            name="tagged",
            label="Function",
            properties={"keywords": ["alpha", "beta"]},
        )
        tmp_db.insert_nodes([node])

        reloaded = tmp_db.load_graph_to_memory()
        copy = reloaded.get_node("kw1")
        assert copy is not None
        assert copy.keywords == ["alpha", "beta"]

    def test_edge_confidence_and_reason_roundtrip(
        self, tmp_db: IndexDatabase
    ) -> None:
        n1 = Node(id="x1", name="x", label="Function")
        n2 = Node(id="x2", name="y", label="Function")
        tmp_db.insert_nodes([n1, n2])
        tmp_db.insert_edges(
            [Edge(source_id="x1", target_id="x2", type="CALLS", confidence=0.75, reason="test")]
        )

        reloaded = tmp_db.load_graph_to_memory()
        edges = list(reloaded.iter_edges())
        assert len(edges) == 1
        assert edges[0].confidence == pytest.approx(0.75)
        assert edges[0].reason == "test"

    def test_get_node_by_id(self, tmp_db: IndexDatabase) -> None:
        node = Node(id="lookup1", name="foo", label="Function", language="python")
        tmp_db.insert_nodes([node])
        result = tmp_db.get_node_by_id("lookup1")
        assert result is not None
        assert result.name == "foo"

    def test_get_node_by_id_missing(self, tmp_db: IndexDatabase) -> None:
        assert tmp_db.get_node_by_id("nonexistent") is None

    def test_delete_nodes_by_file(self, tmp_db: IndexDatabase) -> None:
        n1 = Node(id="d1", name="a", label="Function", file_path="x.py")
        n2 = Node(id="d2", name="b", label="Function", file_path="x.py")
        n3 = Node(id="d3", name="c", label="Function", file_path="y.py")
        tmp_db.insert_nodes([n1, n2, n3])
        tmp_db.insert_edges([Edge(source_id="d1", target_id="d3", type="CALLS")])

        removed = tmp_db.delete_nodes_by_file("x.py")
        assert removed == 2
        assert tmp_db.get_node_by_id("d1") is None
        assert tmp_db.get_node_by_id("d3") is not None
        # Edge touching d1 should also be gone.
        assert tmp_db.get_edges_from("d1") == []
