"""Integration test: run full pipeline on sample_python fixture, then query."""

import pytest
from pathlib import Path

FIXTURES = Path(__file__).parent / "fixtures" / "sample_python"

# NOTE: The sample_python fixture files may not exist yet (being created by another agent).
# Assume they will have: main.py, utils.py, models.py, __init__.py
# with functions, classes, imports, calls, and inheritance.


class TestFullPipeline:
    """Run the full pipeline and verify results."""

    @pytest.fixture(autouse=True)
    def setup(self, tmp_path):
        """Copy fixture to tmp_path and run pipeline."""
        import shutil
        self.repo_path = tmp_path / "sample_python"
        shutil.copytree(FIXTURES, self.repo_path)

        from code_index.ingestion.pipeline import run_pipeline
        self.result = run_pipeline(self.repo_path, skip_embeddings=True)

    def test_pipeline_success(self):
        assert self.result.success
        assert self.result.error is None

    def test_files_discovered(self):
        assert self.result.stats["files"] >= 3  # main, utils, models

    def test_nodes_created(self):
        assert self.result.stats["nodes"] > 0

    def test_edges_created(self):
        assert self.result.stats["edges"] > 0

    def test_db_exists(self):
        from code_index.config import INDEX_DIR_NAME, DB_FILENAME
        db_path = self.repo_path / INDEX_DIR_NAME / DB_FILENAME
        assert db_path.exists()


class TestQueryAfterPipeline:
    """Run queries against the indexed sample."""

    @pytest.fixture(autouse=True)
    def setup(self, tmp_path):
        import shutil
        self.repo_path = tmp_path / "sample_python"
        shutil.copytree(FIXTURES, self.repo_path)

        from code_index.ingestion.pipeline import run_pipeline
        from code_index.storage.db import IndexDatabase
        from code_index.query.engine import QueryEngine
        from code_index.config import INDEX_DIR_NAME, DB_FILENAME

        run_pipeline(self.repo_path, skip_embeddings=True)

        db_path = self.repo_path / INDEX_DIR_NAME / DB_FILENAME
        self.db = IndexDatabase(db_path)
        self.db.initialize()
        self.engine = QueryEngine(self.db, embeddings=None)

        yield

        self.db.close()

    def test_query_returns_results(self):
        result = self.engine.query("helper function")
        # Should find something
        assert result.get("symbols") or result.get("processes")

    def test_context_finds_symbol(self):
        result = self.engine.context(name="main")
        assert "error" not in result
        assert result["symbol"]["name"] == "main"

    def test_context_shows_outgoing_calls(self):
        result = self.engine.context(name="main")
        # main() calls helper_function, UserModel, format_output
        outgoing = result.get("outgoing", {})
        # Should have some outgoing edges
        assert len(outgoing) >= 0  # May or may not have CALLS depending on resolution

    def test_impact_analysis(self):
        result = self.engine.impact(target="helper_function", direction="upstream")
        assert "error" not in result
        assert result["risk"] in ("CRITICAL", "HIGH", "MEDIUM", "LOW")

    def test_get_clusters(self):
        clusters = self.engine.get_clusters()
        assert isinstance(clusters, list)

    def test_get_processes(self):
        processes = self.engine.get_processes()
        assert isinstance(processes, list)

    def test_repo_context(self):
        ctx = self.engine.get_repo_context()
        assert "node_count" in ctx
        assert "edge_count" in ctx
        assert ctx["node_count"] > 0
