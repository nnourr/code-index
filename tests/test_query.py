"""Tests for Reciprocal Rank Fusion merge logic."""

from __future__ import annotations

import pytest

from code_index.query.hybrid import merge_with_rrf


# ---------------------------------------------------------------------------
# Basic merge
# ---------------------------------------------------------------------------


class TestRRFBasicMerge:
    """Merge two disjoint result lists."""

    def test_disjoint_lists(self) -> None:
        bm25 = [{"node_id": "a", "score": 1.0}, {"node_id": "b", "score": 0.5}]
        semantic = [{"node_id": "c", "score": 0.9}, {"node_id": "d", "score": 0.4}]

        merged = merge_with_rrf(bm25, semantic, k=40, limit=10)
        node_ids = [r["node_id"] for r in merged]

        assert len(merged) == 4
        assert set(node_ids) == {"a", "b", "c", "d"}

    def test_rrf_scores_present(self) -> None:
        bm25 = [{"node_id": "a"}]
        semantic = [{"node_id": "b"}]

        merged = merge_with_rrf(bm25, semantic, k=40, limit=10)
        for item in merged:
            assert "rrf_score" in item
            assert item["rrf_score"] > 0

    def test_rank_order(self) -> None:
        """First-ranked items should get higher RRF scores."""
        bm25 = [{"node_id": "a"}, {"node_id": "b"}]
        semantic = [{"node_id": "c"}, {"node_id": "d"}]

        merged = merge_with_rrf(bm25, semantic, k=40, limit=10)
        scores = [r["rrf_score"] for r in merged]
        # Scores should be in descending order
        assert scores == sorted(scores, reverse=True)

    def test_limit_truncates(self) -> None:
        bm25 = [{"node_id": f"b{i}"} for i in range(10)]
        semantic = [{"node_id": f"s{i}"} for i in range(10)]

        merged = merge_with_rrf(bm25, semantic, k=40, limit=5)
        assert len(merged) == 5

    def test_preserves_original_fields(self) -> None:
        bm25 = [{"node_id": "a", "snippet": "hello", "rank": 0.9}]
        semantic = []

        merged = merge_with_rrf(bm25, semantic, k=40, limit=10)
        assert len(merged) == 1
        assert merged[0]["snippet"] == "hello"
        assert merged[0]["rank"] == 0.9


# ---------------------------------------------------------------------------
# Overlapping node_ids
# ---------------------------------------------------------------------------


class TestRRFOverlapping:
    """Nodes appearing in both lists get boosted."""

    def test_overlapping_node_boosted(self) -> None:
        bm25 = [{"node_id": "shared"}, {"node_id": "bm25_only"}]
        semantic = [{"node_id": "shared"}, {"node_id": "sem_only"}]

        merged = merge_with_rrf(bm25, semantic, k=40, limit=10)

        shared_entry = next(r for r in merged if r["node_id"] == "shared")
        others = [r for r in merged if r["node_id"] != "shared"]

        # The shared node should have a higher score than any single-list node
        for other in others:
            assert shared_entry["rrf_score"] > other["rrf_score"]

    def test_overlapping_appears_once(self) -> None:
        bm25 = [{"node_id": "x"}]
        semantic = [{"node_id": "x"}]

        merged = merge_with_rrf(bm25, semantic, k=40, limit=10)
        assert len(merged) == 1
        assert merged[0]["node_id"] == "x"

    def test_overlapping_score_is_sum(self) -> None:
        k = 40
        bm25 = [{"node_id": "x"}]
        semantic = [{"node_id": "x"}]

        merged = merge_with_rrf(bm25, semantic, k=k, limit=10)
        # rank 0 in both lists: score = 1/(k+0+1) + 1/(k+0+1) = 2/(k+1)
        expected = 2.0 / (k + 1)
        assert merged[0]["rrf_score"] == pytest.approx(expected)


# ---------------------------------------------------------------------------
# Empty inputs
# ---------------------------------------------------------------------------


class TestRRFEmptyInputs:
    """Edge cases with empty lists."""

    def test_both_empty(self) -> None:
        merged = merge_with_rrf([], [], k=40, limit=10)
        assert merged == []

    def test_bm25_empty(self) -> None:
        semantic = [{"node_id": "a"}]
        merged = merge_with_rrf([], semantic, k=40, limit=10)
        assert len(merged) == 1
        assert merged[0]["node_id"] == "a"

    def test_semantic_empty(self) -> None:
        bm25 = [{"node_id": "a"}]
        merged = merge_with_rrf(bm25, [], k=40, limit=10)
        assert len(merged) == 1
        assert merged[0]["node_id"] == "a"

    def test_limit_zero(self) -> None:
        bm25 = [{"node_id": "a"}]
        merged = merge_with_rrf(bm25, [], k=40, limit=0)
        assert merged == []
