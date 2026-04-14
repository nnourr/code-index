"""Evaluate search quality.

A good search engine should:
1. FIND IMPLEMENTATIONS, NOT TESTS — actual handlers > test helpers
2. RANK BY RELEVANCE — exact name matches rank highest
3. PROCESS GROUPING ADDS VALUE — process-grouped results > flat list
4. BE CONSISTENT — same query should give similar results
5. HANDLE NATURAL LANGUAGE — "how does auth work" should find auth code
"""

from __future__ import annotations

import statistics
import time
from dataclasses import dataclass, field

from code_index.embeddings.engine import EmbeddingEngine
from code_index.query.engine import QueryEngine
from code_index.storage.db import IndexDatabase


@dataclass
class SearchTestCase:
    """A single search evaluation case."""

    query: str
    # Expected: at least one of these names should appear in top N results
    expected_names: list[str]
    # Anti-expected: these should NOT rank in top 3
    anti_names: list[str] = field(default_factory=list)
    # Should results be grouped by process?
    expect_processes: bool = False


@dataclass
class SearchEvalResult:
    """Scores for search quality."""

    total_cases: int
    hit_rate: float  # fraction of cases where expected name was found in top N
    anti_hit_rate: float  # fraction of cases where anti-name was NOT in top 3 (higher = better)
    avg_rank: float  # average rank of first expected hit (lower = better)
    process_grouping_rate: float  # fraction of results that had process grouping
    test_file_penalty: float  # fraction of top-3 results that are test files (lower = better)
    avg_latency_ms: float  # average query time

    overall_score: float = field(init=False)
    per_case: list[dict] = field(default_factory=list)

    def __post_init__(self):
        # Normalize avg_rank to 0-1 score (rank 1 = 1.0, rank 10 = 0.1)
        rank_score = max(0.0, 1.0 - (self.avg_rank - 1) / 10) if self.avg_rank > 0 else 0.0
        self.overall_score = (
            0.35 * self.hit_rate
            + 0.20 * rank_score
            + 0.15 * self.anti_hit_rate
            + 0.15 * (1.0 - self.test_file_penalty)
            + 0.10 * self.process_grouping_rate
            + 0.05 * max(0.0, 1.0 - self.avg_latency_ms / 1000)  # bonus for speed
        )


# Default test cases for a typical web app / API project
DEFAULT_TEST_CASES = [
    SearchTestCase(
        query="patient intake form processing",
        expected_names=["send_intake_forms_to_patient", "get_patient_pending_intake", "intake"],
        anti_names=["_unique_id", "test_"],
    ),
    SearchTestCase(
        query="appointment scheduling",
        expected_names=["create_appointments", "cancel_appointment", "schedule", "appointment"],
        anti_names=["test_finds_nearest"],
    ),
    SearchTestCase(
        query="webhook handler",
        expected_names=["webhook", "dosespot_webhook", "EmailWebhookService", "webhook_create"],
        expect_processes=True,
    ),
    SearchTestCase(
        query="payment processing",
        expected_names=["PaymentCreate", "payment", "stripe", "check_payin"],
    ),
    SearchTestCase(
        query="PDF report generation",
        expected_names=["generate_pdf_report", "pdf", "report"],
    ),
    SearchTestCase(
        query="file upload storage",
        expected_names=["upload_logo", "FileUpload", "upload", "gcs"],
    ),
    SearchTestCase(
        query="email notification sending",
        expected_names=["_send_email_notification", "send_system_email", "email"],
    ),
    SearchTestCase(
        query="database migration",
        expected_names=["upgrade", "downgrade", "alembic", "migration"],
    ),
]


def eval_search(
    engine: QueryEngine,
    test_cases: list[SearchTestCase] | None = None,
    top_n: int = 10,
) -> SearchEvalResult:
    """Run search quality evaluation."""
    cases = test_cases or DEFAULT_TEST_CASES

    hits = 0
    anti_hits = 0
    anti_total = 0
    ranks: list[float] = []
    process_counts = 0
    test_file_counts = 0
    test_file_total = 0
    latencies: list[float] = []
    per_case: list[dict] = []

    for case in cases:
        t0 = time.time()
        result = engine.query(case.query, limit=top_n)
        elapsed_ms = (time.time() - t0) * 1000
        latencies.append(elapsed_ms)

        symbols = result.get("symbols", [])
        processes = result.get("processes", [])

        # Also collect symbols from processes
        all_names: list[str] = [s.get("name", "") for s in symbols]
        all_files: list[str] = [s.get("file_path", "") for s in symbols]

        # Check hit: any expected name appears (partial match)
        found = False
        found_rank = top_n + 1
        for i, name in enumerate(all_names):
            name_lower = name.lower()
            for expected in case.expected_names:
                if expected.lower() in name_lower or name_lower in expected.lower():
                    found = True
                    found_rank = min(found_rank, i + 1)
                    break

        if found:
            hits += 1
            ranks.append(found_rank)

        # Check anti-hits: undesired names should NOT be in top 3
        if case.anti_names:
            anti_total += 1
            top3_names = [n.lower() for n in all_names[:3]]
            anti_found = False
            for anti in case.anti_names:
                if any(anti.lower() in t for t in top3_names):
                    anti_found = True
                    break
            if not anti_found:
                anti_hits += 1

        # Process grouping
        if processes:
            process_counts += 1

        # Test file penalty: check top 3 for test files
        for fp in all_files[:3]:
            test_file_total += 1
            if fp and ("test" in fp.lower() or "spec" in fp.lower()):
                test_file_counts += 1

        per_case.append({
            "query": case.query,
            "hit": found,
            "rank": found_rank if found else None,
            "top_3": all_names[:3],
            "top_3_files": [f[:50] for f in all_files[:3]],
            "processes": len(processes),
            "latency_ms": round(elapsed_ms, 1),
        })

    return SearchEvalResult(
        total_cases=len(cases),
        hit_rate=hits / len(cases) if cases else 0.0,
        anti_hit_rate=anti_hits / anti_total if anti_total else 1.0,
        avg_rank=statistics.mean(ranks) if ranks else top_n,
        process_grouping_rate=process_counts / len(cases) if cases else 0.0,
        test_file_penalty=test_file_counts / test_file_total if test_file_total else 0.0,
        avg_latency_ms=statistics.mean(latencies) if latencies else 0.0,
        per_case=per_case,
    )
