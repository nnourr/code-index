"""Run all evals against an indexed repo and print a report."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from code_index.config import INDEX_DIR_NAME, DB_FILENAME, FAISS_FILENAME
from code_index.storage.db import IndexDatabase
from code_index.embeddings.engine import EmbeddingEngine
from code_index.query.engine import QueryEngine
from code_index.evals.eval_communities import eval_communities
from code_index.evals.eval_processes import eval_processes
from code_index.evals.eval_search import eval_search


def run_all(repo_path: str, output_json: str | None = None) -> dict:
    """Run all evals and print a report."""
    path = Path(repo_path)
    db_path = path / INDEX_DIR_NAME / DB_FILENAME
    faiss_path = path / INDEX_DIR_NAME / FAISS_FILENAME

    if not db_path.exists():
        print(f"Error: No index found at {db_path}. Run 'code-index analyze' first.")
        sys.exit(1)

    db = IndexDatabase(db_path)
    db.initialize()

    emb = None
    if faiss_path.exists():
        emb = EmbeddingEngine()
        emb.load(faiss_path, db)

    engine = QueryEngine(db, emb)

    # Run evals
    print("=" * 60)
    print(f"CODE-INDEX EVAL REPORT: {repo_path}")
    print("=" * 60)

    # --- Communities ---
    print("\n## COMMUNITY DETECTION")
    comm = eval_communities(db)
    print(f"  Communities: {comm.total_communities}")
    print(f"  Symbols: {comm.total_symbols}")
    print(f"  Coverage: {comm.coverage:.1%}")
    print()
    print(f"  Cohesion:        {comm.cohesion_score:.3f}")
    print(f"  Separation:      {comm.separation_score:.3f}")
    print(f"  File coherence:  {comm.file_coherence_score:.3f}")
    print(f"  Size balance:    {comm.size_balance_score:.3f}")
    print(f"  Name quality:    {comm.name_quality_score:.3f}")
    print(f"  ─────────────────────────")
    print(f"  OVERALL:         {comm.overall_score:.3f}")
    print()
    print(f"  Size distribution: {comm.size_distribution}")
    print(f"  Best: {comm.best_communities[:3]}")
    print(f"  Worst: {comm.worst_communities[:3]}")

    # --- Processes ---
    print("\n## PROCESS DETECTION")
    proc = eval_processes(db)
    print(f"  Processes: {proc.total_processes}")
    print(f"  Callable symbols: {proc.total_callable_symbols}")
    print(f"  Coverage: {proc.coverage:.1%}")
    print(f"  Export coverage: {proc.export_coverage:.1%}")
    print()
    print(f"  Entry point quality: {proc.entry_point_quality:.3f}")
    print(f"  Cross-file score:    {proc.cross_file_score:.3f}")
    print(f"  Length balance:      {proc.length_balance_score:.3f}")
    print(f"  Uniqueness:          {proc.uniqueness_score:.3f}")
    print(f"  ─────────────────────────")
    print(f"  OVERALL:             {proc.overall_score:.3f}")
    print()
    print(f"  Length distribution: {proc.length_distribution}")
    print(f"  Best: {proc.sample_good_processes}")
    print(f"  Worst: {proc.sample_bad_processes}")

    # --- Search ---
    print("\n## SEARCH QUALITY")
    srch = eval_search(engine)
    print(f"  Test cases: {srch.total_cases}")
    print(f"  Hit rate: {srch.hit_rate:.1%}")
    print(f"  Anti-hit rate: {srch.anti_hit_rate:.1%}")
    print(f"  Avg rank of hit: {srch.avg_rank:.1f}")
    print(f"  Process grouping: {srch.process_grouping_rate:.1%}")
    print(f"  Test file penalty: {srch.test_file_penalty:.1%}")
    print(f"  Avg latency: {srch.avg_latency_ms:.0f}ms")
    print(f"  ─────────────────────────")
    print(f"  OVERALL:          {srch.overall_score:.3f}")
    print()
    for case in srch.per_case:
        hit = "✓" if case["hit"] else "✗"
        rank = f"rank {case['rank']}" if case["rank"] else "miss"
        print(f"  {hit} \"{case['query']}\" ({case['latency_ms']}ms, {rank})")
        print(f"    Top 3: {case['top_3']}")

    # --- Overall ---
    overall = (comm.overall_score + proc.overall_score + srch.overall_score) / 3
    print("\n" + "=" * 60)
    print(f"  COMMUNITY SCORE:  {comm.overall_score:.3f}")
    print(f"  PROCESS SCORE:    {proc.overall_score:.3f}")
    print(f"  SEARCH SCORE:     {srch.overall_score:.3f}")
    print(f"  ═══════════════════════════")
    print(f"  OVERALL SCORE:    {overall:.3f}")
    print("=" * 60)

    result = {
        "repo": repo_path,
        "communities": {
            "total": comm.total_communities,
            "coverage": comm.coverage,
            "cohesion": comm.cohesion_score,
            "separation": comm.separation_score,
            "file_coherence": comm.file_coherence_score,
            "size_balance": comm.size_balance_score,
            "overall": comm.overall_score,
        },
        "processes": {
            "total": proc.total_processes,
            "coverage": proc.coverage,
            "entry_point_quality": proc.entry_point_quality,
            "cross_file": proc.cross_file_score,
            "length_balance": proc.length_balance_score,
            "uniqueness": proc.uniqueness_score,
            "overall": proc.overall_score,
        },
        "search": {
            "hit_rate": srch.hit_rate,
            "anti_hit_rate": srch.anti_hit_rate,
            "avg_rank": srch.avg_rank,
            "test_file_penalty": srch.test_file_penalty,
            "avg_latency_ms": srch.avg_latency_ms,
            "overall": srch.overall_score,
        },
        "overall": overall,
    }

    if output_json:
        Path(output_json).write_text(json.dumps(result, indent=2))
        print(f"\nJSON saved to {output_json}")

    db.close()
    return result


if __name__ == "__main__":
    repo = sys.argv[1] if len(sys.argv) > 1 else "."
    out = sys.argv[2] if len(sys.argv) > 2 else None
    run_all(repo, out)
