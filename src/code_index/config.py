"""Global constants and configuration for code-index."""

from __future__ import annotations

from enum import Enum
from pathlib import Path

# ── Directory / file names ──────────────────────────────────────────
INDEX_DIR_NAME = ".code-index"
DB_FILENAME = "index.db"
FAISS_FILENAME = "embeddings.faiss"
REGISTRY_PATH = Path.home() / ".code-index" / "registry.json"

# ── Embedding settings ──────────────────────────────────────────────
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
EMBEDDING_DIM = 384

# ── Language support ────────────────────────────────────────────────
SUPPORTED_EXTENSIONS: dict[str, str] = {
    ".py": "python",
    ".ts": "typescript",
    ".tsx": "typescript",
    ".js": "javascript",
    ".jsx": "javascript",
}

# Extensions used when resolving TS/JS imports
TS_EXTENSIONS = (".ts", ".tsx", ".js", ".jsx")


# ── Graph schema ────────────────────────────────────────────────────
class EdgeType(str, Enum):
    """Canonical edge types used throughout the knowledge graph."""

    CONTAINS = "CONTAINS"
    CALLS = "CALLS"
    IMPORTS = "IMPORTS"
    EXTENDS = "EXTENDS"
    IMPLEMENTS = "IMPLEMENTS"
    DEFINES = "DEFINES"           # Class→Method, File→Function (replaces HAS_METHOD)
    OVERRIDES = "OVERRIDES"
    REFERENCES = "REFERENCES"     # non-import refs (string-based, dynamic)
    MEMBER_OF = "MEMBER_OF"
    PARTICIPATES_IN = "PARTICIPATES_IN"  # symbol→process participation


class NodeLabel(str, Enum):
    """Canonical node labels used throughout the knowledge graph."""

    FILE = "File"
    FOLDER = "Folder"
    MODULE = "Module"             # logical import unit (Python module, barrel file)
    FUNCTION = "Function"
    CLASS = "Class"
    METHOD = "Method"
    INTERFACE = "Interface"
    VARIABLE = "Variable"         # top-level exported constants
    COMMUNITY = "Community"
    PROCESS = "Process"


# Sets for backwards-compat with code that checks membership
NODE_LABELS: set[str] = {label.value for label in NodeLabel}

EDGE_TYPES: set[str] = {edge_type.value for edge_type in EdgeType}

EMBEDDABLE_LABELS: set[str] = {
    NodeLabel.FUNCTION,
    NodeLabel.CLASS,
    NodeLabel.METHOD,
    NodeLabel.INTERFACE,
    NodeLabel.VARIABLE,
    NodeLabel.FILE,
}

SYMBOL_LABELS: frozenset[str] = frozenset({
    NodeLabel.FUNCTION,
    NodeLabel.CLASS,
    NodeLabel.METHOD,
    NodeLabel.INTERFACE,
})

CALLABLE_LABELS: frozenset[str] = frozenset({
    NodeLabel.FUNCTION,
    NodeLabel.METHOD,
    NodeLabel.CLASS,
})

# Edge types used for structural community detection
STRUCTURAL_EDGE_TYPES: frozenset[str] = frozenset({
    EdgeType.CALLS,
    EdgeType.EXTENDS,
    EdgeType.IMPLEMENTS,
    EdgeType.IMPORTS,
})

# Edge types skipped during impact BFS
IMPACT_SKIP_EDGE_TYPES: frozenset[str] = frozenset({
    EdgeType.MEMBER_OF,
    EdgeType.PARTICIPATES_IN,
    EdgeType.CONTAINS,
})

# ── Query tuning ────────────────────────────────────────────────────
# Lower k gives more weight to top-ranked results, better for code search.
RRF_K = 40

# ── Confidence tiers ───────────────────────────────────────────────
# Four-tier model: definite > strong > moderate > weak.
CONFIDENCE_DEFINITE = 0.95       # same-file co-location (not 1.0: shadowed names exist)
CONFIDENCE_STRONG = 0.75         # resolved import
CONFIDENCE_MODERATE = 0.55       # text match / file proximity
CONFIDENCE_WEAK = 0.35           # fuzzy global match


# ── Impact analysis ────────────────────────────────────────────────
# Weighted formula: score = dependents + processes * PROCESS_WEIGHT.
# One combined metric instead of separate threshold pairs.
RISK_PROCESS_WEIGHT = 8.0
RISK_CRITICAL = 40.0
RISK_HIGH = 20.0
RISK_MEDIUM = 8.0


def compute_risk_score(direct_dependents: int, affected_processes: int) -> float:
    """Combined risk score from dependent count and process count."""
    return direct_dependents + affected_processes * RISK_PROCESS_WEIGHT


def classify_risk(direct_dependents: int, affected_processes: int) -> str:
    """Return CRITICAL / HIGH / MEDIUM / LOW based on weighted risk score."""
    score = compute_risk_score(direct_dependents, affected_processes)
    if score >= RISK_CRITICAL:
        return "CRITICAL"
    if score >= RISK_HIGH:
        return "HIGH"
    if score >= RISK_MEDIUM:
        return "MEDIUM"
    return "LOW"


# ── Community detection ─────────────────────────────────────────────
COMMUNITY_LARGE_THRESHOLD = 5_000
COMMUNITY_TIMEOUT_SECONDS = 45

# ── Process detection defaults ──────────────────────────────────────
PROCESS_MAX_TRACE_DEPTH = 16
PROCESS_MAX_BRANCHING = 5
PROCESS_MAX_PROCESSES = 300
PROCESS_MIN_STEPS = 3
