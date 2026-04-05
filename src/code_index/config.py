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
    HAS_METHOD = "HAS_METHOD"
    OVERRIDES = "OVERRIDES"
    MEMBER_OF = "MEMBER_OF"
    STEP_IN_PROCESS = "STEP_IN_PROCESS"


class NodeLabel(str, Enum):
    """Canonical node labels used throughout the knowledge graph."""

    FILE = "File"
    FOLDER = "Folder"
    FUNCTION = "Function"
    CLASS = "Class"
    METHOD = "Method"
    INTERFACE = "Interface"
    ENUM = "Enum"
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
    EdgeType.STEP_IN_PROCESS,
    EdgeType.CONTAINS,
})

# ── Query tuning ────────────────────────────────────────────────────
RRF_K = 60

# ── Confidence thresholds ───────────────────────────────────────────
CONFIDENCE_SAME_FILE = 1.0
CONFIDENCE_IMPORT_RESOLVED = 0.8
CONFIDENCE_FUZZY_GLOBAL = 0.5
CONFIDENCE_TEXT_MATCH = 0.6
CONFIDENCE_FILE_PROXIMITY = 0.6
CONFIDENCE_AMBIGUOUS_MAX = 0.5

# ── Impact analysis thresholds ──────────────────────────────────────
RISK_CRITICAL_DEPENDENTS = 30
RISK_CRITICAL_PROCESSES = 5
RISK_HIGH_DEPENDENTS = 15
RISK_HIGH_PROCESSES = 3
RISK_MEDIUM_DEPENDENTS = 5

# ── Community detection ─────────────────────────────────────────────
COMMUNITY_LARGE_THRESHOLD = 10_000
COMMUNITY_TIMEOUT_SECONDS = 60

# ── Process detection defaults ──────────────────────────────────────
PROCESS_MAX_TRACE_DEPTH = 12
PROCESS_MAX_BRANCHING = 8
PROCESS_MAX_PROCESSES = 500
PROCESS_MIN_STEPS = 2
