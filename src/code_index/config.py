"""Global constants and configuration for code-index."""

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

# ── Graph schema ────────────────────────────────────────────────────
NODE_LABELS: set[str] = {
    "File",
    "Folder",
    "Function",
    "Class",
    "Method",
    "Interface",
    "Enum",
    "Community",
    "Process",
}

EDGE_TYPES: set[str] = {
    "CONTAINS",
    "CALLS",
    "IMPORTS",
    "EXTENDS",
    "IMPLEMENTS",
    "HAS_METHOD",
    "OVERRIDES",
    "MEMBER_OF",
    "STEP_IN_PROCESS",
}

EMBEDDABLE_LABELS: set[str] = {
    "Function",
    "Class",
    "Method",
    "Interface",
    "File",
}

# ── Query tuning ────────────────────────────────────────────────────
RRF_K = 60
