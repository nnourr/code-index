"""Filesystem discovery: walk a repo, respect .gitignore, produce File/Folder nodes."""

from __future__ import annotations

import os
from pathlib import Path

import pathspec

from code_index.config import SUPPORTED_EXTENSIONS
from code_index.graph.models import Edge, Node, make_node_id

# Directories that are always skipped regardless of .gitignore.
_ALWAYS_SKIP_DIRS: set[str] = {
    ".git",
    ".code-index",
    "node_modules",
    "__pycache__",
    "dist",
    "build",
}


def _load_ignore_patterns(repo_root: Path) -> pathspec.PathSpec:
    """Load .gitignore and .code-indexignore patterns from *repo_root*."""
    lines: list[str] = []
    for name in (".gitignore", ".code-indexignore"):
        ignore_file = repo_root / name
        if ignore_file.is_file():
            lines.extend(ignore_file.read_text(encoding="utf-8").splitlines())
    return pathspec.PathSpec.from_lines("gitwildmatch", lines)


def discover_files(
    repo_root: Path,
    extensions: dict[str, str] | None = None,
) -> list[tuple[Path, str]]:
    """Walk *repo_root*, respect .gitignore, return ``[(absolute_path, language)]``.

    Parameters
    ----------
    repo_root:
        Absolute path to the repository root.
    extensions:
        Mapping of file extension (e.g. ``".py"``) to language name.
        Defaults to :data:`code_index.config.SUPPORTED_EXTENSIONS`.
    """
    if extensions is None:
        extensions = SUPPORTED_EXTENSIONS

    spec = _load_ignore_patterns(repo_root)
    result: list[tuple[Path, str]] = []

    for dirpath_str, dirnames, filenames in os.walk(repo_root):
        # Prune hidden dirs and well-known junk directories in-place so
        # os.walk never descends into them.
        dirnames[:] = [
            d
            for d in dirnames
            if not d.startswith(".") and d not in _ALWAYS_SKIP_DIRS
        ]

        dir_path = Path(dirpath_str)
        rel_dir = dir_path.relative_to(repo_root)

        # Also prune directories matched by .gitignore patterns.
        dirnames[:] = [
            d
            for d in dirnames
            if not spec.match_file(str(rel_dir / d) + "/")
        ]

        for fname in filenames:
            ext = os.path.splitext(fname)[1]
            if ext not in extensions:
                continue

            abs_path = dir_path / fname
            rel_path = abs_path.relative_to(repo_root)

            if spec.match_file(str(rel_path)):
                continue

            result.append((abs_path, extensions[ext]))

    result.sort(key=lambda t: t[0])
    return result


def create_file_folder_nodes(
    repo_root: Path,
    files: list[tuple[Path, str]],
) -> tuple[list[Node], list[Edge]]:
    """Create File and Folder :class:`Node` objects plus CONTAINS edges.

    Returns ``(nodes, edges)`` where:
    * One *File* node per source file (paths stored relative to *repo_root*).
    * One *Folder* node per directory that (transitively) contains at least one
      source file.
    * CONTAINS edges: Folder -> File, Folder -> child Folder.
    """
    nodes: list[Node] = []
    edges: list[Edge] = []
    folder_ids: dict[str, str] = {}  # relative folder string -> node id

    def _ensure_folder(rel_folder: Path) -> str:
        """Return the node id for *rel_folder*, creating it (and ancestors) if needed."""
        key = str(rel_folder)
        if key in folder_ids:
            return folder_ids[key]

        node_id = make_node_id(key, rel_folder.name or ".", "Folder", 0)
        folder_ids[key] = node_id
        nodes.append(
            Node(
                id=node_id,
                name=rel_folder.name or ".",
                label="Folder",
                file_path=key,
            )
        )

        # Ensure parent folder exists and create CONTAINS edge.
        parent = rel_folder.parent
        if parent != rel_folder:  # not the root "."
            parent_id = _ensure_folder(parent)
            edges.append(
                Edge(source_id=parent_id, target_id=node_id, type="CONTAINS")
            )

        return node_id

    for abs_path, language in files:
        rel_path = abs_path.relative_to(repo_root)
        rel_str = str(rel_path)

        file_id = make_node_id(rel_str, rel_path.name, "File", 0)
        nodes.append(
            Node(
                id=file_id,
                name=rel_path.name,
                label="File",
                file_path=rel_str,
                language=language,
            )
        )

        # Ensure parent folder node and add CONTAINS edge.
        folder_id = _ensure_folder(rel_path.parent)
        edges.append(
            Edge(source_id=folder_id, target_id=file_id, type="CONTAINS")
        )

    return nodes, edges
