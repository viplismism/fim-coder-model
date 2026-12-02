"""Python AST extractor emitting the same NDJSON schema as ``ast_extractor``.

Each record is ``{"path", "code", "nodes"}`` where every node carries ``kind``
(``function``, ``method``, ``class``, ``import``, ``assign``), ``name`` and
1-based inclusive ``start_line`` / ``end_line``.
"""

from __future__ import annotations

import ast
import os
from collections.abc import Iterator, Sequence
from fnmatch import fnmatchcase
from pathlib import Path

SKIP_DIRS = frozenset({".git", "__pycache__", ".venv", "venv"})


def is_excluded(rel_path: str, exclude_globs: Sequence[str]) -> bool:
    """Match a repo-relative POSIX path against globs.

    A leading ``**/`` also matches zero directories, so ``**/tests/**`` excludes
    both ``tests/x.py`` and ``pkg/tests/x.py``.
    """
    for pattern in exclude_globs:
        if fnmatchcase(rel_path, pattern):
            return True
        if pattern.startswith("**/") and fnmatchcase(rel_path, pattern[3:]):
            return True
    return False


def iter_python_files(root: Path, exclude_globs: Sequence[str]) -> Iterator[tuple[str, Path]]:
    """Yield ``(relative_posix_path, absolute_path)`` for eligible ``.py`` files."""
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS and not d.startswith("."))
        for filename in sorted(filenames):
            if not filename.endswith(".py"):
                continue
            path = Path(dirpath) / filename
            rel = path.relative_to(root).as_posix()
            if not is_excluded(rel, exclude_globs):
                yield rel, path


def _start_line(node: ast.AST) -> int:
    decorators = getattr(node, "decorator_list", [])
    return min([node.lineno, *(d.lineno for d in decorators)])


def _node(kind: str, name: str, node: ast.AST) -> dict:
    return {
        "kind": kind,
        "name": name,
        "start_line": _start_line(node),
        "end_line": node.end_lineno,
    }


def _visit(body: list[ast.stmt], nodes: list[dict], in_class: bool) -> None:
    for stmt in body:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            nodes.append(_node("method" if in_class else "function", stmt.name, stmt))
        elif isinstance(stmt, ast.ClassDef):
            nodes.append(_node("class", stmt.name, stmt))
            _visit(stmt.body, nodes, in_class=True)
        elif isinstance(stmt, ast.Import):
            nodes.append(_node("import", ", ".join(a.name for a in stmt.names), stmt))
        elif isinstance(stmt, ast.ImportFrom):
            module = "." * stmt.level + (stmt.module or "")
            nodes.append(_node("import", module, stmt))
        elif isinstance(stmt, ast.Assign):
            name = ", ".join(ast.unparse(t) for t in stmt.targets)
            nodes.append(_node("assign", name, stmt))
        elif isinstance(stmt, (ast.AnnAssign, ast.AugAssign)):
            nodes.append(_node("assign", ast.unparse(stmt.target), stmt))


def extract_nodes(code: str) -> list[dict]:
    """Parse ``code`` and return its nodes in source order.

    Raises ``SyntaxError`` or ``ValueError`` for unparsable input.
    """
    # A UTF-8 BOM is kept in ``code`` (so slices stay exact) but not parsed.
    tree = ast.parse(code.removeprefix("﻿"))
    nodes: list[dict] = []
    _visit(tree.body, nodes, in_class=False)
    return nodes


def extract_repo(root: str | Path, exclude_globs: Sequence[str] = ()) -> tuple[list[dict], int]:
    """Extract every eligible file under ``root``.

    Returns ``(records, skipped)`` where records are sorted by path and
    ``skipped`` counts files that could not be decoded or parsed.
    """
    root = Path(root)
    records: list[dict] = []
    skipped = 0
    for rel, path in iter_python_files(root, exclude_globs):
        try:
            code = path.read_bytes().decode("utf-8")
            nodes = extract_nodes(code)
        except (OSError, UnicodeDecodeError, SyntaxError, ValueError, RecursionError):
            skipped += 1
            continue
        records.append({"path": rel, "code": code, "nodes": nodes})
    records.sort(key=lambda r: r["path"])
    return records, skipped
