"""Dataset generation stage: AST extraction, file split, and AST/random FIM spans."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

from rich.console import Console

from fim_coder.config import HarnessConfig
from fim_coder.datagen.ndjson import load_ndjson, write_ndjson
from fim_coder.datagen.pipeline import generate
from fim_coder.datagen.python_ast import extract_repo as extract_python_repo
from fim_coder.datagen.repo import resolve_repo
from fim_coder.datagen.rust_ast import run_rust_extractor


def extract_ast(cfg: HarnessConfig, repo_path: Path, ast_path: Path) -> str:
    """Write ``ast.ndjson`` for the configured language; return a one-line summary."""
    globs = cfg.repo.exclude_globs
    if cfg.repo.language == "rust":
        return run_rust_extractor(repo_path, ast_path, globs)
    records, skipped = extract_python_repo(repo_path, globs)
    write_ndjson(records, ast_path)
    return f"python_ast: parsed {len(records)} files, skipped {skipped}"


def run(cfg: HarnessConfig) -> Path:
    """Run datagen end-to-end and return the path to ``manifest.json``."""
    console = Console()
    out_dir = Path(cfg.datagen.output_dir) / cfg.repo.name
    out_dir.mkdir(parents=True, exist_ok=True)

    repo_path = resolve_repo(cfg.repo, out_dir)
    ast_path = out_dir / "ast.ndjson"
    console.print(extract_ast(cfg, repo_path, ast_path))

    manifest = generate(load_ndjson(ast_path), cfg, out_dir)

    counts = Counter(manifest["span_type_counts"]["train"])
    counts.update(manifest["span_type_counts"]["test"])
    top = ", ".join(f"{k}={v}" for k, v in counts.most_common(8))
    console.print(
        f"files: train={manifest['train_files']} test={manifest['test_files']}\n"
        f"samples: train={manifest['train_samples']} test={manifest['test_samples']}\n"
        f"ast/random: {manifest['ast_ratio_actual']:.2f}/{manifest['random_ratio_actual']:.2f}\n"
        f"top span types: {top or '-'}\n"
        f"output: {out_dir}"
    )
    return out_dir / "manifest.json"
