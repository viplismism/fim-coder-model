"""Locate, build and invoke the Rust ``ast_extractor`` binary."""

from __future__ import annotations

import os
import shutil
import subprocess
from collections.abc import Sequence
from pathlib import Path

# src/fim_coder/datagen/rust_ast.py -> repository root
CRATE_DIR = Path(__file__).resolve().parents[3] / "ast_extractor"
BINARY_ENV = "FIM_CODER_AST_EXTRACTOR"


def _cargo() -> str:
    cargo = shutil.which("cargo")
    if cargo:
        return cargo
    fallback = Path.home() / ".cargo" / "bin" / "cargo"
    if fallback.is_file():
        return str(fallback)
    raise RuntimeError("cargo not found; install Rust or set " + BINARY_ENV)


def ensure_binary() -> Path:
    """Return the extractor binary, building it with ``cargo build --release`` if absent."""
    override = os.environ.get(BINARY_ENV)
    if override:
        path = Path(override)
        if not path.is_file():
            raise RuntimeError(f"{BINARY_ENV} points to a missing file: {path}")
        return path

    binary = CRATE_DIR / "target" / "release" / "ast_extractor"
    if not binary.is_file():
        manifest = CRATE_DIR / "Cargo.toml"
        if not manifest.is_file():
            raise RuntimeError(f"ast_extractor crate not found at {CRATE_DIR}")
        subprocess.run(
            [_cargo(), "build", "--release", "--manifest-path", str(manifest)], check=True
        )
    return binary


def run_rust_extractor(
    repo_path: str | Path, output_path: str | Path, exclude_globs: Sequence[str] = ()
) -> str:
    """Run the extractor and return its stderr summary line."""
    cmd = [str(ensure_binary()), str(repo_path), str(output_path)]
    for pattern in exclude_globs:
        cmd += ["--exclude", pattern]
    result = subprocess.run(cmd, check=True, capture_output=True, text=True)
    return result.stderr.strip()
