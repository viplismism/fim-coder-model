"""Resolve the target repository's source directory from config."""

from __future__ import annotations

import subprocess
from pathlib import Path

from fim_coder.config import RepoConfig


def resolve_repo(repo: RepoConfig, work_dir: str | Path) -> Path:
    """Return the directory holding the target repository's sources.

    ``repo.local_path`` wins when set. Otherwise ``repo.url`` is shallow-cloned
    into ``<work_dir>/repo``, reusing an existing clone.
    """
    if repo.local_path:
        path = Path(repo.local_path).expanduser().resolve()
        if not path.is_dir():
            raise FileNotFoundError(f"repo.local_path does not exist: {path}")
        return path

    dest = Path(work_dir) / "repo"
    if (dest / ".git").is_dir():
        return dest
    if dest.exists() and any(dest.iterdir()):
        raise RuntimeError(f"{dest} exists but is not a git checkout")

    dest.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["git", "clone", "--depth", "1"]
    if repo.branch:
        cmd += ["--branch", repo.branch]
    cmd += [str(repo.url), str(dest)]
    subprocess.run(cmd, check=True)
    return dest
