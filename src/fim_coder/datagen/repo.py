"""Resolve the target repository's source directory from config."""

from __future__ import annotations

import subprocess
from pathlib import Path

from fim_coder.config import RepoConfig


def _git(args: list[str], *, cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *args],
        cwd=cwd,
        check=True,
        capture_output=True,
        text=True,
    )


def _head_sha(dest: Path) -> str:
    return _git(["rev-parse", "HEAD"], cwd=dest).stdout.strip().lower()


def _checkout_commit(dest: Path, commit: str) -> None:
    """Fetch ``commit`` if needed and detach HEAD at that revision."""
    if _head_sha(dest) == commit:
        return
    try:
        _git(["cat-file", "-e", f"{commit}^{{commit}}"], cwd=dest)
    except subprocess.CalledProcessError:
        _git(["fetch", "--depth", "1", "origin", commit], cwd=dest)
    _git(["checkout", "--detach", commit], cwd=dest)
    if _head_sha(dest) != commit:
        raise RuntimeError(f"checked out {_head_sha(dest)}, expected {commit}")


def resolve_repo(repo: RepoConfig, work_dir: str | Path) -> Path:
    """Return the directory holding the target repository's sources.

    ``repo.local_path`` wins when set. Otherwise ``repo.url`` is cloned into
    ``<work_dir>/repo``, reusing an existing clone. ``repo.commit``, when set,
    pins the checkout to that revision.
    """
    if repo.local_path:
        path = Path(repo.local_path).expanduser().resolve()
        if not path.is_dir():
            raise FileNotFoundError(f"repo.local_path does not exist: {path}")
        return path

    dest = Path(work_dir) / "repo"
    if (dest / ".git").is_dir():
        if repo.commit:
            _checkout_commit(dest, repo.commit)
        return dest
    if dest.exists() and any(dest.iterdir()):
        raise RuntimeError(f"{dest} exists but is not a git checkout")

    dest.parent.mkdir(parents=True, exist_ok=True)
    if repo.commit:
        dest.mkdir(parents=True, exist_ok=True)
        _git(["init"], cwd=dest)
        _git(["remote", "add", "origin", str(repo.url)], cwd=dest)
        _git(["fetch", "--depth", "1", "origin", repo.commit], cwd=dest)
        _git(["checkout", "--detach", "FETCH_HEAD"], cwd=dest)
        if _head_sha(dest) != repo.commit:
            raise RuntimeError(
                f"fetched {_head_sha(dest)} from {repo.url}, expected {repo.commit}"
            )
        return dest

    cmd = ["git", "clone", "--depth", "1"]
    if repo.branch:
        cmd += ["--branch", repo.branch]
    cmd += [str(repo.url), str(dest)]
    subprocess.run(cmd, check=True)
    return dest
