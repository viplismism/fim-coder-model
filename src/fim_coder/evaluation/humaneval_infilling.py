"""HumanEval-Infilling forgetting check, scored by executing unit tests.

This is the only benchmark in the harness that reports ``pass@1``: each
completion is spliced into the original function and the task's tests are run
in a separate interpreter. The subprocess (``python -I``, temporary working
directory, timeout) isolates crashes and hangs but is not a security sandbox;
only run it on models you trust to the same degree as their training data.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from fim_coder.evaluation.metrics import wilson_interval

HF_REPO = "loubnabnl/humaneval_infilling"
HF_FILE = "data/HumanEval-SingleLineInfilling.jsonl"
BENCHMARK = "HumanEval-SingleLineInfilling"
REQUIRED_KEYS = ("task_id", "prompt", "suffix", "test", "entry_point")


class HumanEvalUnavailableError(RuntimeError):
    """Tasks could not be loaded (offline, missing file, bad format)."""


def execute_infilling_test(
    prompt: str,
    completion: str,
    suffix: str,
    test_code: str,
    entry_point: str,
    *,
    timeout: float = 5.0,
) -> bool:
    """Run the task's tests against ``prompt + completion + suffix``; ``True`` iff they pass."""
    program = prompt + completion + suffix + "\n" + test_code + f"\ncheck({entry_point})\n"
    with tempfile.TemporaryDirectory(prefix="fim-he-") as workdir:
        try:
            proc = subprocess.run(
                [sys.executable, "-I", "-c", program],
                cwd=workdir,
                capture_output=True,
                timeout=timeout,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return False
    return proc.returncode == 0


def evaluate_humaneval_infilling(
    tasks: list[dict],
    generate_fn: Callable[[list[tuple[str, str]]], list[str]],
    *,
    timeout: float = 5.0,
) -> dict:
    """Generate a middle for every task and execute its tests.

    ``generate_fn`` receives ``(prefix, suffix)`` pairs (``prompt`` and
    ``suffix`` of each task) and returns one completion per pair.
    """
    prompts = [(t["prompt"], t["suffix"]) for t in tasks]
    completions = generate_fn(prompts)
    if len(completions) != len(tasks):
        raise ValueError(f"expected {len(tasks)} completions, got {len(completions)}")

    def check(pair: tuple[dict, str]) -> bool:
        task, completion = pair
        return execute_infilling_test(
            task["prompt"],
            completion,
            task["suffix"],
            task["test"],
            task["entry_point"],
            timeout=timeout,
        )

    workers = max(1, min(8, os.cpu_count() or 1))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        passed_flags = list(pool.map(check, zip(tasks, completions, strict=True)))

    passed = sum(passed_flags)
    n = len(tasks)
    return {
        "status": "ok",
        "num_tasks": n,
        "passed": passed,
        "pass_at_1": round(passed / n, 4) if n else 0.0,
        "ci95": wilson_interval(passed, n),
        "results": [
            {"task_id": t["task_id"], "passed": ok, "completion": c}
            for t, c, ok in zip(tasks, completions, passed_flags, strict=True)
        ],
    }


def _validate(tasks: list[dict], source: str) -> list[dict]:
    if not tasks:
        raise HumanEvalUnavailableError(f"no tasks found in {source}")
    missing = [k for k in REQUIRED_KEYS if k not in tasks[0]]
    if missing:
        raise HumanEvalUnavailableError(f"{source} is missing fields: {', '.join(missing)}")
    return tasks


def _read_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def load_humaneval_infilling_tasks(path: str | Path | None = None) -> list[dict]:
    """Load single-line HumanEval-Infilling tasks.

    Uses ``path`` (a local JSONL) when given, otherwise downloads the raw
    JSONL from the Hugging Face Hub (cached locally). The dataset's loading
    script is bypassed because ``datasets`` >= 4 no longer runs scripts.
    Any failure raises :class:`HumanEvalUnavailableError`.
    """
    if path is not None:
        path = Path(path).expanduser()
        if not path.is_file():
            raise HumanEvalUnavailableError(f"HumanEval-Infilling file not found: {path}")
        try:
            return _validate(_read_jsonl(path), str(path))
        except (OSError, json.JSONDecodeError) as exc:
            raise HumanEvalUnavailableError(f"cannot read {path}: {exc}") from exc

    try:
        from huggingface_hub import hf_hub_download

        local = hf_hub_download(HF_REPO, HF_FILE, repo_type="dataset")
        return _validate(_read_jsonl(Path(local)), f"{HF_REPO}/{HF_FILE}")
    except HumanEvalUnavailableError:
        raise
    except Exception as exc:  # network, auth, cache and parse failures all mean "unavailable"
        raise HumanEvalUnavailableError(
            f"could not download {HF_REPO}/{HF_FILE}: {type(exc).__name__}: {exc}"
        ) from exc
