"""Load the FIM datasets produced by ``fim-coder datagen``."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fim_coder.config import HarnessConfig


def dataset_paths(cfg: HarnessConfig) -> tuple[Path, Path]:
    data_dir = Path(cfg.datagen.output_dir) / cfg.repo.name
    return data_dir / "train.jsonl", data_dir / "test.jsonl"


def _has_rows(path: Path) -> bool:
    with path.open("r", encoding="utf-8") as fh:
        return any(line.strip() for line in fh)


def _load_jsonl(path: Path) -> Any:
    from datasets import load_dataset

    return load_dataset(
        "json",
        data_files=str(path),
        split="train",
        cache_dir=str(path.parent / ".hf-datasets-cache"),
    )


def _require_text(dataset: Any, path: Path) -> None:
    if "text" not in dataset.column_names:
        raise ValueError(f"{path} has no 'text' column (found {dataset.column_names})")


def load_datasets(cfg: HarnessConfig) -> tuple[Any, Any | None]:
    """Return ``(train, eval)``; ``eval`` is ``None`` when ``test.jsonl`` is absent or empty."""
    train_path, test_path = dataset_paths(cfg)
    if not train_path.is_file():
        raise FileNotFoundError(
            f"training data not found: {train_path}\nrun `fim-coder datagen --config <path>` first"
        )
    if not _has_rows(train_path):
        raise ValueError(f"training data is empty: {train_path}")

    train = _load_jsonl(train_path)
    _require_text(train, train_path)
    if len(train) < 1:
        raise ValueError(f"training data is empty: {train_path}")

    eval_ds = None
    if test_path.is_file() and _has_rows(test_path):
        eval_ds = _load_jsonl(test_path)
        _require_text(eval_ds, test_path)
    return train, eval_ds
