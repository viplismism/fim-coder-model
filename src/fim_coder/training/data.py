"""Load and token-budget FIM datasets produced by ``fim-coder datagen``."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from fim_coder.config import HarnessConfig
from fim_coder.datagen.fim import budget_fim_example

REQUIRED_FIM_COLUMNS = ("prefix", "suffix", "middle")


@dataclass(frozen=True)
class BudgetStats:
    """Summary of token-budgeted prompt/completion dataset preparation."""

    total: int
    kept: int
    dropped: int
    mean_total_tokens: float
    mean_supervised_tokens: float
    p50_total_tokens: int
    p90_total_tokens: int
    max_total_tokens: int


def dataset_paths(cfg: HarnessConfig) -> tuple[Path, Path]:
    """Return ``(train.jsonl, val.jsonl)``; ``test.jsonl`` is reserved for ``eval``."""
    data_dir = Path(cfg.datagen.output_dir) / cfg.repo.name
    return data_dir / "train.jsonl", data_dir / "val.jsonl"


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


def _require_fim_columns(dataset: Any, path: Path) -> None:
    missing = [col for col in REQUIRED_FIM_COLUMNS if col not in dataset.column_names]
    if missing:
        raise ValueError(
            f"{path} is missing required FIM column(s) {missing} (found {dataset.column_names})"
        )


def load_datasets(cfg: HarnessConfig) -> tuple[Any, Any | None]:
    """Return ``(train, val)``; ``val`` is ``None`` when ``val.jsonl`` is absent or empty.

    ``test.jsonl`` is intentionally never loaded here so checkpoint selection
    cannot leak into the final held-out evaluation score.
    """
    train_path, val_path = dataset_paths(cfg)
    if not train_path.is_file():
        raise FileNotFoundError(
            f"training data not found: {train_path}\nrun `fim-coder datagen --config <path>` first"
        )
    if not _has_rows(train_path):
        raise ValueError(f"training data is empty: {train_path}")

    train = _load_jsonl(train_path)
    _require_fim_columns(train, train_path)
    if len(train) < 1:
        raise ValueError(f"training data is empty: {train_path}")

    val_ds = None
    if val_path.is_file() and _has_rows(val_path):
        val_ds = _load_jsonl(val_path)
        _require_fim_columns(val_ds, val_path)
    return train, val_ds


def _percentile(sorted_values: list[int], pct: float) -> int:
    if not sorted_values:
        return 0
    idx = min(len(sorted_values) - 1, int(len(sorted_values) * pct))
    return sorted_values[idx]


def prepare_fim_dataset(
    dataset: Any, tokenizer: Any, cfg: HarnessConfig
) -> tuple[Any, BudgetStats]:
    """Format rows into token-budgeted ``prompt`` / ``completion`` pairs for SFTTrainer.

    Drops any example whose ``middle + eos`` plus FIM overhead exceeds
    ``cfg.model.max_length``. Emits only ``prompt`` and ``completion`` columns
    (no ``text`` column) so ``trl`` applies ``completion_only_loss`` cleanly.
    """
    from datasets import Dataset

    prompts: list[str] = []
    completions: list[str] = []
    total_lens: list[int] = []
    sup_lens: list[int] = []
    dropped = 0
    tokens = cfg.model.fim_tokens
    max_length = cfg.model.max_length

    for row in dataset:
        pair = budget_fim_example(
            row["prefix"],
            row["middle"],
            row["suffix"],
            tokenizer,
            tokens,
            max_length,
        )
        if pair is None:
            dropped += 1
            continue
        prompt, completion = pair
        prompt_ids = tokenizer.encode(prompt, add_special_tokens=True)
        full_ids = tokenizer.encode(prompt + completion, add_special_tokens=True)
        prompts.append(prompt)
        completions.append(completion)
        total_lens.append(len(full_ids))
        sup_lens.append(len(full_ids) - len(prompt_ids))

    kept = len(prompts)
    sorted_totals = sorted(total_lens)
    stats = BudgetStats(
        total=kept + dropped,
        kept=kept,
        dropped=dropped,
        mean_total_tokens=round(sum(total_lens) / kept, 2) if kept else 0.0,
        mean_supervised_tokens=round(sum(sup_lens) / kept, 2) if kept else 0.0,
        p50_total_tokens=_percentile(sorted_totals, 0.50),
        p90_total_tokens=_percentile(sorted_totals, 0.90),
        max_total_tokens=sorted_totals[-1] if sorted_totals else 0,
    )
    prepared = Dataset.from_dict({"prompt": prompts, "completion": completions})
    return prepared, stats


def prepare_fim_datasets(
    train_ds: Any, eval_ds: Any | None, tokenizer: Any, cfg: HarnessConfig
) -> tuple[Any, Any | None, dict[str, BudgetStats]]:
    """Prepare both train and optional validation datasets with identical token budgeting."""
    train_prepared, train_stats = prepare_fim_dataset(train_ds, tokenizer, cfg)
    if len(train_prepared) < 1:
        raise ValueError(
            f"all {train_stats.total} training examples were dropped for exceeding "
            f"max_length={cfg.model.max_length}"
        )
    stats: dict[str, BudgetStats] = {"train": train_stats}
    eval_prepared = None
    if eval_ds is not None:
        eval_prepared, eval_stats = prepare_fim_dataset(eval_ds, tokenizer, cfg)
        stats["val"] = eval_stats
        if len(eval_prepared) < 1:
            eval_prepared = None
    return train_prepared, eval_prepared, stats
