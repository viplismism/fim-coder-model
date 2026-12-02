"""File-level split, AST/random span balancing, and FIM dataset writing."""

from __future__ import annotations

import json
import random
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from fim_coder.config import HarnessConfig
from fim_coder.datagen.fim import format_fim
from fim_coder.datagen.spans import (
    Span,
    ast_span,
    context_window,
    fits_window,
    line_starts,
    random_multi_line,
    random_single_line,
)


@dataclass(frozen=True)
class _Candidate:
    file_index: int
    span: Span
    window: int


def split_files(records: list[dict], seed: int, train_split: float) -> tuple[list, list]:
    """Shuffle files deterministically and split; at least one test file when n >= 2."""
    ordered = sorted(records, key=lambda r: r["path"])
    random.Random(seed).shuffle(ordered)
    n = len(ordered)
    if n < 2:
        return ordered, []
    n_test = min(n - 1, max(1, round(n * (1.0 - train_split))))
    test = sorted(ordered[:n_test], key=lambda r: r["path"])
    train = sorted(ordered[n_test:], key=lambda r: r["path"])
    return train, test


def split_val_files(
    train_records: list[dict], seed: int, n_val_files: int
) -> tuple[list[dict], list[dict]]:
    """Carve ``n_val_files`` file-disjoint validation files from ``train_records``."""
    if n_val_files <= 0 or len(train_records) < 2:
        return sorted(train_records, key=lambda r: r["path"]), []
    ordered = sorted(train_records, key=lambda r: r["path"])
    random.Random(f"{seed}:val").shuffle(ordered)
    n_val = min(len(ordered) - 1, n_val_files)
    val = sorted(ordered[:n_val], key=lambda r: r["path"])
    train = sorted(ordered[n_val:], key=lambda r: r["path"])
    return train, val


def _ast_candidates(files, starts, cfg, rng) -> list[_Candidate]:
    dg = cfg.datagen
    out = []
    for i, record in enumerate(files):
        code = record["code"]
        for node in record["nodes"]:
            span = ast_span(code, starts[i], node)
            if span is None:
                continue
            middle = code[span.start : span.end]
            window = rng.choice(dg.chunk_sizes)
            if (
                len(middle) >= dg.min_span
                and middle.strip()
                and fits_window(span, window, dg.max_span_ratio)
            ):
                out.append(_Candidate(i, span, window))
    return out


def _random_candidates(files, starts, cfg, rng, target: int) -> list[_Candidate]:
    dg = cfg.datagen
    weights = [len(r["code"]) for r in files]
    if target <= 0 or not any(weights):
        return []
    out: list[_Candidate] = []
    seen: set[tuple[int, int, int]] = set()
    for _ in range(target * 20):
        if len(out) >= target:
            break
        i = rng.choices(range(len(files)), weights=weights)[0]
        sampler = random_single_line if rng.random() < 0.5 else random_multi_line
        span = sampler(files[i]["code"], starts[i], rng, dg.min_span)
        window = rng.choice(dg.chunk_sizes)
        if span is None or not fits_window(span, window, dg.max_span_ratio):
            continue
        key = (i, span.start, span.end)
        if key not in seen:
            seen.add(key)
            out.append(_Candidate(i, span, window))
    return out


def build_samples(records: list[dict], cfg: HarnessConfig, split: str) -> list[dict]:
    """Build FIM samples for one split, balanced to ``ast_ratio`` / ``random_ratio``.

    The split size is anchored on the number of usable AST nodes (or files, if
    larger); random spans fill the random share. If fewer random spans can be
    drawn than requested, the AST share is trimmed to keep the ratio.
    """
    dg = cfg.datagen
    rng = random.Random(f"{dg.seed}:{split}")
    files = sorted(records, key=lambda r: r["path"])
    starts = [line_starts(r["code"]) for r in files]

    ast_pool = _ast_candidates(files, starts, cfg, rng)
    total = max(len(ast_pool), len(files))
    if dg.random_ratio == 0:
        n_ast, n_random = len(ast_pool), 0
    elif dg.ast_ratio == 0:
        n_ast, n_random = 0, total
    else:
        n_ast = min(round(total * dg.ast_ratio), len(ast_pool))
        n_random = round(n_ast * dg.random_ratio / dg.ast_ratio)

    randoms = _random_candidates(files, starts, cfg, rng, n_random)
    if dg.ast_ratio and dg.random_ratio and len(randoms) < n_random:
        n_ast = min(n_ast, round(len(randoms) * dg.ast_ratio / dg.random_ratio))

    chosen = rng.sample(ast_pool, n_ast) + randoms
    rng.shuffle(chosen)

    tokens = cfg.model.fim_tokens
    samples = []
    for cand in chosen:
        record = files[cand.file_index]
        prefix, middle, suffix = context_window(record["code"], cand.span, cand.window)
        samples.append(
            {
                "path": record["path"],
                "span_type": cand.span.span_type,
                "prefix": prefix,
                "suffix": suffix,
                "middle": middle,
                "text": format_fim(prefix, middle, suffix, tokens),
            }
        )
    return samples


def _write_jsonl(samples: list[dict], path: Path) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        fh.writelines(json.dumps(sample, ensure_ascii=False) + "\n" for sample in samples)


def _type_counts(samples: list[dict]) -> dict[str, int]:
    return dict(sorted(Counter(s["span_type"] for s in samples).items()))


def generate(records: list[dict], cfg: HarnessConfig, out_dir: str | Path) -> dict:
    """Write ``train.jsonl``, optional ``val.jsonl``, ``test.jsonl`` and ``manifest.json``."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_files, test_files = split_files(records, cfg.datagen.seed, cfg.datagen.train_split)
    val_files: list[dict] = []
    if cfg.datagen.val_split > 0.0 and len(train_files) >= 2:
        n_val = max(1, round(len(records) * cfg.datagen.val_split))
        train_files, val_files = split_val_files(train_files, cfg.datagen.seed, n_val)

    train = build_samples(train_files, cfg, "train")
    val = build_samples(val_files, cfg, "val") if val_files else []
    test = build_samples(test_files, cfg, "test")
    _write_jsonl(train, out_dir / "train.jsonl")
    if val_files:
        _write_jsonl(val, out_dir / "val.jsonl")
    _write_jsonl(test, out_dir / "test.jsonl")

    every = train + val + test
    n_ast = sum(s["span_type"].startswith("ast:") for s in every)
    span_counts = {"train": _type_counts(train), "test": _type_counts(test)}
    manifest: dict = {
        "repo": cfg.repo.name,
        "language": cfg.repo.language,
        "seed": cfg.datagen.seed,
        "train_files": len(train_files),
        "test_files": len(test_files),
        "train_samples": len(train),
        "test_samples": len(test),
        "ast_ratio_actual": round(n_ast / len(every), 4) if every else 0.0,
        "random_ratio_actual": round((len(every) - n_ast) / len(every), 4) if every else 0.0,
        "span_type_counts": span_counts,
    }
    if val_files:
        manifest["val_files"] = len(val_files)
        manifest["val_samples"] = len(val)
        span_counts["val"] = _type_counts(val)
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return manifest


def carve_val_split(data_dir: str | Path, *, n_files: int = 30, seed: int = 42) -> dict:
    """Carve a file-disjoint ``val.jsonl`` from an existing ``train.jsonl``.

    Leaves ``test.jsonl`` untouched for final evaluation only and updates
    ``manifest.json`` if present.
    """
    out_dir = Path(data_dir)
    train_path = out_dir / "train.jsonl"
    val_path = out_dir / "val.jsonl"
    test_path = out_dir / "test.jsonl"
    if not train_path.is_file():
        raise FileNotFoundError(f"train.jsonl not found: {train_path}")

    with train_path.open("r", encoding="utf-8") as fh:
        rows = [json.loads(line) for line in fh if line.strip()]
    if not rows:
        raise ValueError(f"train.jsonl is empty: {train_path}")

    unique_paths = sorted({r["path"] for r in rows})
    if len(unique_paths) < 2:
        raise ValueError(f"need at least 2 files in train.jsonl to carve val split (got {len(unique_paths)})")

    test_paths: set[str] = set()
    if test_path.is_file():
        with test_path.open("r", encoding="utf-8") as fh:
            test_paths = {json.loads(line)["path"] for line in fh if line.strip()}
        overlap = set(unique_paths) & test_paths
        if overlap:
            raise ValueError(f"train.jsonl and test.jsonl share {len(overlap)} file(s)")

    shuffled = list(unique_paths)
    random.Random(f"{seed}:val").shuffle(shuffled)
    n_val = min(len(shuffled) - 1, max(1, n_files))
    val_paths = set(shuffled[:n_val])

    new_train = [r for r in rows if r["path"] not in val_paths]
    val_rows = [r for r in rows if r["path"] in val_paths]
    train_paths = {r["path"] for r in new_train}
    assert train_paths.isdisjoint(val_paths)
    assert val_paths.isdisjoint(test_paths)

    tmp_train = out_dir / "train.jsonl.tmp"
    tmp_val = out_dir / "val.jsonl.tmp"
    _write_jsonl(new_train, tmp_train)
    _write_jsonl(val_rows, tmp_val)
    tmp_val.replace(val_path)
    tmp_train.replace(train_path)

    summary = {
        "train_files": len(train_paths),
        "val_files": len(val_paths),
        "test_files": len(test_paths),
        "train_samples": len(new_train),
        "val_samples": len(val_rows),
    }

    manifest_path = out_dir / "manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["train_files"] = len(train_paths)
        manifest["val_files"] = len(val_paths)
        manifest["train_samples"] = len(new_train)
        manifest["val_samples"] = len(val_rows)
        counts = manifest.setdefault("span_type_counts", {})
        counts["train"] = _type_counts(new_train)
        counts["val"] = _type_counts(val_rows)
        manifest_path.write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
    return summary
