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
    """Write ``train.jsonl``, ``test.jsonl`` and ``manifest.json`` into ``out_dir``."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_files, test_files = split_files(records, cfg.datagen.seed, cfg.datagen.train_split)
    train = build_samples(train_files, cfg, "train")
    test = build_samples(test_files, cfg, "test")
    _write_jsonl(train, out_dir / "train.jsonl")
    _write_jsonl(test, out_dir / "test.jsonl")

    every = train + test
    n_ast = sum(s["span_type"].startswith("ast:") for s in every)
    manifest = {
        "repo": cfg.repo.name,
        "language": cfg.repo.language,
        "seed": cfg.datagen.seed,
        "train_files": len(train_files),
        "test_files": len(test_files),
        "train_samples": len(train),
        "test_samples": len(test),
        "ast_ratio_actual": round(n_ast / len(every), 4) if every else 0.0,
        "random_ratio_actual": round((len(every) - n_ast) / len(every), 4) if every else 0.0,
        "span_type_counts": {"train": _type_counts(train), "test": _type_counts(test)},
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return manifest
