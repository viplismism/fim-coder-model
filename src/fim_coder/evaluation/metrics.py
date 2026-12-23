"""String-matching metrics for FIM completions and their aggregation.

These metrics compare text only; nothing is executed. They are reported as
Exact Match and Edit Similarity, never as ``pass@1``, which is reserved for
execution-verified benchmarks (see ``humaneval_infilling``).

Confidence intervals: bucket means get a paired percentile bootstrap over
samples (the same resampled rows for base, fine-tuned and their difference);
binomial rates such as ``pass@1`` get a Wilson score interval. A separate
file-clustered bootstrap resamples held-out files. ``numpy`` is imported
lazily, only when a bootstrap actually runs.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Sequence

MODELS = ("base", "finetuned")
# row-field suffix -> summary metric name
METRIC_FIELDS = {
    "em": "exact_match",
    "em_stripped": "exact_match_stripped",
    "edit_sim": "edit_similarity",
}
GROUPS = ("ast", "random")

CI_LEVEL = 0.95
N_BOOT = 2000
CI_SEED = 0
FILE_CI_N_BOOT = 10_000
FILE_CI_SEED = 0
_Z95 = 1.959963984540054


def exact_match(prediction: str, target: str) -> bool:
    return prediction == target


def exact_match_stripped(prediction: str, target: str) -> bool:
    return prediction.strip() == target.strip()


def levenshtein(a: str, b: str) -> int:
    """Character-level edit distance (insert, delete, substitute)."""
    # Common prefixes/suffixes never change the distance; trimming them keeps
    # near-identical completions cheap.
    start = 0
    while start < len(a) and start < len(b) and a[start] == b[start]:
        start += 1
    a, b = a[start:], b[start:]
    while a and b and a[-1] == b[-1]:
        a, b = a[:-1], b[:-1]
    if len(a) < len(b):
        a, b = b, a
    if not b:
        return len(a)

    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        current = [i]
        for j, cb in enumerate(b, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (ca != cb)))
        previous = current
    return previous[-1]


def edit_similarity(prediction: str, target: str) -> float:
    """``1 - levenshtein / max(len)``, in ``[0, 1]``; two empty strings score ``1.0``."""
    if not prediction and not target:
        return 1.0
    return 1.0 - levenshtein(prediction, target) / max(len(prediction), len(target), 1)


def wilson_interval(successes: int, n: int, z: float = _Z95) -> list[float] | None:
    """95% Wilson score interval for a binomial rate; ``None`` when ``n == 0``."""
    if n <= 0:
        return None
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return [round(max(0.0, centre - half), 4), round(min(1.0, centre + half), 4)]


def paired_bootstrap_ci(
    columns: dict[str, Sequence[float]],
    *,
    n_boot: int = N_BOOT,
    seed: int = CI_SEED,
    level: float = CI_LEVEL,
) -> dict[str, list[float] | None]:
    """Percentile CI of each column's mean, resampling the same rows for every column.

    Columns are per-row values (e.g. base EM, fine-tuned EM, and their
    difference). Sharing the resampled indices keeps the interval of a
    difference column paired. Fewer than two rows gives ``None``.
    """
    lengths = {len(values) for values in columns.values()}
    if len(lengths) > 1:
        raise ValueError("all columns must have the same length")
    n = lengths.pop() if lengths else 0
    if n < 2:
        return dict.fromkeys(columns)

    import numpy as np

    idx = np.random.default_rng(seed).integers(0, n, size=(n_boot, n))
    alpha = (1.0 - level) / 2
    out: dict[str, list[float] | None] = {}
    for name, values in columns.items():
        means = np.asarray(values, dtype=float)[idx].mean(axis=1)
        lo, hi = np.quantile(means, [alpha, 1.0 - alpha])
        out[name] = [round(float(lo), 4), round(float(hi), 4)]
    return out


def file_clustered_bootstrap_ci(
    rows: list[dict],
    *,
    n_boot: int = FILE_CI_N_BOOT,
    seed: int = FILE_CI_SEED,
    level: float = CI_LEVEL,
) -> dict:
    """Cluster bootstrap of paired deltas, resampling held-out files with replacement.

    Each resample draws ``n_files`` files and pools every sample that belongs to
    a drawn file (a file drawn twice contributes its samples twice). The reported
    interval is the percentile CI of the pooled mean of per-sample
    ``finetuned - base``. Rows must carry ``path`` plus paired ``base_*`` /
    ``finetuned_*`` scores. Fewer than two files in a bucket yields ``None``.
    """
    models = models_present(rows)
    if "base" not in models or "finetuned" not in models:
        return {}

    def _bucket(bucket_rows: list[dict]) -> dict:
        by_file: dict[str, list[dict]] = defaultdict(list)
        for row in bucket_rows:
            by_file[str(row["path"])].append(row)
        files = sorted(by_file)
        n_files = len(files)
        out: dict = {
            "samples": len(bucket_rows),
            "files": n_files,
            "resamples_used": 0,
        }
        if n_files < 2 or not bucket_rows:
            out["exact_match"] = {"delta": None, "ci95": None}
            out["edit_similarity"] = {"delta": None, "ci95": None}
            return out

        import numpy as np

        rng = np.random.default_rng(seed)
        draws = rng.integers(0, n_files, size=(n_boot, n_files))
        alpha = (1.0 - level) / 2
        deltas = {
            "exact_match": [
                float(r["finetuned_em"]) - float(r["base_em"]) for r in bucket_rows
            ],
            "edit_similarity": [
                float(r["finetuned_edit_sim"]) - float(r["base_edit_sim"]) for r in bucket_rows
            ],
        }
        point = {
            name: round(sum(values) / len(values), 4) if values else None
            for name, values in deltas.items()
        }
        file_index = {path: i for i, path in enumerate(files)}
        sample_file = np.asarray([file_index[str(r["path"])] for r in bucket_rows], dtype=int)
        for name, values in deltas.items():
            arr = np.asarray(values, dtype=float)
            means = np.empty(n_boot, dtype=float)
            for b in range(n_boot):
                counts = np.bincount(draws[b], minlength=n_files)
                weights = counts[sample_file]
                total = weights.sum()
                means[b] = float((arr * weights).sum() / total) if total else 0.0
            lo, hi = np.quantile(means, [alpha, 1.0 - alpha])
            out[name] = {
                "delta": point[name],
                "ci95": [round(float(lo), 4), round(float(hi), 4)],
            }
        out["resamples_used"] = n_boot
        return out

    by_group: dict[str, list[dict]] = {g: [] for g in GROUPS}
    for row in rows:
        group = span_group(row["span_type"])
        if group:
            by_group[group].append(row)
    return {
        "method": (
            "cluster (file-level) percentile bootstrap: resample held-out files "
            "with replacement, delta = pooled mean of per-sample (finetuned - base) "
            "over all samples in the resampled files"
        ),
        "unit": "file",
        "n_files": len({str(r["path"]) for r in rows}),
        "n_resamples": n_boot,
        "seed": seed,
        "level": level,
        "overall": _bucket(rows),
        "by_group": {g: _bucket(by_group[g]) for g in GROUPS},
    }


def exact_match_transitions(rows: list[dict]) -> dict:
    """Count paired exact-match flips between the base and fine-tuned models."""
    models = models_present(rows)
    empty = {
        "miss_to_hit": 0,
        "hit_to_miss": 0,
        "both_hit": 0,
        "both_miss": 0,
        "net": 0,
    }
    if "base" not in models or "finetuned" not in models:
        return {
            "metric": "exact_match",
            "overall": dict(empty),
            "by_group": {g: dict(empty) for g in GROUPS},
        }

    def _count(bucket_rows: list[dict]) -> dict:
        miss_to_hit = hit_to_miss = both_hit = both_miss = 0
        for row in bucket_rows:
            base_hit = bool(row["base_em"])
            ft_hit = bool(row["finetuned_em"])
            if not base_hit and ft_hit:
                miss_to_hit += 1
            elif base_hit and not ft_hit:
                hit_to_miss += 1
            elif base_hit and ft_hit:
                both_hit += 1
            else:
                both_miss += 1
        return {
            "miss_to_hit": miss_to_hit,
            "hit_to_miss": hit_to_miss,
            "both_hit": both_hit,
            "both_miss": both_miss,
            "net": miss_to_hit - hit_to_miss,
        }

    by_group: dict[str, list[dict]] = {g: [] for g in GROUPS}
    for row in rows:
        group = span_group(row["span_type"])
        if group:
            by_group[group].append(row)
    return {
        "metric": "exact_match",
        "overall": _count(rows),
        "by_group": {g: _count(by_group[g]) for g in GROUPS},
    }


def score(prediction: str, target: str) -> dict:
    """Per-sample scores keyed by row-field suffix (``em``, ``em_stripped``, ``edit_sim``)."""
    return {
        "em": exact_match(prediction, target),
        "em_stripped": exact_match_stripped(prediction, target),
        "edit_sim": round(edit_similarity(prediction, target), 4),
    }


def span_group(span_type: str) -> str | None:
    head = span_type.split(":", 1)[0]
    return head if head in GROUPS else None


def models_present(rows: list[dict]) -> list[str]:
    """Models whose scores are present (not ``None``) on every row."""
    return [
        m
        for m in MODELS
        if rows and all(row.get(f"{m}_{f}") is not None for row in rows for f in METRIC_FIELDS)
    ]


def _bucket(rows: list[dict], models: list[str], *, ci: bool, n_boot: int, seed: int) -> dict:
    out: dict = {"count": len(rows)}
    columns: dict[str, list[float]] = {}
    for m in models:
        out[m] = {}
        for f, name in METRIC_FIELDS.items():
            values = [float(r[f"{m}_{f}"]) for r in rows]
            columns[f"{m}.{name}"] = values
            out[m][name] = round(sum(values) / len(values), 4) if rows else None
    paired = "base" in models and "finetuned" in models
    if paired:
        out["delta"] = {}
        for name in METRIC_FIELDS.values():
            base, ft = columns[f"base.{name}"], columns[f"finetuned.{name}"]
            columns[f"delta.{name}"] = [b - a for a, b in zip(base, ft, strict=True)]
            out["delta"][name] = (
                round(out["finetuned"][name] - out["base"][name], 4) if rows else None
            )
    if ci:
        intervals = paired_bootstrap_ci(columns, n_boot=n_boot, seed=seed)
        keys = [*models, "delta"] if paired else list(models)
        out["ci95"] = {
            k: {name: intervals[f"{k}.{name}"] for name in METRIC_FIELDS.values()} for k in keys
        }
    return out


def aggregate_scores(
    rows: list[dict], *, ci: bool = True, n_boot: int = N_BOOT, seed: int = CI_SEED
) -> dict:
    """Aggregate per-sample scores into ``overall``, ``by_group`` and ``by_span_type``.

    Rows carry ``span_type`` plus ``base_em`` / ``base_em_stripped`` /
    ``base_edit_sim`` and, optionally, the same ``finetuned_*`` fields. Each
    bucket has ``count``, a block per model with mean ``exact_match``,
    ``exact_match_stripped`` and ``edit_similarity``, and ``delta``
    (finetuned - base) when both models were scored. With ``ci`` (default),
    each bucket also has ``ci95``: 95% paired-bootstrap intervals for every
    model metric and delta.
    """
    models = models_present(rows)
    by_group: dict[str, list[dict]] = {g: [] for g in GROUPS}
    by_type: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_type[row["span_type"]].append(row)
        group = span_group(row["span_type"])
        if group:
            by_group[group].append(row)
    opts = {"ci": ci, "n_boot": n_boot, "seed": seed}
    result = {
        "models": models,
        "overall": _bucket(rows, models, **opts),
        "by_group": {g: _bucket(by_group[g], models, **opts) for g in GROUPS},
        "by_span_type": {t: _bucket(by_type[t], models, **opts) for t in sorted(by_type)},
    }
    if ci:
        result["ci"] = {
            "level": CI_LEVEL,
            "method": "paired percentile bootstrap over held-out samples",
            "n_boot": n_boot,
            "seed": seed,
        }
    return result
