"""String-matching metrics for FIM completions and their aggregation.

These metrics compare text only; nothing is executed. They are reported as
Exact Match and Edit Similarity, never as ``pass@1``, which is reserved for
execution-verified benchmarks (see ``humaneval_infilling``).

Confidence intervals: bucket means get a paired percentile bootstrap over
samples (the same resampled rows for base, fine-tuned and their difference);
binomial rates such as ``pass@1`` get a Wilson score interval. ``numpy`` is
imported lazily, only when a bootstrap actually runs.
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
