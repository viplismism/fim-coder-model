"""String-matching metrics for FIM completions and their aggregation.

These metrics compare text only; nothing is executed. They are reported as
Exact Match and Edit Similarity, never as ``pass@1``, which is reserved for
execution-verified benchmarks (see ``humaneval_infilling``).
"""

from __future__ import annotations

from collections import defaultdict

MODELS = ("base", "finetuned")
# row-field suffix -> summary metric name
METRIC_FIELDS = {
    "em": "exact_match",
    "em_stripped": "exact_match_stripped",
    "edit_sim": "edit_similarity",
}
GROUPS = ("ast", "random")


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


def _bucket(rows: list[dict], models: list[str]) -> dict:
    out: dict = {"count": len(rows)}
    for m in models:
        out[m] = {
            name: (round(sum(float(r[f"{m}_{f}"]) for r in rows) / len(rows), 4) if rows else None)
            for f, name in METRIC_FIELDS.items()
        }
    if "base" in models and "finetuned" in models:
        out["delta"] = {
            name: (
                round(out["finetuned"][name] - out["base"][name], 4)
                if out["base"][name] is not None
                else None
            )
            for name in METRIC_FIELDS.values()
        }
    return out


def aggregate_scores(rows: list[dict]) -> dict:
    """Aggregate per-sample scores into ``overall``, ``by_group`` and ``by_span_type``.

    Rows carry ``span_type`` plus ``base_em`` / ``base_em_stripped`` /
    ``base_edit_sim`` and, optionally, the same ``finetuned_*`` fields. Each
    bucket has ``count``, a block per model with mean ``exact_match``,
    ``exact_match_stripped`` and ``edit_similarity``, and ``delta``
    (finetuned - base) when both models were scored.
    """
    models = models_present(rows)
    by_group: dict[str, list[dict]] = {g: [] for g in GROUPS}
    by_type: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_type[row["span_type"]].append(row)
        group = span_group(row["span_type"])
        if group:
            by_group[group].append(row)
    return {
        "models": models,
        "overall": _bucket(rows, models),
        "by_group": {g: _bucket(by_group[g], models) for g in GROUPS},
        "by_span_type": {t: _bucket(by_type[t], models) for t in sorted(by_type)},
    }
