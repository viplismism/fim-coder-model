"""Evaluation stage: held-out FIM metrics and the HumanEval-Infilling forgetting check."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.table import Table

from fim_coder.config import HarnessConfig
from fim_coder.evaluation.cache import PhaseCache, adapter_fingerprint, generation_fingerprint
from fim_coder.evaluation.humaneval_infilling import (
    BENCHMARK,
    HumanEvalUnavailableError,
    evaluate_humaneval_infilling,
    load_humaneval_infilling_tasks,
)
from fim_coder.evaluation.inference import (
    attach_adapter,
    budget_fim_prompt,
    build_fim_prompt,
    generate_completions,
    load_eval_model,
    resolve_adapter_path,
)
from fim_coder.evaluation.metrics import (
    aggregate_scores,
    exact_match_transitions,
    file_clustered_bootstrap_ci,
    paired_bootstrap_ci,
    score,
)
from fim_coder.tokenizer import load_tokenizer


def load_held_out(cfg: HarnessConfig) -> tuple[list[dict], int]:
    """Return ``(samples, total)``: the first ``max_samples`` rows of ``test.jsonl`` (or all)."""
    path = Path(cfg.datagen.output_dir) / cfg.repo.name / "test.jsonl"
    if not path.is_file():
        raise FileNotFoundError(
            f"held-out data not found: {path}\nrun `fim-coder datagen --config <path>` first"
        )
    with path.open("r", encoding="utf-8") as fh:
        rows = [json.loads(line) for line in fh if line.strip()]
    if not rows:
        raise ValueError(f"held-out set is empty: {path}")
    limit = cfg.evaluation.max_samples
    return (rows if limit is None else rows[:limit]), len(rows)


def _format_eval_prompt(prefix: str, suffix: str, tokenizer: Any, cfg: HarnessConfig) -> str:
    tokens = cfg.model.fim_tokens
    max_prompt_tokens = max(1, cfg.model.max_length - cfg.evaluation.max_new_tokens)
    prompt = budget_fim_prompt(prefix, suffix, tokenizer, tokens, max_prompt_tokens)
    if prompt is None:
        prompt = budget_fim_prompt(prefix, suffix, tokenizer, tokens, cfg.model.max_length)
    return prompt if prompt is not None else build_fim_prompt(prefix, suffix, tokens)


def _humaneval(tasks: list[dict], completions: list[str]) -> dict:
    """Execute HumanEval tests for already-generated completions (one per task, in order)."""
    by_pair = {(t["prompt"], t["suffix"]): c for t, c in zip(tasks, completions, strict=True)}
    return evaluate_humaneval_infilling(tasks, lambda pairs: [by_pair[p] for p in pairs])


class _Generator:
    """Loads the model only when a phase still has prompts to generate.

    Base phases must all finish before the adapter is attached, because PEFT wraps
    the base model in place.
    """

    def __init__(self, cfg: HarnessConfig, tokenizer: Any, adapter: Path | None) -> None:
        self.cfg, self.tokenizer, self.adapter = cfg, tokenizer, adapter
        self.model: Any = None
        self.adapter_attached = False

    def __call__(self, variant: str, prompts: list[str]) -> list[str]:
        if self.model is None:
            self.model = load_eval_model(self.cfg)
        if variant == "finetuned" and not self.adapter_attached:
            self.model = attach_adapter(self.model, self.adapter)
            self.adapter_attached = True
        elif variant == "base" and self.adapter_attached:
            raise RuntimeError("base-model generation requested after the adapter was attached")
        ev = self.cfg.evaluation
        return generate_completions(
            self.model,
            self.tokenizer,
            prompts,
            batch_size=ev.batch_size,
            max_new_tokens=ev.max_new_tokens,
            tokens=self.cfg.model.fim_tokens,
        )


def _run_phase(
    phase: str,
    variant: str,
    prompts: list[str],
    cache: PhaseCache,
    generate: _Generator,
    batch_size: int,
    console: Console,
) -> tuple[list[str], dict]:
    """Generate what the cache is missing, one batch at a time, and return all completions."""
    unique = len(set(prompts))
    todo = cache.missing(prompts)
    stats = {"prompts": unique, "reused": unique - len(todo), "generated": len(todo)}
    if cache.discarded:
        stats["discarded_stale"] = cache.discarded
        console.print(
            f"{phase}: settings changed since the cached run; discarded {cache.discarded} "
            "stale predictions",
            markup=False,
        )
    if stats["reused"]:
        console.print(
            f"{phase}: reusing {stats['reused']}/{unique} cached predictions", markup=False
        )

    batches = [todo[i : i + batch_size] for i in range(0, len(todo), batch_size)]
    report_every = max(1, len(batches) // 10)
    for n, batch in enumerate(batches, 1):
        cache.add(batch, generate(variant, batch))
        if n % report_every == 0 or n == len(batches):
            done = stats["reused"] + min(n * batch_size, len(todo))
            console.print(f"{phase}: {done}/{unique} predictions", markup=False)
    return [cache.get(p) for p in prompts], stats


def _paired_humaneval(base: dict, finetuned: dict) -> dict:
    """Delta CI (paired bootstrap over tasks) and the 2x2 pass/fail table."""
    base_ids = [r["task_id"] for r in base["results"]]
    if base_ids != [r["task_id"] for r in finetuned["results"]]:
        raise ValueError("base and fine-tuned HumanEval results cover different tasks")
    pairs = [
        (r["passed"], f["passed"])
        for r, f in zip(base["results"], finetuned["results"], strict=True)
    ]
    diffs = [float(f) - float(b) for b, f in pairs]
    return {
        "delta_ci95": paired_bootstrap_ci({"delta": diffs})["delta"],
        "paired_outcomes": {
            "both_pass": sum(b and f for b, f in pairs),
            "base_only": sum(b and not f for b, f in pairs),
            "finetuned_only": sum(f and not b for b, f in pairs),
            "neither": sum(not b and not f for b, f in pairs),
        },
    }


def _humaneval_summary(base: dict | None, finetuned: dict | None, skipped: str | None) -> dict:
    if skipped is not None:
        return {"status": "skipped", "reason": skipped}

    def public(r: dict | None) -> dict | None:
        return None if r is None else {k: v for k, v in r.items() if k != "results"}

    summary = {
        "status": "ok",
        "benchmark": BENCHMARK,
        "metric": "pass@1 (greedy, unit tests executed)",
        "ci_method": "95% Wilson score interval per model; paired bootstrap over tasks for delta",
        "base": public(base),
        "finetuned": public(finetuned),
        "delta_pass_at_1": None,
    }
    if base is not None and finetuned is not None:
        summary["delta_pass_at_1"] = round(finetuned["pass_at_1"] - base["pass_at_1"], 4)
        summary |= _paired_humaneval(base, finetuned)
    return summary


def _write_humaneval_results(path: Path, per_model: dict[str, dict | None]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for model_name, result in per_model.items():
            for row in (result or {}).get("results", []):
                fh.write(json.dumps({"model": model_name, **row}, ensure_ascii=False) + "\n")


def _fmt(value: float | None, signed: bool = False) -> str:
    if value is None:
        return "-"
    return f"{value:+.4f}" if signed else f"{value:.4f}"


def _print_summary(summary: dict, console: Console) -> None:
    metrics = summary["metrics"]
    has_ft = "finetuned" in metrics["models"]
    table = Table(title=f"FIM held-out ({summary['num_samples']} samples)")
    table.add_column("bucket")
    table.add_column("n", justify="right")
    cols = ["EM base", "EditSim base"]
    if has_ft:
        cols = ["EM base", "EM ft", "ΔEM", "EditSim base", "EditSim ft", "ΔEditSim"]
    for col in cols:
        table.add_column(col, justify="right")

    buckets = [("overall", metrics["overall"])]
    buckets += [(g, b) for g, b in metrics["by_group"].items()]
    buckets += [(t, b) for t, b in metrics["by_span_type"].items()]
    for name, b in buckets:
        base = b.get("base") or {}
        cells = [_fmt(base.get("exact_match")), _fmt(base.get("edit_similarity"))]
        if has_ft:
            ft, delta = b.get("finetuned") or {}, b.get("delta") or {}
            cells = [
                _fmt(base.get("exact_match")),
                _fmt(ft.get("exact_match")),
                _fmt(delta.get("exact_match"), signed=True),
                _fmt(base.get("edit_similarity")),
                _fmt(ft.get("edit_similarity")),
                _fmt(delta.get("edit_similarity"), signed=True),
            ]
        table.add_row(name, str(b["count"]), *cells)
    console.print(table)

    he = summary["humaneval_infilling"]
    if he["status"] == "ok":
        line = f"{he['benchmark']} pass@1: base={_fmt(he['base']['pass_at_1'])}"
        if he["finetuned"] is not None:
            line += (
                f" finetuned={_fmt(he['finetuned']['pass_at_1'])}"
                f" delta={_fmt(he['delta_pass_at_1'], signed=True)}"
            )
        console.print(line)
    else:
        console.print(f"HumanEval-Infilling: skipped ({he['reason']})")


def run(cfg: HarnessConfig) -> Path:
    """Evaluate base (and fine-tuned, if an adapter exists); return ``eval_summary.json``."""
    console = Console()
    ev = cfg.evaluation

    samples, total = load_held_out(cfg)
    adapter = resolve_adapter_path(cfg)

    tasks: list[dict] | None = None
    skipped: str | None = None
    if not ev.run_humaneval_infilling:
        skipped = "disabled in config (evaluation.run_humaneval_infilling: false)"
    else:
        try:
            tasks = load_humaneval_infilling_tasks(ev.humaneval_infilling_path)
        except HumanEvalUnavailableError as exc:
            skipped = str(exc)

    out_dir = Path(ev.output_dir) / cfg.repo.name
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = out_dir / "cache" if ev.cache_predictions else None

    tokenizer = load_tokenizer(cfg.model)
    generate = _Generator(cfg, tokenizer, adapter)
    fingerprints = {"base": generation_fingerprint(cfg)}
    if adapter is not None:
        fingerprints["finetuned"] = fingerprints["base"] | {"adapter": adapter_fingerprint(adapter)}

    prompts = [_format_eval_prompt(s["prefix"], s["suffix"], tokenizer, cfg) for s in samples]
    he_prompts = (
        [_format_eval_prompt(t["prompt"], t["suffix"], tokenizer, cfg) for t in tasks]
        if tasks is not None
        else []
    )

    # Phase order matters: every base phase runs before the adapter is attached.
    variants = ["base"] + (["finetuned"] if adapter is not None else [])
    predictions: dict[str, list[str] | None] = {"base": None, "finetuned": None}
    he_results: dict[str, dict | None] = {"base": None, "finetuned": None}
    cache_stats: dict[str, dict] = {}
    for variant in variants:
        for kind, phase_prompts in (("heldout", prompts), ("humaneval", he_prompts)):
            if kind == "humaneval" and tasks is None:
                continue
            phase = f"{kind}.{variant}"
            cache = PhaseCache(
                cache_dir / f"{phase}.jsonl" if cache_dir else None,
                fingerprints[variant] | {"phase": phase},
            )
            completions, cache_stats[phase] = _run_phase(
                phase, variant, phase_prompts, cache, generate, ev.batch_size, console
            )
            if kind == "heldout":
                predictions[variant] = completions
            else:
                he_results[variant] = _humaneval(tasks, completions)

    rows = []
    for i, sample in enumerate(samples):
        row = {
            "path": sample["path"],
            "span_type": sample["span_type"],
            "prefix": sample["prefix"],
            "suffix": sample["suffix"],
            "ground_truth": sample["middle"],
        }
        for name, preds in predictions.items():
            if preds is None:
                row |= {
                    f"{name}_{k}": None for k in ("prediction", "em", "em_stripped", "edit_sim")
                }
                continue
            row[f"{name}_prediction"] = preds[i]
            row |= {f"{name}_{k}": v for k, v in score(preds[i], sample["middle"]).items()}
        rows.append(row)

    with (out_dir / "eval_samples.jsonl").open("w", encoding="utf-8", newline="\n") as fh:
        fh.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    if tasks is not None:
        _write_humaneval_results(out_dir / "humaneval_infilling_results.jsonl", he_results)

    summary = {
        "repo": cfg.repo.name,
        "model": cfg.model.name,
        "adapter_path": str(adapter) if adapter is not None else None,
        "num_samples": len(rows),
        "full_held_out": len(rows) == total,
        "metric_note": "exact match and edit similarity are string comparisons, not pass@1",
        "metrics": aggregate_scores(rows),
        "humaneval_infilling": _humaneval_summary(
            he_results["base"], he_results["finetuned"], skipped
        ),
        "file_level_ci95": file_clustered_bootstrap_ci(rows),
        "exact_match_transitions": exact_match_transitions(rows),
        "prediction_cache": {
            "enabled": cache_dir is not None,
            "dir": str(cache_dir) if cache_dir is not None else None,
            "phases": cache_stats,
        },
    }
    summary_path = out_dir / "eval_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", "utf-8")

    _print_summary(summary, console)
    console.print(f"results: {out_dir}")
    return summary_path
