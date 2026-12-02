"""Report stage: render eval artifacts as a self-contained HTML comparison page."""

from __future__ import annotations

import json
from pathlib import Path

from rich.console import Console

from fim_coder.config import HarnessConfig
from fim_coder.reporting.html import render_report


def load_eval_artifacts(cfg: HarnessConfig) -> tuple[dict, list[dict]]:
    eval_dir = Path(cfg.evaluation.output_dir) / cfg.repo.name
    summary_path = eval_dir / "eval_summary.json"
    samples_path = eval_dir / "eval_samples.jsonl"
    for path in (summary_path, samples_path):
        if not path.is_file():
            raise FileNotFoundError(
                f"evaluation artifact not found: {path}\nrun `fim-coder eval --config <path>` first"
            )
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if "metrics" not in summary:
        raise ValueError(f"{summary_path} has no 'metrics' section")
    with samples_path.open("r", encoding="utf-8") as fh:
        rows = [json.loads(line) for line in fh if line.strip()]
    return summary, rows


def run(cfg: HarnessConfig) -> Path:
    """Write the HTML report to ``reporting.output_path`` and return its path."""
    summary, rows = load_eval_artifacts(cfg)
    out = Path(cfg.reporting.output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render_report(summary, rows), encoding="utf-8")
    Console().print(f"report: {out.resolve()}", soft_wrap=True, markup=False, highlight=False)
    return out
