"""Command-line interface for the FIM harness."""

from __future__ import annotations

import argparse
import importlib
import subprocess
import sys
from collections.abc import Sequence

import yaml
from pydantic import ValidationError
from rich.console import Console
from rich.table import Table

from fim_coder.config import HarnessConfig, load_config

# CLI command -> subpackage exposing ``run(cfg)``.
STAGES: dict[str, str] = {
    "datagen": "fim_coder.datagen",
    "train": "fim_coder.training",
    "eval": "fim_coder.evaluation",
    "export": "fim_coder.export",
    "serve": "fim_coder.serving",
    "report": "fim_coder.reporting",
}


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="fim-coder",
        description="Config-driven harness for repo-specific FIM autocomplete models.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    validate = sub.add_parser("validate", help="load and validate a config file")
    validate.add_argument("--config", required=True, help="path to YAML config")

    for name in STAGES:
        stage = sub.add_parser(name, help=f"run the '{name}' stage")
        stage.add_argument("--config", required=True, help="path to YAML config")
    return parser


def _print_summary(cfg: HarnessConfig, console: Console) -> None:
    table = Table(title="Config OK", show_header=False)
    table.add_row("repo", f"{cfg.repo.name} ({cfg.repo.language})")
    table.add_row("source", cfg.repo.url or cfg.repo.local_path or "-")
    table.add_row("model", f"{cfg.model.name} [{cfg.model.fim_style}]")
    table.add_row(
        "datagen",
        f"ast={cfg.datagen.ast_ratio} random={cfg.datagen.random_ratio} "
        f"train_split={cfg.datagen.train_split} seed={cfg.datagen.seed}",
    )
    samples = cfg.evaluation.max_samples
    table.add_row("eval samples", "full held-out set" if samples is None else str(samples))
    table.add_row("humaneval-infilling", str(cfg.evaluation.run_humaneval_infilling))
    console.print(table)


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    out, err = Console(), Console(stderr=True)

    try:
        cfg = load_config(args.config)
    except FileNotFoundError as exc:
        err.print(f"[red]error:[/red] {exc}")
        return 1
    except (ValidationError, yaml.YAMLError) as exc:
        err.print(f"[red]invalid config:[/red] {args.config}\n{exc}")
        return 1
    except (ValueError, TypeError) as exc:
        err.print(f"[red]error:[/red] {exc}")
        return 1

    if args.command == "validate":
        _print_summary(cfg, out)
        return 0

    stage = importlib.import_module(STAGES[args.command])
    try:
        stage.run(cfg)
    except NotImplementedError as exc:
        err.print(f"[yellow]{args.command}:[/yellow] not implemented yet ({exc})")
        return 2
    except (OSError, RuntimeError, ValueError, subprocess.CalledProcessError) as exc:
        err.print(f"[red]{args.command} failed:[/red] {exc}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
