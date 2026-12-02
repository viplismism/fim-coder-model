"""QLoRA training stage."""

from __future__ import annotations

import json
import os
import time
from datetime import datetime
from pathlib import Path

import yaml
from rich.console import Console

from fim_coder.config import HarnessConfig
from fim_coder.tokenizer import load_tokenizer
from fim_coder.training.data import load_datasets
from fim_coder.training.qlora import build_lora_config, build_sft_config, load_model


def _new_run_dir(cfg: HarnessConfig) -> Path:
    base = Path(cfg.training.runs_dir) / cfg.repo.name
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir, n = base / stamp, 1
    while run_dir.exists():
        run_dir, n = base / f"{stamp}-{n}", n + 1
    run_dir.mkdir(parents=True)
    return run_dir


def run(cfg: HarnessConfig) -> Path:
    """Fine-tune a LoRA adapter on the datagen output and return the run directory."""
    console = Console()
    started = time.monotonic()

    train_ds, eval_ds = load_datasets(cfg)
    has_eval = eval_ds is not None and len(eval_ds) > 0

    run_dir = _new_run_dir(cfg)
    (run_dir / "config_snapshot.yaml").write_text(
        yaml.safe_dump(cfg.model_dump(mode="json"), sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )

    if cfg.training.wandb_enabled and cfg.training.wandb_project:
        os.environ["WANDB_PROJECT"] = cfg.training.wandb_project

    # The whitespace guard runs here, before the (expensive) model load.
    tokenizer = load_tokenizer(cfg.model)
    model = load_model(cfg)

    from trl import SFTTrainer

    trainer = SFTTrainer(
        model=model,
        args=build_sft_config(cfg, run_dir, has_eval=has_eval),
        train_dataset=train_ds,
        eval_dataset=eval_ds if has_eval else None,
        processing_class=tokenizer,
        peft_config=build_lora_config(cfg.lora),
    )
    result = trainer.train()

    metrics: dict = {
        "repo": cfg.repo.name,
        "model": cfg.model.name,
        "run_dir": str(run_dir),
        "train_samples": len(train_ds),
        "eval_samples": len(eval_ds) if has_eval else 0,
        "train_loss": result.training_loss,
        "global_step": result.global_step,
    }
    if has_eval:
        metrics["eval_loss"] = trainer.evaluate().get("eval_loss")

    adapter_dir = run_dir / "adapter"
    trainer.save_model(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))

    metrics["elapsed_seconds"] = round(time.monotonic() - started, 2)
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")

    eval_note = f" eval_loss={metrics['eval_loss']:.4f}" if has_eval else ""
    console.print(
        f"trained {cfg.model.name} on {metrics['train_samples']} samples "
        f"({metrics['global_step']} steps)\n"
        f"train_loss={metrics['train_loss']:.4f}{eval_note}\n"
        f"adapter: {adapter_dir}"
    )
    return run_dir
