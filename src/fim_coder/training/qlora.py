"""Builders for the quantized base model, LoRA adapter and SFT arguments.

Heavy libraries (torch, transformers, peft, trl) are imported inside each
function so commands that never train stay lightweight.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fim_coder.config import HarnessConfig, LoraConfig, QuantizationConfig

_DTYPES = ("bfloat16", "float16", "float32")


def resolve_dtype(name: str) -> Any:
    """Map a dtype name from config to the ``torch.dtype``."""
    if name not in _DTYPES:
        raise ValueError(f"unsupported dtype {name!r}; expected one of {', '.join(_DTYPES)}")
    import torch

    return getattr(torch, name)


def build_bnb_config(cfg: QuantizationConfig) -> Any:
    """4-bit ``BitsAndBytesConfig``, or ``None`` when quantization is disabled."""
    if not cfg.load_in_4bit:
        return None
    from transformers import BitsAndBytesConfig

    return BitsAndBytesConfig(
        load_in_4bit=cfg.load_in_4bit,
        bnb_4bit_quant_type=cfg.bnb_4bit_quant_type,
        bnb_4bit_use_double_quant=cfg.bnb_4bit_use_double_quant,
        bnb_4bit_compute_dtype=resolve_dtype(cfg.compute_dtype),
    )


def build_lora_config(cfg: LoraConfig) -> Any:
    from peft import LoraConfig as PeftLoraConfig

    return PeftLoraConfig(
        task_type="CAUSAL_LM",
        r=cfg.r,
        lora_alpha=cfg.alpha,
        lora_dropout=cfg.dropout,
        bias=cfg.bias,
        target_modules=list(cfg.target_modules),
    )


def build_sft_config(cfg: HarnessConfig, output_dir: Path, *, has_eval: bool) -> Any:
    """``trl.SFTConfig`` for trl 0.17 / transformers 4.49.

    The sequence limit is passed as ``max_length``: in trl 0.17 ``max_seq_length``
    is a deprecated alias that is copied into ``max_length`` anyway.
    """
    from trl import SFTConfig

    t = cfg.training
    eval_kwargs: dict[str, Any] = (
        {
            "eval_strategy": "steps",
            "eval_steps": t.eval_steps,
            "load_best_model_at_end": True,
            "metric_for_best_model": "eval_loss",
        }
        if has_eval
        else {"eval_strategy": "no", "load_best_model_at_end": False}
    )
    return SFTConfig(
        output_dir=str(output_dir),
        num_train_epochs=t.num_epochs,
        per_device_train_batch_size=t.per_device_batch_size,
        gradient_accumulation_steps=t.gradient_accumulation_steps,
        learning_rate=t.learning_rate,
        warmup_steps=t.warmup_steps,
        lr_scheduler_type=t.lr_scheduler_type,
        weight_decay=t.weight_decay,
        max_grad_norm=t.max_grad_norm,
        optim=t.optim,
        bf16=t.bf16,
        gradient_checkpointing=t.gradient_checkpointing,
        gradient_checkpointing_kwargs=(
            {"use_reentrant": False} if t.gradient_checkpointing else None
        ),
        seed=t.seed,
        save_steps=t.save_steps,
        save_total_limit=3,
        logging_steps=t.logging_steps,
        max_length=cfg.model.max_length,
        completion_only_loss=True,
        report_to="wandb" if t.wandb_enabled else "none",
        push_to_hub=False,
        **eval_kwargs,
    )


def load_model(cfg: HarnessConfig) -> Any:
    """Load the base model, quantized and prepared for k-bit training when configured."""
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(
        cfg.model.name,
        quantization_config=build_bnb_config(cfg.quantization),
        device_map="auto",
        torch_dtype=resolve_dtype(cfg.quantization.compute_dtype),
    )
    if cfg.training.gradient_checkpointing:
        model.config.use_cache = False
    if cfg.quantization.load_in_4bit:
        from peft import prepare_model_for_kbit_training

        model = prepare_model_for_kbit_training(
            model,
            use_gradient_checkpointing=cfg.training.gradient_checkpointing,
            gradient_checkpointing_kwargs=(
                {"use_reentrant": False} if cfg.training.gradient_checkpointing else None
            ),
        )
    return model
