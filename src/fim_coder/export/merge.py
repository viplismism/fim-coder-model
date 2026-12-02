"""Merge a LoRA adapter into its base model and save full-precision weights."""

from __future__ import annotations

from pathlib import Path

from fim_coder.config import HarnessConfig
from fim_coder.tokenizer import load_tokenizer


def merge_adapter(cfg: HarnessConfig, adapter_path: Path, merged_dir: Path) -> Path:
    """Load the unquantized base model, fold the adapter in, and save safetensors + tokenizer.

    Merging needs the base weights in full precision (``compute_dtype``), not
    the 4-bit training copy, so this needs enough RAM/VRAM for the full model.
    """
    from peft import PeftModel
    from transformers import AutoModelForCausalLM

    from fim_coder.training.qlora import resolve_dtype

    tokenizer = load_tokenizer(cfg.model)
    base = AutoModelForCausalLM.from_pretrained(
        cfg.model.name,
        torch_dtype=resolve_dtype(cfg.quantization.compute_dtype),
        device_map="auto",
    )
    merged = PeftModel.from_pretrained(base, str(adapter_path)).merge_and_unload()

    merged_dir = Path(merged_dir)
    merged_dir.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(str(merged_dir), safe_serialization=True)
    tokenizer.save_pretrained(str(merged_dir))
    return merged_dir
