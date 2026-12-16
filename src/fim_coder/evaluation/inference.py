"""FIM prompting, greedy generation, and adapter resolution.

``torch``, ``transformers`` and ``peft`` are imported inside functions so that
importing this module stays cheap.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from fim_coder.config import FIMTokensConfig, HarnessConfig
from fim_coder.datagen.fim import budget_fim_prompt, build_fim_prompt
from fim_coder.tokenizer import decode_preserving_whitespace

__all__ = [
    "attach_adapter",
    "budget_fim_prompt",
    "build_fim_prompt",
    "clean_completion",
    "cut_at_stop_ids",
    "generate_completions",
    "inference_device_map",
    "load_eval_model",
    "resolve_adapter_path",
    "truncate_at",
]


def truncate_at(text: str, markers: Sequence[str | None]) -> str:
    """Cut ``text`` at the earliest occurrence of any non-empty marker."""
    cut = len(text)
    for marker in markers:
        if marker:
            pos = text.find(marker)
            if pos != -1:
                cut = min(cut, pos)
    return text[:cut]


def clean_completion(text: str, tokens: FIMTokensConfig, eos_token: str | None = None) -> str:
    """Stop at EOS or any FIM sentinel; leading indentation is kept as-is."""
    return truncate_at(text, [eos_token, tokens.begin, tokens.hole, tokens.end])


def resolve_adapter_path(cfg: HarnessConfig) -> Path | None:
    """``serving.adapter_path`` if set, else the newest ``<runs_dir>/<repo>/*/adapter``.

    Returns ``None`` when nothing has been trained yet.
    """
    if cfg.serving.adapter_path:
        path = Path(cfg.serving.adapter_path).expanduser()
        if not path.is_dir():
            raise FileNotFoundError(f"serving.adapter_path does not exist: {path}")
        return path

    runs = Path(cfg.training.runs_dir) / cfg.repo.name
    adapters = [p for p in runs.glob("*/adapter") if p.is_dir()]
    if not adapters:
        return None
    return max(adapters, key=lambda p: (p.stat().st_mtime, p.parent.name))


def inference_device_map() -> dict[str, int | str]:
    """Place the whole model on one device: the current CUDA GPU, else the CPU.

    ``device_map="auto"`` plans placement from the free memory CUDA reports. On
    unified-memory GPUs (e.g. NVIDIA GB10) that figure excludes reclaimable page
    cache, so with another process holding memory it silently offloaded layers to
    disk and generation crawled. Pinning fails loudly (OOM) instead.
    """
    import torch

    if torch.cuda.is_available():
        return {"": torch.cuda.current_device()}
    return {"": "cpu"}


def load_eval_model(cfg: HarnessConfig) -> Any:
    """Base model for inference, quantized the same way it was trained, on a single device."""
    from transformers import AutoModelForCausalLM

    from fim_coder.training.qlora import build_bnb_config, resolve_dtype

    model = AutoModelForCausalLM.from_pretrained(
        cfg.model.name,
        quantization_config=build_bnb_config(cfg.quantization),
        device_map=inference_device_map(),
        torch_dtype=resolve_dtype(cfg.quantization.compute_dtype),
    )
    model.eval()
    return model


def attach_adapter(model: Any, adapter_path: Path) -> Any:
    from peft import PeftModel

    model = PeftModel.from_pretrained(model, str(adapter_path))
    model.eval()
    return model


def cut_at_stop_ids(ids: list[int], stop_ids: set[int]) -> tuple[list[int], bool]:
    """Drop everything from the first stop id; report whether one was found."""
    for i, token_id in enumerate(ids):
        if token_id in stop_ids:
            return ids[:i], True
    return ids, False


def generate_completions(
    model: Any,
    tokenizer: Any,
    prompts: list[str],
    *,
    batch_size: int,
    max_new_tokens: int,
    tokens: FIMTokensConfig,
) -> list[str]:
    """Greedy, batched, left-padded generation; returns cleaned middles only."""
    import torch

    stop_ids = {i for i in (tokenizer.eos_token_id, tokenizer.pad_token_id) if i is not None}
    original_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    completions: list[str] = []
    try:
        for start in range(0, len(prompts), batch_size):
            batch = prompts[start : start + batch_size]
            enc = tokenizer(batch, return_tensors="pt", padding=True).to(model.device)
            with torch.no_grad():
                # Only ids and mask: some tokenizers add token_type_ids, which
                # decoder-only models reject in generate().
                out = model.generate(
                    input_ids=enc["input_ids"],
                    attention_mask=enc["attention_mask"],
                    do_sample=False,
                    max_new_tokens=max_new_tokens,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                )
            prompt_len = enc["input_ids"].shape[1]
            for row in out[:, prompt_len:].tolist():
                ids, _ = cut_at_stop_ids(row, stop_ids)
                text = decode_preserving_whitespace(tokenizer, ids, skip_special_tokens=False)
                completions.append(clean_completion(text, tokens, tokenizer.eos_token))
    finally:
        tokenizer.padding_side = original_side
    return completions
