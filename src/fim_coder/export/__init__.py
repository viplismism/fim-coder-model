"""Export stage: merge the LoRA adapter, convert to GGUF, and write an Ollama Modelfile."""

from __future__ import annotations

from pathlib import Path

from rich.console import Console

from fim_coder.config import HarnessConfig
from fim_coder.evaluation.inference import resolve_adapter_path
from fim_coder.export.gguf import convert_to_gguf, find_llama_cpp
from fim_coder.export.merge import merge_adapter
from fim_coder.export.ollama import write_modelfile


def run(cfg: HarnessConfig) -> Path:
    """Run merge -> GGUF -> Modelfile and return the export directory. Nothing is published."""
    console = Console()
    adapter = resolve_adapter_path(cfg)
    if adapter is None:
        raise FileNotFoundError(
            f"no trained adapter under {Path(cfg.training.runs_dir) / cfg.repo.name}\n"
            "run `fim-coder train --config <path>` first, or set serving.adapter_path"
        )
    find_llama_cpp()  # fail before the (slow) merge if llama.cpp is missing

    export_dir = Path(cfg.export.output_dir) / cfg.repo.name
    merged = merge_adapter(cfg, adapter, export_dir / "merged")
    gguf = convert_to_gguf(
        merged, export_dir, cfg.export.ollama_model_name, cfg.export.quantization
    )
    modelfile = write_modelfile(gguf, cfg)

    console.print(
        f"adapter:   {adapter}\n"
        f"merged:    {merged}\n"
        f"gguf:      {gguf}\n"
        f"modelfile: {modelfile}\n"
        "register locally with:\n"
        f"  ollama create {cfg.export.ollama_model_name} -f {modelfile}",
        # Keep paths and the ollama command on one line each so they stay copy-pasteable.
        soft_wrap=True,
        markup=False,
        highlight=False,
    )
    return export_dir
