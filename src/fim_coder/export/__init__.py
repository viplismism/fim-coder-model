"""Export stage: merge the LoRA adapter, convert to GGUF, and write Ollama Modelfiles."""

from __future__ import annotations

import importlib.util
from pathlib import Path

from rich.console import Console

from fim_coder.config import HarnessConfig
from fim_coder.evaluation.inference import resolve_adapter_path
from fim_coder.export.gguf import convert_to_gguf, find_llama_cpp
from fim_coder.export.merge import merge_adapter
from fim_coder.export.ollama import write_modelfile


def _check_converter_deps() -> None:
    """llama.cpp's converter runs in this interpreter; fail before the slow merge if it can't."""
    if importlib.util.find_spec("sentencepiece") is None:
        raise RuntimeError(
            "sentencepiece is not installed; llama.cpp's convert_hf_to_gguf.py needs it.\n"
            "reinstall fim-coder (`pip install -e .`) or `pip install sentencepiece`"
        )


def run(cfg: HarnessConfig) -> Path:
    """Run merge -> GGUF (one file per quantization) -> Modelfiles; return the export dir.

    Writes ``Modelfile`` for the first (primary) quantization and ``Modelfile.<quant>``
    for every quantization. Nothing is published.
    """
    console = Console()
    adapter = resolve_adapter_path(cfg)
    if adapter is None:
        raise FileNotFoundError(
            f"no trained adapter under {Path(cfg.training.runs_dir) / cfg.repo.name}\n"
            "run `fim-coder train --config <path>` first, or set serving.adapter_path"
        )
    find_llama_cpp()  # fail before the (slow) merge if llama.cpp is missing
    _check_converter_deps()

    name = cfg.export.ollama_model_name
    quants = cfg.export.quantization
    export_dir = Path(cfg.export.output_dir) / cfg.repo.name
    merged = merge_adapter(cfg, adapter, export_dir / "merged")
    ggufs = convert_to_gguf(merged, export_dir, name, quants)

    write_modelfile(ggufs[0], cfg)
    lines = [f"adapter:   {adapter}", f"merged:    {merged}"]
    commands = []
    for quant, gguf in zip(quants, ggufs, strict=True):
        modelfile = write_modelfile(gguf, cfg, name=f"Modelfile.{quant}")
        lines.append(f"gguf:      {gguf}")
        commands.append(f"  ollama create {name}:{quant} -f {modelfile}")
    lines.append(f"modelfile: {export_dir / 'Modelfile'} (-> {ggufs[0].name})")

    console.print(
        "\n".join([*lines, "register locally with:", *commands]),
        # Keep paths and the ollama commands on one line each so they stay copy-pasteable.
        soft_wrap=True,
        markup=False,
        highlight=False,
    )
    return export_dir
