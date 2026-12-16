"""Convert merged Hugging Face weights to a quantized GGUF file with llama.cpp."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

CONVERT_SCRIPT = "convert_hf_to_gguf.py"
QUANTIZE_BIN = "llama-quantize"
SETUP_HINT = (
    "llama.cpp tools not found. Either set LLAMA_CPP_DIR to a built llama.cpp checkout:\n"
    "  git clone https://github.com/ggml-org/llama.cpp && cd llama.cpp\n"
    "  cmake -B build && cmake --build build --config Release --target llama-quantize\n"
    "  pip install -r requirements/requirements-convert_hf_to_gguf.txt\n"
    "  export LLAMA_CPP_DIR=$PWD\n"
    f"or put {CONVERT_SCRIPT} and {QUANTIZE_BIN} on PATH."
)


def find_llama_cpp() -> tuple[Path, Path]:
    """Return ``(convert_hf_to_gguf.py, llama-quantize)`` or raise ``RuntimeError``."""
    root = os.environ.get("LLAMA_CPP_DIR")
    if root:
        base = Path(root).expanduser()
        convert: Path | None = base / CONVERT_SCRIPT
        candidates = (
            base / QUANTIZE_BIN,
            base / "build" / "bin" / QUANTIZE_BIN,
            base / "bin" / QUANTIZE_BIN,
        )
        quantize = next((p for p in candidates if p.is_file()), None)
    else:
        found_convert, found_quantize = shutil.which(CONVERT_SCRIPT), shutil.which(QUANTIZE_BIN)
        convert = Path(found_convert) if found_convert else None
        quantize = Path(found_quantize) if found_quantize else None

    missing = []
    if convert is None or not convert.is_file():
        missing.append(CONVERT_SCRIPT)
    if quantize is None:
        missing.append(QUANTIZE_BIN)
    if missing:
        raise RuntimeError(f"missing {', '.join(missing)}. {SETUP_HINT}")
    return convert, quantize


def convert_to_gguf(
    merged_dir: Path, out_dir: Path, model_name: str, quantizations: str | Sequence[str]
) -> list[Path]:
    """HF safetensors -> ``<name>-f16.gguf`` -> one ``<name>-<quant>.gguf`` per quantization.

    The f16 conversion runs once; the f16 file is kept so further quantizations can
    be produced without reconverting. Returns the quantized paths in the given order.
    """
    quants = [quantizations] if isinstance(quantizations, str) else list(quantizations)
    if not quants:
        raise ValueError("at least one quantization is required")
    convert, quantize = find_llama_cpp()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    f16 = out_dir / f"{model_name}-f16.gguf"
    subprocess.run(
        [sys.executable, str(convert), str(merged_dir), "--outfile", str(f16), "--outtype", "f16"],
        check=True,
    )
    outputs = []
    for quant in quants:
        quantized = out_dir / f"{model_name}-{quant}.gguf"
        subprocess.run([str(quantize), str(f16), str(quantized), quant.upper()], check=True)
        outputs.append(quantized)
    return outputs
