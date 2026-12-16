"""Render an Ollama ``Modelfile`` whose template uses the model's own FIM tokens."""

from __future__ import annotations

import json
from pathlib import Path

from fim_coder.config import HarnessConfig

TEMPERATURE = 0.2
NUM_PREDICT = 128


def render_modelfile(gguf_filename: str, cfg: HarnessConfig) -> str:
    """PSM template when the client sends a suffix, plain continuation otherwise."""
    t = cfg.model.fim_tokens
    template = (
        f"{{{{ if .Suffix }}}}{t.begin}{{{{ .Prompt }}}}{t.hole}{{{{ .Suffix }}}}{t.end}"
        "{{ else }}{{ .Prompt }}{{ end }}"
    )
    lines = [
        f"FROM ./{gguf_filename}",
        "",
        f'TEMPLATE """{template}"""',
        "",
        f"PARAMETER temperature {TEMPERATURE}",
        f"PARAMETER num_ctx {cfg.model.max_length}",
        f"PARAMETER num_predict {NUM_PREDICT}",
    ]
    # json.dumps gives a double-quoted, escaped string literal for each stop token.
    lines += [
        f"PARAMETER stop {json.dumps(token, ensure_ascii=False)}"
        for token in (t.begin, t.hole, t.end)
    ]
    return "\n".join(lines) + "\n"


def write_modelfile(gguf_path: Path, cfg: HarnessConfig, name: str = "Modelfile") -> Path:
    gguf_path = Path(gguf_path)
    path = gguf_path.parent / name
    path.write_text(render_modelfile(gguf_path.name, cfg), encoding="utf-8")
    return path
