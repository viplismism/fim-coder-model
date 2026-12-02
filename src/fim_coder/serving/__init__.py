"""OpenAI-compatible FIM serving stage."""

from __future__ import annotations

from rich.console import Console

from fim_coder.config import HarnessConfig


def run(cfg: HarnessConfig) -> None:
    """Load the model up front (so guard or load errors fail fast), then serve until stopped."""
    import uvicorn

    from fim_coder.serving.app import create_app
    from fim_coder.serving.engine import CompletionEngine

    engine = CompletionEngine(cfg)
    engine.load()
    adapter = engine.adapter_path or "none (base model)"
    Console().print(
        f"serving {cfg.model.name} (adapter: {adapter}) on "
        f"http://{cfg.serving.host}:{cfg.serving.port}/v1/completions"
    )
    uvicorn.run(create_app(cfg, engine), host=cfg.serving.host, port=cfg.serving.port)
