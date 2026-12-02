"""OpenAI-compatible HTTP API (``/v1/completions``) for FIM autocomplete."""

from __future__ import annotations

import time
import uuid
from typing import Any

from fastapi import FastAPI
from pydantic import BaseModel, Field

from fim_coder import __version__
from fim_coder.config import HarnessConfig
from fim_coder.serving.engine import CompletionEngine


class CompletionRequest(BaseModel):
    model: str | None = None
    prompt: str
    suffix: str | None = None
    max_tokens: int = Field(default=128, ge=1)
    temperature: float = Field(default=0.0, ge=0.0)
    stop: str | list[str] | None = None


def _stops(stop: str | list[str] | None) -> list[str]:
    if stop is None:
        return []
    return [stop] if isinstance(stop, str) else [s for s in stop if s]


def create_app(cfg: HarnessConfig, engine: Any | None = None) -> FastAPI:
    engine = engine if engine is not None else CompletionEngine(cfg)
    model_id = cfg.export.ollama_model_name
    app = FastAPI(title="fim-coder", version=__version__)

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "repo": cfg.repo.name, "model": cfg.model.name}

    @app.get("/v1/models")
    def models() -> dict:
        return {
            "object": "list",
            "data": [{"id": model_id, "object": "model", "owned_by": cfg.repo.name}],
        }

    # Sync handler: FastAPI runs it in a worker thread, so generation never blocks the loop.
    @app.post("/v1/completions")
    def completions(req: CompletionRequest) -> dict:
        result = engine.complete(
            req.prompt,
            suffix=req.suffix,
            max_tokens=req.max_tokens,
            temperature=req.temperature,
            stop=_stops(req.stop),
        )
        return {
            "id": f"cmpl-{uuid.uuid4().hex}",
            "object": "text_completion",
            "created": int(time.time()),
            "model": req.model or model_id,
            "choices": [
                {"text": result["text"], "index": 0, "finish_reason": result["finish_reason"]}
            ],
            "usage": {
                "prompt_tokens": result["prompt_tokens"],
                "completion_tokens": result["completion_tokens"],
                "total_tokens": result["prompt_tokens"] + result["completion_tokens"],
            },
        }

    return app
