"""Fill-in-the-middle prompt formatting."""

from __future__ import annotations

from fim_coder.config import FIMTokensConfig


def format_fim(prefix: str, middle: str, suffix: str, tokens: FIMTokensConfig) -> str:
    """Prefix-suffix-middle layout: ``begin prefix hole suffix end middle``."""
    return f"{tokens.begin}{prefix}{tokens.hole}{suffix}{tokens.end}{middle}"
