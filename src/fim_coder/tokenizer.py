"""Tokenizer loading with a whitespace round-trip guard.

Code completion is unforgiving about whitespace: a tokenizer that drops a
leading space, collapses indentation or "cleans up" spacing during decode
silently corrupts both training targets and generated completions. Training,
evaluation and serving all load tokenizers through :func:`load_tokenizer` so
they share the same check.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from fim_coder.config import FIMTokensConfig, ModelConfig

CODE_PROBES: tuple[str, ...] = (
    'fn main() {\n    let total = add(1, 2);\n    println!("{}", total);\n}\n',
    (
        "impl Store {\n    pub fn get(&self, key: &str) -> Option<&Value> {\n"
        "        self.items.get(key)\n    }\n}\n"
    ),
    (
        "def scale(value, factor=2):\n    if value is None:\n        return 0\n"
        "    return value * factor\n"
    ),
    "class Store:\n    def __init__(self):\n        self.items = {}\n\n",
    "    let spaced = a  +  b ;\n\t\ttabbed();\n\n\n    trailing   \n",
)


def decode_preserving_whitespace(
    tokenizer: Any, token_ids: Sequence[int], *, skip_special_tokens: bool = True
) -> str:
    """Decode without the default spacing clean-up that rewrites code."""
    return tokenizer.decode(
        token_ids,
        skip_special_tokens=skip_special_tokens,
        clean_up_tokenization_spaces=False,
    )


def build_whitespace_probes(fim_tokens: FIMTokensConfig | None = None) -> list[str]:
    """Indented Rust/Python probes, plus a FIM-formatted probe when tokens are given."""
    probes = list(CODE_PROBES)
    if fim_tokens is not None:
        probes.append(
            f"{fim_tokens.begin}fn add(a: i32, b: i32) -> i32 {{\n    "
            f"{fim_tokens.hole}\n}}\n{fim_tokens.end}a + b"
        )
    return probes


def assert_tokenizer_preserves_code_whitespace(
    tokenizer: Any,
    fim_tokens: FIMTokensConfig | None = None,
    probes: list[str] | None = None,
) -> None:
    """Raise ``RuntimeError`` if encode -> decode changes any probe."""
    for probe in probes if probes is not None else build_whitespace_probes(fim_tokens):
        ids = tokenizer.encode(probe, add_special_tokens=False)
        decoded = decode_preserving_whitespace(tokenizer, ids, skip_special_tokens=False)
        if decoded != probe:
            raise RuntimeError(
                "tokenizer does not round-trip code whitespace:\n"
                f"  input:   {probe!r}\n  decoded: {decoded!r}"
            )


def load_tokenizer(cfg: ModelConfig) -> Any:
    """Load the model's tokenizer, configure padding, and enforce the whitespace guard."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(cfg.name)
    tokenizer.padding_side = "right"
    tokenizer.model_max_length = cfg.max_length
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    assert_tokenizer_preserves_code_whitespace(tokenizer, cfg.fim_tokens)
    return tokenizer
