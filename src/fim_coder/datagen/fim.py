"""Fill-in-the-middle prompt formatting and token-budgeted context trimming.

Training, evaluation, and serving all build FIM prompts through
:func:`budget_fim_prompt` so context trimming around the hole is identical
across every stage.
"""

from __future__ import annotations

from typing import Any, Literal

from fim_coder.config import FIMTokensConfig
from fim_coder.tokenizer import decode_preserving_whitespace

DEFAULT_PREFIX_SHARE = 0.75


def build_fim_prompt(prefix: str, suffix: str, tokens: FIMTokensConfig) -> str:
    """PSM prompt without the middle: ``begin prefix hole suffix end``."""
    return f"{tokens.begin}{prefix}{tokens.hole}{suffix}{tokens.end}"


def format_fim(prefix: str, middle: str, suffix: str, tokens: FIMTokensConfig) -> str:
    """Prefix-suffix-middle layout: ``begin prefix hole suffix end middle``."""
    return f"{build_fim_prompt(prefix, suffix, tokens)}{middle}"


def _encode(tokenizer: Any, text: str, *, add_special_tokens: bool) -> list[int]:
    return list(tokenizer.encode(text, add_special_tokens=add_special_tokens))


def _decode_clean_slice(
    tokenizer: Any,
    ids: list[int],
    *,
    trim_side: Literal["left", "right"],
    allow_replacement: bool,
) -> tuple[str, int]:
    """Decode ``ids`` preserving whitespace, dropping any split UTF-8 byte at the cut."""
    if not ids:
        return "", 0
    lo, hi = 0, len(ids)
    while lo < hi:
        text = decode_preserving_whitespace(tokenizer, ids[lo:hi], skip_special_tokens=False)
        if allow_replacement:
            return text, hi - lo
        if trim_side == "left" and text.startswith("\ufffd"):
            lo += 1
        elif trim_side == "right" and text.endswith("\ufffd"):
            hi -= 1
        else:
            return text, hi - lo
    return "", 0


def _allocate_context(
    p_len: int, s_len: int, budget: int, prefix_share: float
) -> tuple[int, int]:
    """Split ``budget`` between prefix and suffix with unused share redistributed."""
    if budget <= 0:
        return 0, 0
    if p_len + s_len <= budget:
        return p_len, s_len
    p_target = round(budget * prefix_share)
    s_target = budget - p_target
    if p_len < p_target:
        p_keep = p_len
        s_keep = min(s_len, budget - p_keep)
    elif s_len < s_target:
        s_keep = s_len
        p_keep = min(p_len, budget - s_keep)
    else:
        p_keep, s_keep = p_target, s_target
    return p_keep, s_keep


def budget_fim_prompt(
    prefix: str,
    suffix: str,
    tokenizer: Any,
    tokens: FIMTokensConfig,
    max_prompt_tokens: int,
    *,
    prefix_share: float = DEFAULT_PREFIX_SHARE,
) -> str | None:
    """Trim ``prefix`` (from the left) and ``suffix`` (from the right) to fit ``max_prompt_tokens``.

    Keeps the context nearest the hole with ``prefix_share`` (default 3:1) of the
    context budget, redistributing any unused share to the other side. Returns
    ``None`` when even the empty FIM prompt exceeds ``max_prompt_tokens``.
    """
    empty_prompt = build_fim_prompt("", "", tokens)
    overhead = len(_encode(tokenizer, empty_prompt, add_special_tokens=True))
    if max_prompt_tokens < overhead:
        return None

    ctx_budget = max_prompt_tokens - overhead
    p_ids = _encode(tokenizer, prefix, add_special_tokens=False)
    s_ids = _encode(tokenizer, suffix, add_special_tokens=False)
    p_len, s_len = len(p_ids), len(s_ids)
    p_keep, s_keep = _allocate_context(p_len, s_len, ctx_budget, prefix_share)

    p_has_repl = "\ufffd" in prefix
    s_has_repl = "\ufffd" in suffix

    while True:
        if p_keep >= p_len:
            p_text = prefix
        else:
            p_text, p_keep = _decode_clean_slice(
                tokenizer,
                p_ids[p_len - p_keep :],
                trim_side="left",
                allow_replacement=p_has_repl,
            )
        if s_keep >= s_len:
            s_text = suffix
        else:
            s_text, s_keep = _decode_clean_slice(
                tokenizer,
                s_ids[:s_keep],
                trim_side="right",
                allow_replacement=s_has_repl,
            )

        prompt = build_fim_prompt(p_text, s_text, tokens)
        prompt_len = len(_encode(tokenizer, prompt, add_special_tokens=True))
        if prompt_len <= max_prompt_tokens:
            return prompt

        overflow = prompt_len - max_prompt_tokens
        if p_keep == 0 and s_keep == 0:
            return None
        # Shave the overflow from the side exceeding its target share first.
        while overflow > 0 and (p_keep > 0 or s_keep > 0):
            if s_keep == 0 or (p_keep > 0 and p_keep * (1.0 - prefix_share) >= s_keep * prefix_share):
                step = min(overflow, p_keep)
                p_keep -= step
                overflow -= step
            else:
                step = min(overflow, s_keep)
                s_keep -= step
                overflow -= step


def budget_fim_example(
    prefix: str,
    middle: str,
    suffix: str,
    tokenizer: Any,
    tokens: FIMTokensConfig,
    max_length: int,
    *,
    prefix_share: float = DEFAULT_PREFIX_SHARE,
) -> tuple[str, str] | None:
    """Build ``(prompt, completion)`` fitting ``max_length`` tokens including EOS.

    ``completion`` is ``middle`` followed by ``tokenizer.eos_token`` (when set
    and not already present). Returns ``None`` if ``middle + eos`` plus the FIM
    and BOS overhead alone exceed ``max_length``.
    """
    eos = getattr(tokenizer, "eos_token", None) or ""
    completion = middle if (not eos or middle.endswith(eos)) else f"{middle}{eos}"
    comp_ids = _encode(tokenizer, completion, add_special_tokens=False)
    if not comp_ids:
        return None

    max_prompt_tokens = max_length - len(comp_ids)
    for _ in range(8):
        prompt = budget_fim_prompt(
            prefix,
            suffix,
            tokenizer,
            tokens,
            max_prompt_tokens,
            prefix_share=prefix_share,
        )
        if prompt is None:
            return None

        prompt_ids = _encode(tokenizer, prompt, add_special_tokens=True)
        full_ids = _encode(tokenizer, prompt + completion, add_special_tokens=True)
        if len(full_ids) <= max_length:
            if len(full_ids) <= len(prompt_ids):
                return None
            return prompt, completion
        max_prompt_tokens -= len(full_ids) - max_length

    return None
