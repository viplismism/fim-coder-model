"""Fill-in-the-middle prompt formatting and token-budgeted context trimming.

Training, evaluation, and serving all build FIM prompts through
:func:`budget_fim_prompt` so context trimming around the hole is identical
across every stage.
"""

from __future__ import annotations

from collections.abc import Sequence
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


def _batch_encode(
    tokenizer: Any, texts: Sequence[str], *, add_special_tokens: bool
) -> list[list[int]]:
    """Batch-tokenize via Rust-parallel ``tokenizer(...)`` when available."""
    if not texts:
        return []
    if callable(tokenizer):
        try:
            enc = tokenizer(
                list(texts),
                add_special_tokens=add_special_tokens,
                padding=False,
                truncation=False,
            )
            return [list(ids) for ids in enc["input_ids"]]
        except TypeError:
            pass
    return [_encode(tokenizer, t, add_special_tokens=add_special_tokens) for t in texts]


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


def _slice_prompt_from_ids(
    prefix: str,
    suffix: str,
    p_ids: list[int],
    s_ids: list[int],
    tokenizer: Any,
    tokens: FIMTokensConfig,
    ctx_budget: int,
    prefix_share: float,
) -> tuple[str, int, int]:
    """Slice ``prefix`` (left) and ``suffix`` (right) to ``ctx_budget`` tokens."""
    p_len, s_len = len(p_ids), len(s_ids)
    p_keep, s_keep = _allocate_context(p_len, s_len, ctx_budget, prefix_share)
    if p_keep >= p_len:
        p_text = prefix
    else:
        p_text, p_keep = _decode_clean_slice(
            tokenizer,
            p_ids[p_len - p_keep :],
            trim_side="left",
            allow_replacement="\ufffd" in prefix,
        )
    if s_keep >= s_len:
        s_text = suffix
    else:
        s_text, s_keep = _decode_clean_slice(
            tokenizer,
            s_ids[:s_keep],
            trim_side="right",
            allow_replacement="\ufffd" in suffix,
        )
    return build_fim_prompt(p_text, s_text, tokens), p_keep, s_keep


def budget_fim_prompt(
    prefix: str,
    suffix: str,
    tokenizer: Any,
    tokens: FIMTokensConfig,
    max_prompt_tokens: int,
    *,
    prefix_share: float = DEFAULT_PREFIX_SHARE,
    _overhead: int | None = None,
    _prefix_ids: list[int] | None = None,
    _suffix_ids: list[int] | None = None,
) -> str | None:
    """Trim ``prefix`` (from the left) and ``suffix`` (from the right) to fit ``max_prompt_tokens``.

    Keeps the context nearest the hole with ``prefix_share`` (default 3:1) of the
    context budget, redistributing any unused share to the other side. Returns
    ``None`` when even the empty FIM prompt exceeds ``max_prompt_tokens``.
    """
    overhead = (
        _overhead
        if _overhead is not None
        else len(_encode(tokenizer, build_fim_prompt("", "", tokens), add_special_tokens=True))
    )
    if max_prompt_tokens < overhead:
        return None

    ctx_budget = max_prompt_tokens - overhead
    p_ids = (
        _prefix_ids
        if _prefix_ids is not None
        else _encode(tokenizer, prefix, add_special_tokens=False)
    )
    s_ids = (
        _suffix_ids
        if _suffix_ids is not None
        else _encode(tokenizer, suffix, add_special_tokens=False)
    )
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
            if s_keep == 0 or (
                p_keep > 0 and p_keep * (1.0 - prefix_share) >= s_keep * prefix_share
            ):
                step = min(overflow, p_keep)
                p_keep -= step
                overflow -= step
            else:
                step = min(overflow, s_keep)
                s_keep -= step
                overflow -= step


def _append_eos(middle: str, tokenizer: Any) -> str:
    eos = getattr(tokenizer, "eos_token", None) or ""
    return middle if (not eos or middle.endswith(eos)) else f"{middle}{eos}"


def budget_fim_example(
    prefix: str,
    middle: str,
    suffix: str,
    tokenizer: Any,
    tokens: FIMTokensConfig,
    max_length: int,
    *,
    prefix_share: float = DEFAULT_PREFIX_SHARE,
    _overhead: int | None = None,
    _prefix_ids: list[int] | None = None,
    _suffix_ids: list[int] | None = None,
    _comp_ids: list[int] | None = None,
) -> tuple[str, str] | None:
    """Build ``(prompt, completion)`` fitting ``max_length`` tokens including EOS.

    ``completion`` is ``middle`` followed by ``tokenizer.eos_token`` (when set
    and not already present). Returns ``None`` if ``middle + eos`` plus the FIM
    and BOS overhead alone exceed ``max_length``.
    """
    completion = _append_eos(middle, tokenizer)
    comp_ids = (
        _comp_ids
        if _comp_ids is not None
        else _encode(tokenizer, completion, add_special_tokens=False)
    )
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
            _overhead=_overhead,
            _prefix_ids=_prefix_ids,
            _suffix_ids=_suffix_ids,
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


def budget_fim_examples_batch(
    prefixes: Sequence[str],
    middles: Sequence[str],
    suffixes: Sequence[str],
    tokenizer: Any,
    tokens: FIMTokensConfig,
    max_length: int,
    *,
    prefix_share: float = DEFAULT_PREFIX_SHARE,
    batch_size: int = 1024,
) -> tuple[list[str], list[str], list[int], list[int], int]:
    """Batch-accelerated equivalent of :func:`budget_fim_example` for training datasets.

    Returns ``(prompts, completions, prompt_lens, total_lens, dropped)``.
    """
    overhead = len(_encode(tokenizer, build_fim_prompt("", "", tokens), add_special_tokens=True))
    prompts_out: list[str] = []
    completions_out: list[str] = []
    prompt_lens_out: list[int] = []
    total_lens_out: list[int] = []
    dropped = 0

    n = len(prefixes)
    for start in range(0, n, batch_size):
        end = min(n, start + batch_size)
        b_pre = prefixes[start:end]
        b_mid = middles[start:end]
        b_suf = suffixes[start:end]
        b_comp = [_append_eos(m, tokenizer) for m in b_mid]

        p_ids_list = _batch_encode(tokenizer, b_pre, add_special_tokens=False)
        s_ids_list = _batch_encode(tokenizer, b_suf, add_special_tokens=False)
        c_ids_list = _batch_encode(tokenizer, b_comp, add_special_tokens=False)

        cand_idx: list[int] = []
        cand_prompts: list[str] = []
        cand_comps: list[str] = []
        cand_fulls: list[str] = []

        for i in range(end - start):
            c_ids = c_ids_list[i]
            if not c_ids:
                dropped += 1
                continue
            max_prompt_tokens = max_length - len(c_ids)
            if max_prompt_tokens < overhead:
                dropped += 1
                continue
            prompt, _, _ = _slice_prompt_from_ids(
                b_pre[i],
                b_suf[i],
                p_ids_list[i],
                s_ids_list[i],
                tokenizer,
                tokens,
                max_prompt_tokens - overhead,
                prefix_share,
            )
            cand_idx.append(i)
            cand_prompts.append(prompt)
            cand_comps.append(b_comp[i])
            cand_fulls.append(prompt + b_comp[i])

        if not cand_prompts:
            continue

        # Verify exact tokenized lengths in parallel; only re-shave edge cases that overflow.
        p_ver = _batch_encode(tokenizer, cand_prompts, add_special_tokens=True)
        f_ver = _batch_encode(tokenizer, cand_fulls, add_special_tokens=True)

        for k, i in enumerate(cand_idx):
            p_len_v = len(p_ver[k])
            f_len_v = len(f_ver[k])
            if f_len_v <= max_length and f_len_v > p_len_v:
                prompts_out.append(cand_prompts[k])
                completions_out.append(cand_comps[k])
                prompt_lens_out.append(p_len_v)
                total_lens_out.append(f_len_v)
            else:
                pair = budget_fim_example(
                    b_pre[i],
                    b_mid[i],
                    b_suf[i],
                    tokenizer,
                    tokens,
                    max_length,
                    prefix_share=prefix_share,
                    _overhead=overhead,
                    _prefix_ids=p_ids_list[i],
                    _suffix_ids=s_ids_list[i],
                    _comp_ids=c_ids_list[i],
                )
                if pair is None:
                    dropped += 1
                    continue
                p_fixed, c_fixed = pair
                p_ids_f = _encode(tokenizer, p_fixed, add_special_tokens=True)
                f_ids_f = _encode(tokenizer, p_fixed + c_fixed, add_special_tokens=True)
                prompts_out.append(p_fixed)
                completions_out.append(c_fixed)
                prompt_lens_out.append(len(p_ids_f))
                total_lens_out.append(len(f_ids_f))

    return prompts_out, completions_out, prompt_lens_out, total_lens_out, dropped
