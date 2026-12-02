"""Span selection and context windowing over raw source text.

All offsets are character offsets into a file's ``code``. Every helper returns
slices of the original text, so ``prefix + middle + suffix`` is always an exact
substring of ``code``.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

MULTI_LINE_MIN = 2
MULTI_LINE_MAX = 8
MAX_ATTEMPTS = 20


@dataclass(frozen=True)
class Span:
    start: int
    end: int
    span_type: str


def line_starts(code: str) -> list[int]:
    """Offsets where each ``\\n``-delimited line begins."""
    starts = [0]
    pos = code.find("\n")
    while pos != -1:
        starts.append(pos + 1)
        pos = code.find("\n", pos + 1)
    return starts


def num_lines(code: str, starts: list[int]) -> int:
    if not code:
        return 0
    return len(starts) - (1 if code.endswith("\n") else 0)


def _line_end(code: str, start: int) -> int:
    end = code.find("\n", start)
    return len(code) if end == -1 else end


def _indent(code: str, start: int, end: int) -> int:
    line = code[start:end]
    return len(line) - len(line.lstrip(" \t"))


def ast_span(code: str, starts: list[int], node: dict) -> Span | None:
    """Whole lines ``start_line..end_line`` (1-based, inclusive), trailing newline included."""
    first, last = node["start_line"], node["end_line"]
    if first < 1 or last < first or last > num_lines(code, starts):
        return None
    end = starts[last] if last < len(starts) else len(code)
    return Span(starts[first - 1], end, f"ast:{node['kind']}")


def _usable(code: str, span: Span, min_span: int) -> bool:
    middle = code[span.start : span.end]
    return len(middle) >= min_span and bool(middle.strip())


def random_single_line(
    code: str, starts: list[int], rng: random.Random, min_span: int
) -> Span | None:
    """From line start (after indentation) or mid-line to end of that line."""
    n = num_lines(code, starts)
    for _ in range(MAX_ATTEMPTS if n else 0):
        line_start = starts[rng.randrange(n)]
        line_end = _line_end(code, line_start)
        lo = line_start + _indent(code, line_start, line_end)
        hi = line_end - min_span
        if hi < lo:
            continue
        start = lo if rng.random() < 0.5 else rng.randint(lo, hi)
        span = Span(start, line_end, "random:single_line")
        if _usable(code, span, min_span):
            return span
    return None


def random_multi_line(
    code: str, starts: list[int], rng: random.Random, min_span: int
) -> Span | None:
    """2-8 contiguous lines, starting on a non-blank line at its start or indentation."""
    n = num_lines(code, starts)
    for _ in range(MAX_ATTEMPTS if n >= MULTI_LINE_MIN else 0):
        count = rng.randint(MULTI_LINE_MIN, min(MULTI_LINE_MAX, n))
        first = rng.randrange(n - count + 1)
        line_start = starts[first]
        first_end = _line_end(code, line_start)
        if not code[line_start:first_end].strip():
            continue  # never start a completion on a blank line
        start = line_start
        if rng.random() < 0.5:
            start += _indent(code, line_start, first_end)
        end = _line_end(code, starts[first + count - 1])
        span = Span(start, end, "random:multi_line")
        if _usable(code, span, min_span) and "\n" in code[span.start : span.end]:
            return span
    return None


def fits_window(span: Span, window: int, max_span_ratio: int) -> bool:
    """The middle may use at most ``1 / max_span_ratio`` of the context window."""
    return (span.end - span.start) * max_span_ratio <= window


def context_window(code: str, span: Span, window: int) -> tuple[str, str, str]:
    """Split ``code`` into ``(prefix, middle, suffix)`` around ``span``.

    ``prefix + middle + suffix`` is at most ``window`` characters. The budget is
    shared evenly, unused budget on one side goes to the other, and cuts are
    snapped to line boundaries when possible.
    """
    budget = max(window - (span.end - span.start), 0)
    before, after = span.start, len(code) - span.end
    pre = min(before, budget // 2)
    post = min(after, budget - pre)
    pre = min(before, budget - post)

    p_start = span.start - pre
    if p_start > 0 and code[p_start - 1] != "\n":
        nl = code.find("\n", p_start, span.start)
        if nl != -1:
            p_start = nl + 1

    s_end = span.end + post
    if s_end < len(code):
        nl = code.rfind("\n", span.end, s_end)
        if nl != -1:
            s_end = nl + 1

    return code[p_start : span.start], code[span.start : span.end], code[span.end : s_end]
