#!/usr/bin/env python3
"""Generate all blog visuals for the FIM reth post into ``blog/assets/``.

Produces:
- 6 GitHub-style code comparison cards (standalone HTML + 2x PNG)
- 5 publication charts (SVG + 2x PNG)
- 1 dark-editor hero animation comparing base overrun vs adapter EOS (MP4 + GIF)

CPU-only. Reads real outputs from ``results/reth/eval_samples.jsonl``,
``results/reth/eval_summary.json``, and ``trainer_state.json``.
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import math
import os
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

import imageio_ffmpeg
import matplotlib
import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFont

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SAMPLES = REPO_ROOT / "results" / "reth" / "eval_samples.jsonl"
DEFAULT_SUMMARY = REPO_ROOT / "results" / "reth" / "eval_summary.json"
DEFAULT_TRAINER_STATE = (
    REPO_ROOT / "runs" / "reth" / "20261202-212204" / "checkpoint-4606" / "trainer_state.json"
)
DEFAULT_OUT_DIR = REPO_ROOT / "blog" / "assets"

# Clean minimal palette shared across cards, charts, and video.
INK = "#1f2328"
MUTED = "#656d76"
GRID = "#eaeef2"
BORDER = "#d0d7de"
BG_WHITE = "#ffffff"
BASE_COLOR = "#cf222e"
BASE_SOFT = "#ffebe9"
ADAPTER_COLOR = "#0969da"
ADAPTER_SOFT = "#ddf4ff"
EXPECTED_COLOR = "#1f883d"
EXPECTED_SOFT = "#e6ffec"


@dataclass(frozen=True)
class CardSpec:
    slug: str
    category: str
    title: str
    sample_id: int
    max_base_lines: int = 8
    prefix_lines: int = 3
    suffix_lines: int = 3


def load_samples(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def find_overrun_ids(samples: list[dict]) -> list[int]:
    """Return 0-based indices where base starts with ground truth and keeps going (the 69)."""
    return [
        i
        for i, r in enumerate(samples)
        if not r["base_em"]
        and r["ground_truth"]
        and r["base_prediction"].startswith(r["ground_truth"])
        and len(r["base_prediction"]) > len(r["ground_truth"])
    ]


def select_examples(samples: list[dict]) -> tuple[list[CardSpec], int]:
    """Select the 6 real examples (cards) and 1 real overrun case (hero video).

    Prefers curated sample IDs when present and matching their invariants, with
    deterministic programmatic fallbacks so the script also works on other repos.
    """
    overrun_set = set(find_overrun_ids(samples))

    def _pick(preferred: int, predicate) -> int:
        if 0 <= preferred < len(samples) and predicate(preferred, samples[preferred]):
            return preferred
        for i, r in enumerate(samples):
            if predicate(i, r):
                return i
        raise ValueError(f"No sample matched selection criterion (preferred={preferred})")

    overrun_1 = _pick(
        320,
        lambda i, r: i in overrun_set and r["finetuned_em"] and r["span_type"] == "ast:function",
    )
    overrun_2 = _pick(
        1,
        lambda i, r: i in overrun_set
        and i != overrun_1
        and r["finetuned_em"]
        and len(r["ground_truth"].splitlines()) >= 2,
    )
    use_1 = _pick(
        207,
        lambda i, r: r["span_type"] == "ast:use"
        and r["finetuned_em"]
        and not r["base_em"]
        and bool(r["base_prediction"].strip()),
    )
    use_2 = _pick(
        272,
        lambda i, r: i != use_1
        and r["span_type"] == "ast:use"
        and r["finetuned_em"]
        and not r["base_em"]
        and bool(r["base_prediction"].strip()),
    )
    single_line = _pick(
        121,
        lambda i, r: r["span_type"] == "random:single_line"
        and r["finetuned_em"]
        and not r["base_em"]
        and bool(r["base_prediction"].strip()),
    )
    func_failure = _pick(
        9,
        lambda i, r: r["span_type"] == "ast:function"
        and not r["finetuned_em"]
        and not r["base_em"]
        and bool(r["finetuned_prediction"].strip()),
    )

    specs = [
        CardSpec(
            slug="card_01_overrun_drop",
            category="overrun_1",
            title="Function Implementation · Base Overrun",
            sample_id=overrun_1,
            max_base_lines=8,
            prefix_lines=3,
            suffix_lines=3,
        ),
        CardSpec(
            slug="card_02_overrun_peers",
            category="overrun_2",
            title="Multi-Line Completion · Base Overrun",
            sample_id=overrun_2,
            max_base_lines=8,
            prefix_lines=3,
            suffix_lines=3,
        ),
        CardSpec(
            slug="card_03_use_runtime",
            category="use_win_1",
            title="Crate Import · Internal Crate Layout",
            sample_id=use_1,
            max_base_lines=6,
            prefix_lines=3,
            suffix_lines=3,
        ),
        CardSpec(
            slug="card_04_use_primitives",
            category="use_win_2",
            title="Crate Import · Workspace Trait Split",
            sample_id=use_2,
            max_base_lines=6,
            prefix_lines=3,
            suffix_lines=3,
        ),
        CardSpec(
            slug="card_05_single_line_account",
            category="single_line_win",
            title="Single-Line Completion · Mid-Token Cursor",
            sample_id=single_line,
            max_base_lines=6,
            prefix_lines=3,
            suffix_lines=2,
        ),
        CardSpec(
            slug="card_06_function_failure",
            category="function_failure",
            title="Function Implementation · Honest Failure",
            sample_id=func_failure,
            max_base_lines=8,
            prefix_lines=3,
            suffix_lines=3,
        ),
    ]
    return specs, overrun_1


# ---------------------------------------------------------------------------
# Font & browser helpers
# ---------------------------------------------------------------------------

_MONO_CANDIDATES = (
    "/System/Library/Fonts/SFNSMono.ttf",
    "/System/Library/Fonts/Menlo.ttc",
    "/System/Library/Fonts/Monaco.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
)

_SANS_CANDIDATES = (
    "/System/Library/Fonts/SFNS.ttf",
    "/System/Library/Fonts/HelveticaNeue.ttc",
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
)

_SANS_BOLD_CANDIDATES = (
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/System/Library/Fonts/SFNS.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
)


def _find_font(candidates: tuple[str, ...]) -> str | None:
    for p in candidates:
        if os.path.isfile(p):
            return p
    mpl_fonts = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
    for fallback in ("DejaVuSansMono.ttf", "DejaVuSans.ttf"):
        cand = mpl_fonts / fallback
        if cand.is_file():
            return str(cand)
    return None


def load_font(candidates: tuple[str, ...], size: int) -> ImageFont.FreeTypeFont:
    path = _find_font(candidates)
    if path:
        return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def find_chromium() -> str | None:
    env_bin = os.environ.get("FIM_VISUALS_BROWSER")
    if env_bin and os.path.isfile(env_bin):
        return env_bin
    for name in ("chromium", "chromium-browser", "google-chrome", "brave-browser"):
        found = shutil.which(name)
        if found:
            return found
    mac_paths = (
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
        "/Applications/Brave Browser.app/Contents/MacOS/Brave Browser",
        "/Applications/Chromium.app/Contents/MacOS/Chromium",
    )
    for path in mac_paths:
        if os.path.isfile(path):
            return path
    return None


# ---------------------------------------------------------------------------
# Code comparison cards (GitHub-style HTML + 2x PNG)
# ---------------------------------------------------------------------------


def _split_code_lines(text: str) -> list[str]:
    if not text:
        return [""]
    lines = text.splitlines()
    return lines if lines else [""]


def _prepare_card_rows(sample: dict, spec: CardSpec) -> dict:
    """Prepare structured prefix, 3 stacked middles, and suffix rows."""
    prefix = sample["prefix"]
    suffix = sample["suffix"]
    gt = sample["ground_truth"]
    base = sample["base_prediction"]
    ft = sample["finetuned_prediction"]

    inline_prefix = ""
    if prefix and not prefix.endswith("\n"):
        full_prefix_lines = prefix.splitlines()
        inline_prefix = full_prefix_lines[-1] if full_prefix_lines else ""
        prior_lines = full_prefix_lines[:-1]
    else:
        prior_lines = prefix.splitlines()

    ctx_prefix = prior_lines[-spec.prefix_lines :] if spec.prefix_lines > 0 else []
    while len(ctx_prefix) > 1 and not ctx_prefix[0].strip():
        ctx_prefix = ctx_prefix[1:]

    raw_suffix_lines = suffix.splitlines()
    if raw_suffix_lines and not raw_suffix_lines[0].strip() and not inline_prefix:
        raw_suffix_lines = raw_suffix_lines[1:]
    ctx_suffix = raw_suffix_lines[: spec.suffix_lines]

    def _build_block(text: str, max_lines: int | None = None) -> tuple[list[tuple[str, str]], int]:
        lines = _split_code_lines(text)
        truncated = 0
        if max_lines is not None and len(lines) > max_lines:
            truncated = len(lines) - max_lines
            lines = lines[:max_lines]
        out: list[tuple[str, str]] = []
        for idx, line in enumerate(lines):
            if idx == 0 and inline_prefix:
                out.append((inline_prefix, line))
            else:
                out.append(("", line))
        return out, truncated

    exp_lines, _ = _build_block(gt)
    base_lines, base_trunc = _build_block(base, max_lines=spec.max_base_lines)
    ft_lines, ft_trunc = _build_block(ft, max_lines=spec.max_base_lines)

    return {
        "prefix": ctx_prefix,
        "expected": exp_lines,
        "baseline": base_lines,
        "baseline_truncated": base_trunc,
        "finetuned": ft_lines,
        "finetuned_truncated": ft_trunc,
        "suffix": ctx_suffix,
        "inline_prefix": inline_prefix,
    }


def render_card_html(sample: dict, spec: CardSpec) -> str:
    """Render a standalone GitHub-style code comparison card HTML document."""
    rows = _prepare_card_rows(sample, spec)
    prefix_start = 1
    mid_start = prefix_start + len(rows["prefix"])
    suffix_start = mid_start + len(rows["expected"])

    table_rows: list[str] = []

    def _add_row(lineno: str, code_html: str, row_cls: str) -> None:
        table_rows.append(
            f'<tr class="{row_cls}">'
            f'<td class="ln">{lineno}</td>'
            f'<td class="code"><code>{code_html}</code></td>'
            f"</tr>"
        )

    for idx, line in enumerate(rows["prefix"]):
        cls = "row-ctx row-ctx-first" if idx == 0 else "row-ctx"
        _add_row(str(prefix_start + idx), html.escape(line) or " ", cls)

    def _add_block(lines: list[tuple[str, str]], cls: str, truncated: int) -> None:
        for idx, (pre, mid) in enumerate(lines):
            if pre:
                body = f'<span class="inline-pre">{html.escape(pre)}</span>{html.escape(mid)}'
            else:
                body = html.escape(mid) or " "
            _add_row(str(mid_start + idx), body, cls)
        if truncated > 0:
            _add_row(
                "…",
                f'<span class="trunc">... (+{truncated} more lines generated past hole)</span>',
                f"{cls} row-trunc",
            )

    _add_block(rows["expected"], "row-expected", 0)
    _add_block(rows["baseline"], "row-baseline", rows["baseline_truncated"])
    _add_block(rows["finetuned"], "row-finetuned", rows["finetuned_truncated"])

    for idx, line in enumerate(rows["suffix"]):
        _add_row(str(suffix_start + idx), html.escape(line) or " ", "row-ctx")

    meta_text = (
        f"{sample['path']} · {sample['span_type']} · sample #{spec.sample_id} "
        f"(base EditSim {sample['base_edit_sim']:.2f} → adapter {sample['finetuned_edit_sim']:.2f})"
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(spec.title)} — Code Comparison</title>
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html, body {{
    background: #ffffff;
    color: {INK};
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Helvetica, Arial, sans-serif;
    -webkit-font-smoothing: antialiased;
  }}
  body {{
    padding: 16px;
    display: flex;
    justify-content: center;
  }}
  .card {{
    width: 920px;
    background: #ffffff;
    border: 1px solid {BORDER};
    border-radius: 10px;
    overflow: hidden;
    box-shadow: 0 1px 3px rgba(31, 35, 40, 0.06);
  }}
  .card-head {{
    display: flex;
    align-items: baseline;
    justify-content: space-between;
    padding: 14px 20px;
    border-bottom: 1px solid #d8dee4;
    background: #ffffff;
  }}
  .card-head h1 {{
    font-size: 16px;
    font-weight: 600;
    color: {INK};
    letter-spacing: -0.01em;
  }}
  .card-head .sub {{
    font-size: 13px;
    color: {MUTED};
    font-weight: 400;
  }}
  .card-meta {{
    padding: 14px 20px 12px;
    background: #ffffff;
  }}
  .card-meta .title {{
    font-size: 14px;
    font-weight: 600;
    color: {INK};
    margin-bottom: 3px;
  }}
  .card-meta .desc {{
    font-size: 12.5px;
    color: {MUTED};
    display: flex;
    justify-content: space-between;
    gap: 12px;
    flex-wrap: wrap;
  }}
  .card-meta .path {{
    font-family: "SF Mono", Menlo, Monaco, Consolas, "DejaVu Sans Mono", monospace;
    font-size: 11.5px;
    color: {MUTED};
  }}
  .code-wrap {{
    border-top: 1px solid #d8dee4;
    border-bottom: 1px solid #d8dee4;
    overflow-x: auto;
  }}
  table.diff {{
    width: 100%;
    border-collapse: collapse;
    font-family: "SF Mono", Menlo, Monaco, Consolas, "DejaVu Sans Mono", monospace;
    font-size: 12.5px;
    line-height: 1.55;
    tab-size: 4;
  }}
  table.diff td {{
    vertical-align: top;
    padding: 1px 0;
  }}
  table.diff td.ln {{
    width: 52px;
    min-width: 52px;
    padding: 1px 12px 1px 8px;
    text-align: right;
    color: #6e7781;
    user-select: none;
    font-variant-numeric: tabular-nums;
  }}
  table.diff td.code {{
    padding: 1px 16px 1px 12px;
    white-space: pre;
    color: {INK};
  }}
  tr.row-ctx td.ln {{ background: #ffffff; }}
  tr.row-ctx td.code {{ background: #ffffff; }}
  tr.row-ctx-first td.code {{ font-weight: 600; }}
  tr.row-expected td.ln {{ background: #dafbe1; color: #1a7f37; }}
  tr.row-expected td.code {{ background: {EXPECTED_SOFT}; }}
  tr.row-baseline td.ln {{ background: #ffd7d5; color: #cf222e; }}
  tr.row-baseline td.code {{ background: {BASE_SOFT}; }}
  tr.row-finetuned td.ln {{ background: #cae8ff; color: #0969da; }}
  tr.row-finetuned td.code {{ background: {ADAPTER_SOFT}; }}
  .inline-pre {{ color: #656d76; opacity: 0.78; }}
  .trunc {{ color: #82071e; font-style: italic; font-size: 11.5px; }}
  .card-foot {{
    display: flex;
    align-items: center;
    gap: 8px;
    padding: 12px 20px;
    background: #ffffff;
  }}
  .pill {{
    display: inline-flex;
    align-items: center;
    padding: 4px 12px;
    border-radius: 999px;
    font-size: 12px;
    font-weight: 600;
    color: #ffffff;
    letter-spacing: 0.01em;
  }}
  .pill-expected {{ background: {EXPECTED_COLOR}; }}
  .pill-baseline {{ background: {BASE_COLOR}; }}
  .pill-finetuned {{ background: {ADAPTER_COLOR}; }}
</style>
</head>
<body>
  <article class="card">
    <header class="card-head">
      <h1>Code Comparison</h1>
      <span class="sub">Fill-in-middle comparison</span>
    </header>
    <div class="card-meta">
      <div class="title">{html.escape(spec.title)}</div>
      <div class="desc">
        <span>3 versions: expected, baseline, post-finetune</span>
        <span class="path">{html.escape(meta_text)}</span>
      </div>
    </div>
    <div class="code-wrap">
      <table class="diff">
        <tbody>
          {"".join(table_rows)}
        </tbody>
      </table>
    </div>
    <footer class="card-foot">
      <span class="pill pill-expected">Expected</span>
      <span class="pill pill-baseline">Baseline</span>
      <span class="pill pill-finetuned">Post-Finetune</span>
    </footer>
  </article>
</body>
</html>
"""


def _trim_white_border(image: Image.Image, pad: int = 24) -> Image.Image:
    rgb = image.convert("RGB")
    bg = Image.new("RGB", rgb.size, (255, 255, 255))
    diff = ImageChops.difference(rgb, bg)
    bbox = diff.getbbox()
    if bbox is None:
        return rgb
    left = max(0, bbox[0] - pad)
    top = max(0, bbox[1] - pad)
    right = min(rgb.width, bbox[2] + pad)
    bottom = min(rgb.height, bbox[3] + pad)
    return rgb.crop((left, top, right, bottom))


def _render_html_to_png_browser(html_path: Path, png_path: Path, browser: str) -> bool:
    """Screenshot a standalone HTML card at 2x scale using headless Chromium/Brave."""
    with tempfile.TemporaryDirectory(prefix="fim-card-") as tmp:
        raw_png = Path(tmp) / "raw.png"
        cmd = [
            browser,
            "--headless=new",
            "--disable-gpu",
            "--hide-scrollbars",
            "--no-first-run",
            "--no-default-browser-check",
            "--force-device-scale-factor=2",
            "--window-size=980,1400",
            f"--screenshot={raw_png}",
            html_path.resolve().as_uri(),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=45)
        if proc.returncode != 0 or not raw_png.is_file():
            return False
        img = Image.open(raw_png)
        trimmed = _trim_white_border(img, pad=28)
        trimmed.save(png_path, format="PNG", optimize=True)
        return True


def _render_card_png_pillow(sample: dict, spec: CardSpec, png_path: Path) -> None:
    """Pure-Pillow 2x fallback renderer when no Chromium binary is available."""
    rows = _prepare_card_rows(sample, spec)
    scale = 2
    width = 920 * scale
    line_h = 22 * scale
    pad_x = 20 * scale

    display_rows: list[tuple[str, str, str, str]] = []
    prefix_start = 1
    mid_start = prefix_start + len(rows["prefix"])
    suffix_start = mid_start + len(rows["expected"])

    for idx, line in enumerate(rows["prefix"]):
        display_rows.append((str(prefix_start + idx), line, "#ffffff", "#ffffff"))
    for idx, (pre, mid) in enumerate(rows["expected"]):
        display_rows.append((str(mid_start + idx), pre + mid, "#dafbe1", EXPECTED_SOFT))
    for idx, (pre, mid) in enumerate(rows["baseline"]):
        display_rows.append((str(mid_start + idx), pre + mid, "#ffd7d5", BASE_SOFT))
    if rows["baseline_truncated"] > 0:
        display_rows.append(
            (
                "…",
                f"... (+{rows['baseline_truncated']} more lines generated past hole)",
                "#ffd7d5",
                BASE_SOFT,
            )
        )
    for idx, (pre, mid) in enumerate(rows["finetuned"]):
        display_rows.append((str(mid_start + idx), pre + mid, "#cae8ff", ADAPTER_SOFT))
    for idx, line in enumerate(rows["suffix"]):
        display_rows.append((str(suffix_start + idx), line, "#ffffff", "#ffffff"))

    head_h = 52 * scale
    meta_h = 54 * scale
    code_h = len(display_rows) * line_h + 12 * scale
    foot_h = 52 * scale
    margin = 16 * scale
    height = head_h + meta_h + code_h + foot_h + margin * 2

    img = Image.new("RGB", (width + margin * 2, height), "#ffffff")
    draw = ImageDraw.Draw(img)

    f_title = load_font(_SANS_BOLD_CANDIDATES, 16 * scale)
    f_sub = load_font(_SANS_CANDIDATES, 13 * scale)
    f_meta_b = load_font(_SANS_BOLD_CANDIDATES, 14 * scale)
    f_meta = load_font(_SANS_CANDIDATES, 12 * scale)
    f_code = load_font(_MONO_CANDIDATES, 12 * scale)
    f_pill = load_font(_SANS_BOLD_CANDIDATES, 12 * scale)

    x0, y0 = margin, margin
    x1, y1 = margin + width, height - margin
    draw.rounded_rectangle(
        [x0, y0, x1, y1], radius=10 * scale, fill="#ffffff", outline=BORDER, width=2
    )

    draw.text((x0 + pad_x, y0 + 16 * scale), "Code Comparison", font=f_title, fill=INK)
    sub_text = "Fill-in-middle comparison"
    sub_w = draw.textlength(sub_text, font=f_sub)
    draw.text((x1 - pad_x - sub_w, y0 + 18 * scale), sub_text, font=f_sub, fill=MUTED)
    y = y0 + head_h
    draw.line([(x0, y), (x1, y)], fill="#d8dee4", width=2)

    draw.text((x0 + pad_x, y + 12 * scale), spec.title, font=f_meta_b, fill=INK)
    draw.text(
        (x0 + pad_x, y + 32 * scale),
        f"3 versions: expected, baseline, post-finetune   ({sample['path']})",
        font=f_meta,
        fill=MUTED,
    )
    y += meta_h
    draw.line([(x0, y), (x1, y)], fill="#d8dee4", width=2)

    gutter_w = 54 * scale
    y += 6 * scale
    for ln, text, g_bg, r_bg in display_rows:
        draw.rectangle([x0 + 2, y, x0 + gutter_w, y + line_h], fill=g_bg)
        draw.rectangle([x0 + gutter_w, y, x1 - 2, y + line_h], fill=r_bg)
        ln_w = draw.textlength(ln, font=f_code)
        draw.text((x0 + gutter_w - 10 * scale - ln_w, y + 4 * scale), ln, font=f_code, fill=MUTED)
        clipped = text[:106]
        draw.text((x0 + gutter_w + 12 * scale, y + 4 * scale), clipped, font=f_code, fill=INK)
        y += line_h

    y += 6 * scale
    draw.line([(x0, y), (x1, y)], fill="#d8dee4", width=2)

    px = x0 + pad_x
    py = y + 12 * scale
    for label, color in (
        ("Expected", EXPECTED_COLOR),
        ("Baseline", BASE_COLOR),
        ("Post-Finetune", ADAPTER_COLOR),
    ):
        tw = draw.textlength(label, font=f_pill)
        pw = int(tw + 24 * scale)
        ph = 26 * scale
        draw.rounded_rectangle([px, py, px + pw, py + ph], radius=13 * scale, fill=color)
        draw.text((px + 12 * scale, py + 6 * scale), label, font=f_pill, fill="#ffffff")
        px += pw + 10 * scale

    img.save(png_path, format="PNG", optimize=True)


def generate_cards(
    samples: list[dict],
    specs: list[CardSpec],
    out_dir: Path,
    *,
    use_browser: bool = True,
) -> list[tuple[Path, Path]]:
    browser = find_chromium() if use_browser else None
    written: list[tuple[Path, Path]] = []
    for spec in specs:
        sample = samples[spec.sample_id]
        html_path = out_dir / f"{spec.slug}.html"
        png_path = out_dir / f"{spec.slug}.png"
        html_path.write_text(render_card_html(sample, spec), encoding="utf-8")
        rendered = False
        if browser:
            rendered = _render_html_to_png_browser(html_path, png_path, browser)
        if not rendered:
            _render_card_png_pillow(sample, spec, png_path)
        written.append((html_path, png_path))
    return written


# ---------------------------------------------------------------------------
# Charts (SVG + high-DPI PNG)
# ---------------------------------------------------------------------------


def _style_mpl() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": BG_WHITE,
            "axes.facecolor": BG_WHITE,
            "axes.edgecolor": BORDER,
            "axes.linewidth": 0.9,
            "axes.labelcolor": INK,
            "xtick.color": MUTED,
            "ytick.color": INK,
            "text.color": INK,
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "font.size": 10.2,
            "svg.fonttype": "none",
        }
    )


def _save_fig(fig: plt.Figure, out_dir: Path, stem: str) -> tuple[Path, Path]:
    svg_path = out_dir / f"{stem}.svg"
    png_path = out_dir / f"{stem}.png"
    fig.savefig(svg_path, format="svg", bbox_inches="tight", facecolor=BG_WHITE)
    fig.savefig(png_path, format="png", dpi=220, bbox_inches="tight", facecolor=BG_WHITE)
    plt.close(fig)
    return svg_path, png_path


def make_headline_chart(summary: dict, out_dir: Path) -> tuple[Path, Path]:
    """Headline EM & Edit Similarity grouped bars with 95% paired bootstrap CI whiskers."""
    _style_mpl()
    overall = summary["metrics"]["overall"]
    n = overall["count"]
    ci = overall["ci95"]

    metrics = [("exact_match", "Exact Match"), ("edit_similarity", "Edit Similarity")]
    x = np.arange(len(metrics))
    width = 0.34

    base_vals = [overall["base"][k] * 100 for k, _ in metrics]
    ft_vals = [overall["finetuned"][k] * 100 for k, _ in metrics]
    base_err = [
        [
            overall["base"][k] * 100 - ci["base"][k][0] * 100,
            ci["base"][k][1] * 100 - overall["base"][k] * 100,
        ]
        for k, _ in metrics
    ]
    ft_err = [
        [
            overall["finetuned"][k] * 100 - ci["finetuned"][k][0] * 100,
            ci["finetuned"][k][1] * 100 - overall["finetuned"][k] * 100,
        ]
        for k, _ in metrics
    ]

    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    ax.grid(axis="y", color=GRID, linewidth=0.9, zorder=0)
    ax.set_axisbelow(True)

    b1 = ax.bar(
        x - width / 2,
        base_vals,
        width,
        yerr=np.array(base_err).T,
        color=BASE_COLOR,
        alpha=0.88,
        capsize=4,
        error_kw={"ecolor": "#4a1217", "elinewidth": 1.3, "capthick": 1.3},
        label="Baseline (deepseek-coder-6.7b-base)",
        zorder=3,
    )
    b2 = ax.bar(
        x + width / 2,
        ft_vals,
        width,
        yerr=np.array(ft_err).T,
        color=ADAPTER_COLOR,
        alpha=0.92,
        capsize=4,
        error_kw={"ecolor": "#0a3069", "elinewidth": 1.3, "capthick": 1.3},
        label="Post-Finetune (QLoRA r=64)",
        zorder=3,
    )

    for bars, errs in ((b1, base_err), (b2, ft_err)):
        for bar, err in zip(bars, errs):
            val = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                val + err[1] + 1.6,
                f"{val:.2f}%",
                ha="center",
                va="bottom",
                fontsize=9.5,
                fontweight="bold",
                color=INK,
            )

    for i, (k, _) in enumerate(metrics):
        delta = overall["delta"][k] * 100
        lo, hi = ci["delta"][k][0] * 100, ci["delta"][k][1] * 100
        top = max(base_vals[i] + base_err[i][1], ft_vals[i] + ft_err[i][1]) + 7.2
        ax.text(
            x[i],
            top,
            f"+{delta:.2f} pts  (95% CI [+{lo:.2f}, +{hi:.2f}])",
            ha="center",
            va="bottom",
            fontsize=8.8,
            fontweight="bold",
            color=EXPECTED_COLOR,
            bbox={"boxstyle": "round,pad=0.3", "facecolor": EXPECTED_SOFT, "edgecolor": "#aceebb"},
        )

    ax.set_xticks(x)
    ax.set_xticklabels([label for _, label in metrics], fontsize=11, fontweight="bold", color=INK)
    ax.set_ylabel("Score (%)", fontsize=10.5, color=MUTED)
    ax.set_ylim(0, 82)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, loc="upper left", fontsize=9.5)
    ax.set_title(
        f"Held-out reth benchmark (n = {n}, 26 unseen files)",
        loc="left",
        fontsize=12.5,
        fontweight="bold",
        pad=14,
    )
    fig.text(
        0.01,
        -0.02,
        "Whiskers show 95% paired bootstrap CIs (2,000 resamples). String metrics only, not pass@1.",
        fontsize=8.5,
        color=MUTED,
    )
    return _save_fig(fig, out_dir, "chart_headline_metrics")


def make_bucket_dumbbell_chart(summary: dict, out_dir: Path) -> tuple[Path, Path]:
    """Per-bucket dumbbell chart (Base -> Post-Finetune) with n shown for every bucket."""
    _style_mpl()
    by_type = summary["metrics"]["by_span_type"]
    overall = summary["metrics"]["overall"]

    random_keys = sorted(
        [k for k in by_type if k.startswith("random:")],
        key=lambda k: by_type[k]["finetuned"]["edit_similarity"],
        reverse=True,
    )
    ast_keys = sorted(
        [k for k in by_type if k.startswith("ast:")],
        key=lambda k: by_type[k]["finetuned"]["edit_similarity"],
        reverse=True,
    )
    ordered = [("overall", overall)] + [(k, by_type[k]) for k in [*random_keys, *ast_keys]]

    labels = [f"{k}  (n={b['count']})" for k, b in ordered]
    y = np.arange(len(ordered))[::-1]

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 5.2), sharey=True)
    panels = [
        ("exact_match", "Exact Match (%)"),
        ("edit_similarity", "Edit Similarity (%)"),
    ]

    for ax, (metric_key, xlabel) in zip(axes, panels):
        ax.grid(axis="x", color=GRID, linewidth=0.9, zorder=0)
        ax.set_axisbelow(True)
        for yi, (name, bucket) in zip(y, ordered):
            b_val = bucket["base"][metric_key] * 100
            f_val = bucket["finetuned"][metric_key] * 100
            delta = bucket["delta"][metric_key] * 100
            line_col = ADAPTER_COLOR if delta >= 0 else BASE_COLOR
            ax.plot([b_val, f_val], [yi, yi], color=line_col, linewidth=2.4, alpha=0.55, zorder=2)
            ax.scatter(
                [b_val],
                [yi],
                color=BASE_COLOR,
                s=54,
                zorder=3,
                label="Baseline" if yi == y[0] else None,
            )
            ax.scatter(
                [f_val],
                [yi],
                color=ADAPTER_COLOR,
                s=64,
                zorder=4,
                label="Post-Finetune" if yi == y[0] else None,
            )
            sign = "+" if delta >= 0 else ""
            d_color = EXPECTED_COLOR if delta > 0.5 else MUTED
            ax.text(
                max(b_val, f_val) + 1.8,
                yi,
                f"{sign}{delta:.1f}",
                va="center",
                ha="left",
                fontsize=8.5,
                fontweight="bold" if name == "overall" else "normal",
                color=d_color,
            )

        ax.axhline(y[0] - 0.5, color=BORDER, linewidth=0.8, linestyle="--")
        ax.set_xlabel(xlabel, fontsize=10, color=MUTED)
        ax.set_xlim(-2, 95)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[0].set_yticks(y)
    axes[0].set_yticklabels(labels, fontsize=9.5, family="monospace")
    axes[0].get_yticklabels()[0].set_fontweight("bold")
    axes[1].legend(frameon=False, loc="lower right", fontsize=9.5)

    fig.suptitle(
        "Per-bucket gains across all held-out span types (Baseline → Post-Finetune)",
        x=0.02,
        ha="left",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0.02, 1, 0.94])
    return _save_fig(fig, out_dir, "chart_bucket_dumbbell")


def make_length_ratio_chart(samples: list[dict], out_dir: Path) -> tuple[Path, Path]:
    """Length ratio histogram: len(pred)/len(ground_truth) showing base 2.29x vs adapter 1.00x."""
    _style_mpl()
    base_ratios = [
        len(r["base_prediction"]) / len(r["ground_truth"]) for r in samples if r["ground_truth"]
    ]
    ft_ratios = [
        len(r["finetuned_prediction"]) / len(r["ground_truth"])
        for r in samples
        if r["ground_truth"]
    ]
    base_med = statistics.median(base_ratios)
    ft_med = statistics.median(ft_ratios)
    cap = 6.0
    base_clipped = np.clip(base_ratios, 0.0, cap)
    ft_clipped = np.clip(ft_ratios, 0.0, cap)
    bins = np.linspace(0.0, cap, 31)

    base_over_cap = sum(v >= cap for v in base_ratios)
    ft_over_cap = sum(v >= cap for v in ft_ratios)

    fig, ax = plt.subplots(figsize=(8.6, 4.5))
    ax.grid(axis="y", color=GRID, linewidth=0.9, zorder=0)
    ax.set_axisbelow(True)

    ax.hist(
        base_clipped,
        bins=bins,
        color=BASE_COLOR,
        alpha=0.45,
        edgecolor=BASE_COLOR,
        linewidth=0.8,
        label=f"Baseline  (median {base_med:.2f}×, {base_over_cap} samples ≥{cap:.0f}×)",
        zorder=2,
    )
    ax.hist(
        ft_clipped,
        bins=bins,
        color=ADAPTER_COLOR,
        alpha=0.58,
        edgecolor=ADAPTER_COLOR,
        linewidth=0.8,
        label=f"Post-Finetune  (median {ft_med:.2f}×, {ft_over_cap} samples ≥{cap:.0f}×)",
        zorder=3,
    )

    ymax = ax.get_ylim()[1]
    ax.axvline(ft_med, color=ADAPTER_COLOR, linestyle="--", linewidth=1.8, zorder=4)
    ax.axvline(base_med, color=BASE_COLOR, linestyle="--", linewidth=1.8, zorder=4)

    ax.annotate(
        f"Adapter median\n{ft_med:.2f}×",
        xy=(ft_med, ymax * 0.84),
        xytext=(0.08, ymax * 0.84),
        fontsize=9.2,
        fontweight="bold",
        color=ADAPTER_COLOR,
        arrowprops={"arrowstyle": "->", "color": ADAPTER_COLOR, "lw": 1.2},
        va="center",
    )
    ax.annotate(
        f"Base median\n{base_med:.2f}×",
        xy=(base_med, ymax * 0.56),
        xytext=(base_med + 0.42, ymax * 0.56),
        fontsize=9.2,
        fontweight="bold",
        color=BASE_COLOR,
        arrowprops={"arrowstyle": "->", "color": BASE_COLOR, "lw": 1.2},
        va="center",
    )

    ticks = [0, 1, 2, 3, 4, 5, 6]
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{t}×" if t < 6 else "≥6×" for t in ticks], fontsize=9.5)
    ax.set_xlabel("Prediction length / Ground truth length (characters)", fontsize=10, color=MUTED)
    ax.set_ylabel("Held-out samples", fontsize=10, color=MUTED)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, loc="upper right", fontsize=9.2)
    ax.set_title(
        f"Stopping discipline: completion length ratio (n = {len(base_ratios)})",
        loc="left",
        fontsize=12.5,
        fontweight="bold",
        pad=12,
    )
    return _save_fig(fig, out_dir, "chart_length_ratio")


def make_humaneval_matrix_chart(summary: dict, out_dir: Path) -> tuple[Path, Path]:
    """HumanEval-SingleLineInfilling 2x2 paired outcome matrix (905/31/12/85)."""
    _style_mpl()
    he = summary["humaneval_infilling"]
    p = he["paired_outcomes"]
    total = he["base"]["num_tasks"]

    cells = [
        [
            ("Both pass", p["both_pass"], "#f6f8fa", BORDER, INK),
            ("Base only\n(regressed)", p["base_only"], BASE_SOFT, "#f5b5b0", BASE_COLOR),
        ],
        [
            ("Adapter only\n(fixed)", p["finetuned_only"], EXPECTED_SOFT, "#82e09b", EXPECTED_COLOR),
            ("Neither passes", p["neither"], "#f6f8fa", BORDER, MUTED),
        ],
    ]

    fig, ax = plt.subplots(figsize=(6.8, 5.1))
    ax.set_xlim(0, 2)
    ax.set_ylim(0, 2)
    ax.set_aspect("equal")

    for r_idx, row in enumerate(cells):
        for c_idx, (label, count, bg, edge, fg) in enumerate(row):
            y_box = 1 - r_idx
            rect = mpatches.FancyBboxPatch(
                (c_idx + 0.05, y_box + 0.05),
                0.90,
                0.90,
                boxstyle="round,pad=0.02,rounding_size=0.06",
                facecolor=bg,
                edgecolor=edge,
                linewidth=1.5,
            )
            ax.add_patch(rect)
            pct = (count / total * 100) if total else 0.0
            ax.text(
                c_idx + 0.5,
                y_box + 0.60,
                f"{count:,}",
                ha="center",
                va="center",
                fontsize=24,
                fontweight="bold",
                color=fg,
            )
            ax.text(
                c_idx + 0.5,
                y_box + 0.36,
                f"{pct:.1f}%",
                ha="center",
                va="center",
                fontsize=10.5,
                color=MUTED,
            )
            ax.text(
                c_idx + 0.5,
                y_box + 0.18,
                label,
                ha="center",
                va="center",
                fontsize=9.5,
                fontweight="bold",
                color=fg,
            )

    ax.set_xticks([0.5, 1.5])
    ax.set_xticklabels(
        ["Post-Finetune: Pass", "Post-Finetune: Fail"], fontsize=10.5, fontweight="bold"
    )
    ax.xaxis.tick_top()
    ax.set_yticks([1.5, 0.5])
    ax.set_yticklabels(["Baseline:\nPass", "Baseline:\nFail"], fontsize=10.5, fontweight="bold")
    ax.tick_params(length=0, pad=8)
    for spine in ax.spines.values():
        spine.set_visible(False)

    base_p = he["base"]["pass_at_1"] * 100
    ft_p = he["finetuned"]["pass_at_1"] * 100
    delta_p = he["delta_pass_at_1"] * 100
    d_lo, d_hi = he["delta_ci95"][0] * 100, he["delta_ci95"][1] * 100
    fig.suptitle(
        f"HumanEval-SingleLineInfilling paired outcomes (n = {total:,})",
        x=0.04,
        ha="left",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )
    fig.text(
        0.04,
        0.02,
        f"Execution-verified pass@1: {base_p:.2f}% → {ft_p:.2f}%  "
        f"(Δ +{delta_p:.2f} pts, 95% CI [+{d_lo:.2f}, +{d_hi:.2f}]) · "
        f"net +{p['finetuned_only'] - p['base_only']} tasks",
        fontsize=9.2,
        color=INK,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0.06, 1, 0.93])
    return _save_fig(fig, out_dir, "chart_humaneval_matrix")


def make_loss_curve_chart(trainer_state: dict, out_dir: Path) -> tuple[Path, Path]:
    """Train vs Validation loss from trainer_state.json."""
    _style_mpl()
    history = trainer_state["log_history"]
    train_steps = [e["step"] for e in history if "loss" in e]
    train_loss = [e["loss"] for e in history if "loss" in e]
    val_steps = [e["step"] for e in history if "eval_loss" in e]
    val_loss = [e["eval_loss"] for e in history if "eval_loss" in e]

    window = min(15, max(1, len(train_loss) // 10))
    kernel = np.ones(window) / window
    smooth = np.convolve(train_loss, kernel, mode="valid")
    smooth_steps = train_steps[window - 1 :]

    fig, ax = plt.subplots(figsize=(8.6, 4.5))
    ax.grid(True, color=GRID, linewidth=0.9, zorder=0)
    ax.set_axisbelow(True)

    ax.plot(
        train_steps,
        train_loss,
        color=ADAPTER_COLOR,
        alpha=0.18,
        linewidth=1.0,
        label="Train loss (per 10 steps)",
        zorder=2,
    )
    ax.plot(
        smooth_steps,
        smooth,
        color=ADAPTER_COLOR,
        linewidth=2.2,
        label=f"Train loss ({window}-point rolling mean)",
        zorder=3,
    )
    if val_steps:
        ax.plot(
            val_steps,
            val_loss,
            color=BASE_COLOR,
            linewidth=2.3,
            marker="o",
            markersize=5.5,
            markerfacecolor=BG_WHITE,
            markeredgewidth=2.0,
            label="Validation loss (862 val samples)",
            zorder=4,
        )
        best_idx = int(np.argmin(val_loss))
        bx, by = val_steps[best_idx], val_loss[best_idx]
        ax.scatter([bx], [by], color=EXPECTED_COLOR, s=85, zorder=5)
        ax.annotate(
            f"Best checkpoint: step {bx:,}\nval_loss = {by:.4f}",
            xy=(bx, by),
            xytext=(max(bx - 1750, train_steps[0]), by + 0.055),
            fontsize=9.0,
            fontweight="bold",
            color=EXPECTED_COLOR,
            bbox={"boxstyle": "round,pad=0.35", "facecolor": EXPECTED_SOFT, "edgecolor": "#aceebb"},
            arrowprops={"arrowstyle": "->", "color": EXPECTED_COLOR, "lw": 1.2},
            zorder=6,
        )

    ax.set_xlabel(
        "Optimizer step (1 epoch = 4,606 steps, completion-only loss)", fontsize=10, color=MUTED
    )
    ax.set_ylabel("Cross-entropy loss", fontsize=10, color=MUTED)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, loc="upper right", fontsize=9.2)
    ax.set_title(
        "QLoRA training vs. validation loss (monotonically decreasing)",
        loc="left",
        fontsize=12.5,
        fontweight="bold",
        pad=12,
    )
    return _save_fig(fig, out_dir, "chart_loss_curve")


# ---------------------------------------------------------------------------
# Hero video: minimal off-white continuous-scroll reel (1280x720, 30fps, 45s)
# ---------------------------------------------------------------------------

_SERIF_CANDIDATES = (
    "/System/Library/Fonts/Supplemental/Georgia.ttf",
    "/System/Library/Fonts/NewYork.ttf",
    "/System/Library/Fonts/Supplemental/Times New Roman.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf",
)

_SPAN_PLAIN_WORDS = {
    "ast:use": "a use import",
    "ast:function": "a function body",
    "ast:type_alias": "a type alias",
    "ast:const": "a constant",
    "ast:struct": "a struct definition",
    "ast:enum": "an enum definition",
    "ast:impl": "an impl block",
    "random:single_line": "a single line",
    "random:multi_line": "a multi-line span",
}

HERO_BG = "#f7f5ef"
HERO_CARD_BG = "#fdfcf9"
HERO_CARD_BORDER = "#e5e1d8"
HERO_INK = "#161616"
HERO_FADED = "#9c988e"
HERO_SUBTLE = "#d8d4ca"
HERO_RED = "#b44747"
HERO_RED_FAINT = "#d99b9b"
HERO_LABEL_INK = "#57534e"


@dataclass(frozen=True)
class ReelCard:
    sample_id: int
    compare_base: bool
    caption: str
    score_text: str
    prefix_lines: list[str]
    inline_prefix: str
    adapter_text: str
    base_text: str
    suffix_lines: list[str]


def select_reel_samples(samples: list[dict]) -> list[tuple[int, bool]]:
    """Select 7 compact real samples: 4 adapter wins (mixed 0.82-1.00) + 3 base-vs-adapter."""
    overruns = set(find_overrun_ids(samples))
    curated: list[tuple[int, bool]] = [
        (498, False),  # ast:use (sim=1.00)
        (725, True),   # ast:type_alias overrun (base vs adapter, sim=1.00)
        (244, False),  # ast:function (sim=0.86)
        (132, True),   # random:single_line overrun (base vs adapter, sim=1.00)
        (349, False),  # ast:use (sim=0.82)
        (320, True),   # ast:function overrun (base vs adapter, sim=1.00)
        (782, False),  # random:single_line (sim=0.90)
    ]
    if all(
        0 <= idx < len(samples) and (not is_cmp or idx in overruns) for idx, is_cmp in curated
    ):
        return curated

    # Fallback for synthetic test datasets.
    chosen: list[tuple[int, bool]] = []
    for i in sorted(overruns)[:3]:
        chosen.append((i, True))
    for i, r in enumerate(samples):
        if len(chosen) >= min(7, len(samples)):
            break
        if i not in {idx for idx, _ in chosen} and r["finetuned_edit_sim"] >= 0.7:
            chosen.append((i, False))
    return chosen or [(0, False)]


def _tokenize_for_typing(text: str) -> list[str]:
    """Split real code into small typing tokens (~word/symbol granularity), losslessly."""
    chunks: list[str] = []
    for part in re.findall(r"\n|[ \t]+|[A-Za-z0-9_]+|::|->|[^\sA-Za-z0-9_]", text):
        if len(part) > 7 and not part.isspace():
            for i in range(0, len(part), 5):
                chunks.append(part[i : i + 5])
        else:
            chunks.append(part)
    return chunks





def _wrap_line(text: str, max_chars: int) -> list[str]:
    """Soft-wrap a single line to at most ``max_chars`` without ever truncating or adding '…'."""
    if len(text) <= max_chars:
        return [text]
    indent_len = len(text) - len(text.lstrip(" "))
    cont_indent = " " * min(indent_len + 2, 6)
    out: list[str] = []
    rest = text
    first = True
    while rest:
        limit = max_chars if first else max(8, max_chars - len(cont_indent))
        body = rest if first else rest.lstrip(" ")
        if len(body) <= limit:
            out.append(body if first else cont_indent + body)
            break
        cut = -1
        for sep in (" ", ", ", "::", "(", "{", "<"):
            pos = body.rfind(sep, max(4, limit // 3), limit)
            if pos != -1:
                cut = pos + len(sep)
                break
        if cut <= 0 or cut > limit:
            cut = limit
        chunk = body[:cut].rstrip(" ")
        out.append(chunk if first else cont_indent + chunk)
        rest = body[cut:].lstrip(" ")
        first = False
    return out


def _wrap_block(text: str, max_chars: int) -> list[str]:
    lines: list[str] = []
    for raw in text.split("\n"):
        lines.extend(_wrap_line(raw, max_chars))
    return lines


def _dedent_with_lead(lines: list[str]) -> tuple[list[str], int]:
    non_empty = [ln for ln in lines if ln.strip()]
    if not non_empty:
        return lines, 0
    lead = min(len(ln) - len(ln.lstrip(" ")) for ln in non_empty)
    return [ln[lead:] if len(ln) >= lead else ln.lstrip(" ") for ln in lines], lead


def _build_reel_card(sample: dict, sample_id: int, compare_base: bool) -> ReelCard:
    prefix = sample["prefix"]
    suffix = sample["suffix"]
    ft = sample["finetuned_prediction"].rstrip("\n")
    base = sample["base_prediction"].rstrip("\n")

    inline_prefix = ""
    if prefix and not prefix.endswith("\n"):
        p_all = prefix.splitlines()
        last_pre = p_all[-1] if p_all else ""
        prior = p_all[:-1]
        if last_pre.strip():
            inline_prefix = last_pre.lstrip(" ")
        else:
            # Cursor is on an indented empty line: attach that indentation to ft so dedent aligns.
            ft = last_pre + ft
            base = last_pre + base
    else:
        prior = prefix.splitlines()

    # Keep at most 2 prefix lines and 1-2 suffix lines.
    pre_lines = [ln for ln in prior[-3:] if ln.strip()][-2:]
    if not pre_lines and prior:
        pre_lines = prior[-2:]
    suf_limit = 1 if compare_base else 2
    raw_suf = [ln for ln in suffix.splitlines()[:4] if ln.strip()][:suf_limit]
    ft_lines = ft.splitlines()[:4]

    if inline_prefix:
        pre_clean, lead = _dedent_with_lead(pre_lines)
        ft_clean = "\n".join(ft_lines)
        suf_clean, _ = _dedent_with_lead(raw_suf)
    else:
        combined, lead = _dedent_with_lead(pre_lines + ft_lines + raw_suf)
        n_pre = len(pre_lines)
        n_ft = len(ft_lines)
        pre_clean = combined[:n_pre]
        ft_clean = "\n".join(combined[n_pre : n_pre + n_ft])
        suf_clean = combined[n_pre + n_ft :]

    base_clean = ""
    if compare_base:
        base_raw = [ln for ln in base.splitlines() if ln.strip()][: len(ft_lines) + 2]
        if len(base_raw) <= len(ft_lines):
            base_raw = base.splitlines()[: len(ft_lines) + 2]
        # Strip the shared context lead so base and fine-tuned align column-for-column.
        base_aligned = [
            ln[lead:] if ln.startswith(" " * lead) else ln.lstrip(" ") for ln in base_raw
        ]
        base_clean = "\n".join(base_aligned)

    span_label = _SPAN_PLAIN_WORDS.get(sample["span_type"], sample["span_type"])
    caption = f"{span_label} · base vs fine-tuned" if compare_base else span_label
    score_text = f"sim={sample['finetuned_edit_sim']:.2f}"

    return ReelCard(
        sample_id=sample_id,
        compare_base=compare_base,
        caption=caption,
        score_text=score_text,
        prefix_lines=pre_clean,
        inline_prefix=inline_prefix,
        adapter_text=ft_clean,
        base_text=base_clean,
        suffix_lines=suf_clean,
    )


def _draw_reel_card(
    draw: ImageDraw.ImageDraw,
    card: ReelCard,
    cx: float,
    card_w: int,
    card_top: int,
    card_h: int,
    scroll_speed: float,
    fonts: dict[str, ImageFont.FreeTypeFont],
    cursor_on: bool,
) -> None:
    """Draw one minimal framed gallery card centered at ``cx`` with constant-rate typing."""
    x0 = round(cx - card_w / 2)
    x1 = x0 + card_w
    y0 = card_top
    y1 = card_top + card_h

    draw.rounded_rectangle(
        [x0, y0, x1, y1],
        radius=10,
        fill=HERO_CARD_BG,
        outline=HERO_CARD_BORDER,
        width=1,
    )

    pad_x = 18
    code_x = x0 + pad_x
    usable_w = card_w - pad_x * 2
    char_w = draw.textlength("M", font=fonts["mono"])
    max_chars = max(24, int(usable_w // char_w))
    line_h = 22 if card.compare_base else 24

    # Real-time typing pacing driven by horizontal travel (pure function of cx -> seamless loop):
    # Enter right -> small 0.8s pause -> type at ~30 chars/sec -> finish before center (640) & hold.
    enter_x = 1235.0
    pause_s = 0.8
    elapsed_since_enter = (enter_x - cx) / scroll_speed
    t_type = max(0.0, elapsed_since_enter - pause_s)

    base_cps = 32.0
    adapter_cps = 30.0
    gap_between_s = 0.4

    if card.compare_base:
        base_dur = len(card.base_text) / base_cps if card.base_text else 0.0
        n_base_chars = min(len(card.base_text), math.floor(t_type * base_cps))
        base_typed = card.base_text[:n_base_chars]
        base_typing = 0 < n_base_chars < len(card.base_text)

        t_ft = max(0.0, t_type - base_dur - gap_between_s)
        n_ft_chars = min(len(card.adapter_text), math.floor(t_ft * adapter_cps))
        ft_typed = card.adapter_text[:n_ft_chars]
        ft_typing = 0 < n_ft_chars < len(card.adapter_text)
    else:
        base_typed = ""
        base_typing = False
        n_ft_chars = min(len(card.adapter_text), math.floor(t_type * adapter_cps))
        ft_typed = card.adapter_text[:n_ft_chars]
        ft_typing = 0 < n_ft_chars < len(card.adapter_text)

    pre_wrapped: list[str] = []
    for ln in card.prefix_lines:
        pre_wrapped.extend(_wrap_line(ln, max_chars))
    suf_wrapped: list[str] = []
    for ln in card.suffix_lines:
        suf_wrapped.extend(_wrap_line(ln, max_chars))

    full_ft_lines = _wrap_block(
        (card.inline_prefix + card.adapter_text) if card.inline_prefix else card.adapter_text,
        max_chars,
    )
    full_base_lines = _wrap_block(card.base_text, max_chars) if card.compare_base else []

    if card.compare_base:
        total_h = (
            len(pre_wrapped) * line_h
            + 10
            + 18
            + len(full_base_lines) * line_h
            + 12
            + 18
            + len(full_ft_lines) * line_h
            + 10
            + len(suf_wrapped) * line_h
        )
        if total_h > card_h - 24:
            line_h = 20
            total_h = (
                len(pre_wrapped) * line_h
                + 8
                + 16
                + len(full_base_lines) * line_h
                + 10
                + 16
                + len(full_ft_lines) * line_h
                + 8
                + len(suf_wrapped) * line_h
            )
    else:
        total_h = (
            len(pre_wrapped) * line_h
            + 12
            + len(full_ft_lines) * line_h
            + 12
            + len(suf_wrapped) * line_h
        )

    y = y0 + max(14, (card_h - total_h) // 2)

    for ln in pre_wrapped:
        draw.text((code_x, y), ln, font=fonts["mono"], fill=HERO_FADED)
        y += line_h

    if card.compare_base:
        gap_s = 8 if line_h == 20 else 10
        lbl_h = 16 if line_h == 20 else 18
        # Row 1: Base (muted red, spills past the hole)
        y += gap_s
        draw.text((code_x, y), "base", font=fonts["label"], fill=HERO_RED)
        y += lbl_h
        base_top = y
        base_lines = _wrap_block(base_typed, max_chars) if base_typed else [""]
        for idx, ln in enumerate(base_lines):
            draw.text((code_x, y), ln, font=fonts["mono"], fill=HERO_RED)
            if idx == len(base_lines) - 1 and base_typing and cursor_on:
                end_x = code_x + draw.textlength(ln, font=fonts["mono"])
                draw.rectangle([end_x + 1, y + 2, end_x + 3, y + line_h - 4], fill=HERO_RED)
            y += line_h
        y = base_top + len(full_base_lines) * line_h
        draw.rectangle(
            [x0 + 10, base_top + 1, x0 + 12, max(base_top + 14, y - 3)],
            fill=HERO_RED_FAINT if base_typed else HERO_SUBTLE,
        )

        # Row 2: Fine-tuned (full black ink, stops cleanly at hole)
        y += gap_s + 2
        draw.text((code_x, y), "fine-tuned", font=fonts["label"], fill=HERO_LABEL_INK)
        y += lbl_h
        ft_top = y
        ft_lines = _wrap_block(ft_typed, max_chars) if ft_typed else [""]
        for idx, ln in enumerate(ft_lines):
            draw.text((code_x, y), ln, font=fonts["mono"], fill=HERO_INK)
            if idx == len(ft_lines) - 1 and ft_typing and cursor_on:
                end_x = code_x + draw.textlength(ln, font=fonts["mono"])
                draw.rectangle([end_x + 1, y + 2, end_x + 3, y + line_h - 4], fill=HERO_INK)
            y += line_h
        y = ft_top + len(full_ft_lines) * line_h
        draw.rectangle(
            [x0 + 10, ft_top + 1, x0 + 12, max(ft_top + 14, y - 3)],
            fill=HERO_INK if ft_typed else HERO_SUBTLE,
        )
        y += gap_s
    else:
        y += 12
        ft_top = y
        if card.inline_prefix:
            shown_full = card.inline_prefix + ft_typed
            wrapped = _wrap_block(shown_full, max_chars)
            remaining_pre = len(card.inline_prefix)
            for idx, ln in enumerate(wrapped):
                if remaining_pre > 0:
                    pre_part = ln[:remaining_pre]
                    mid_part = ln[remaining_pre:]
                    remaining_pre -= len(pre_part)
                    draw.text((code_x, y), pre_part, font=fonts["mono"], fill=HERO_FADED)
                    pw = draw.textlength(pre_part, font=fonts["mono"])
                    draw.text((code_x + pw, y), mid_part, font=fonts["mono"], fill=HERO_INK)
                    end_x = code_x + pw + draw.textlength(mid_part, font=fonts["mono"])
                else:
                    draw.text((code_x, y), ln, font=fonts["mono"], fill=HERO_INK)
                    end_x = code_x + draw.textlength(ln, font=fonts["mono"])
                if idx == len(wrapped) - 1 and ft_typing and cursor_on:
                    draw.rectangle([end_x + 1, y + 2, end_x + 3, y + line_h - 4], fill=HERO_INK)
                y += line_h
        else:
            ft_lines = _wrap_block(ft_typed, max_chars) if ft_typed else [""]
            for idx, ln in enumerate(ft_lines):
                draw.text((code_x, y), ln, font=fonts["mono"], fill=HERO_INK)
                if idx == len(ft_lines) - 1 and ft_typing and cursor_on:
                    end_x = code_x + draw.textlength(ln, font=fonts["mono"])
                    draw.rectangle([end_x + 1, y + 2, end_x + 3, y + line_h - 4], fill=HERO_INK)
                y += line_h
        y = ft_top + len(full_ft_lines) * line_h
        draw.rectangle(
            [x0 + 10, ft_top + 1, x0 + 12, max(ft_top + 14, y - 3)],
            fill=HERO_INK if ft_typed else HERO_SUBTLE,
        )
        y += 12

    for ln in suf_wrapped:
        if y + line_h > y1 - 8:
            break
        draw.text((code_x, y), ln, font=fonts["mono"], fill=HERO_FADED)
        y += line_h

    cap_y = y1 + 18
    cap_w = draw.textlength(card.caption, font=fonts["serif"])
    draw.text((cx - cap_w / 2, cap_y), card.caption, font=fonts["serif"], fill="#23221f")

    sc_w = draw.textlength(card.score_text, font=fonts["serif_sm"])
    draw.text((cx - sc_w / 2, cap_y + 24), card.score_text, font=fonts["serif_sm"], fill="#7a776f")


def _make_edge_fade_mask(width: int, height: int, fade_px: int = 64) -> Image.Image:
    """Alpha mask that softly fades the left and right margins into the off-white canvas."""
    mask = Image.new("L", (width, height), 0)
    mdraw = ImageDraw.Draw(mask)
    for dx in range(fade_px):
        alpha = round(255 * (1.0 - dx / fade_px) ** 1.7)
        mdraw.line([(dx, 0), (dx, height)], fill=alpha)
        mdraw.line([(width - 1 - dx, 0), (width - 1 - dx, height)], fill=alpha)
    return mask


def generate_hero_video(
    samples: list[dict],
    reel_selection: list[tuple[int, bool]],
    out_dir: Path,
    *,
    fps: int = 30,
    duration_s: float = 45.0,
    size: tuple[int, int] = (1280, 720),
) -> tuple[Path, Path]:
    """Render minimal off-white continuous-scroll reel as MP4 and WebM (seamless 45s loop)."""
    w, h = size
    fonts = {
        "mono": load_font(_MONO_CANDIDATES, 15),
        "label": load_font(_SANS_BOLD_CANDIDATES, 11),
        "serif": load_font(_SERIF_CANDIDATES, 17),
        "serif_sm": load_font(_SERIF_CANDIDATES, 13),
    }

    cards = [
        _build_reel_card(samples[idx], idx, compare_base) for idx, compare_base in reel_selection
    ]
    # 3 cards visible simultaneously on 1280px; card fills ~57% of 720px height (414px), centered.
    stride = 432
    card_w = 404
    card_h = 414
    card_top = 122
    strip_w = len(cards) * stride
    scroll_speed = strip_w / duration_s
    n_frames = round(fps * duration_s)

    bg_overlay = Image.new("RGB", (w, h), HERO_BG)
    fade_mask = _make_edge_fade_mask(w, h, fade_px=64)

    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    mp4_path = out_dir / "hero.mp4"
    webm_path = out_dir / "hero.webm"

    proc = subprocess.Popen(
        [
            ffmpeg,
            "-y",
            "-f",
            "rawvideo",
            "-vcodec",
            "rawvideo",
            "-s",
            f"{w}x{h}",
            "-pix_fmt",
            "rgb24",
            "-r",
            str(fps),
            "-i",
            "-",
            "-an",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "19",
            "-preset",
            "medium",
            "-movflags",
            "+faststart",
            str(mp4_path),
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    assert proc.stdin is not None
    try:
        for f_idx in range(n_frames):
            scroll_x = (f_idx / n_frames) * strip_w
            cursor_on = (f_idx // max(1, fps // 3)) % 2 == 0
            frame = Image.new("RGB", (w, h), HERO_BG)
            draw = ImageDraw.Draw(frame)

            for c_idx, card in enumerate(cards):
                raw_x = c_idx * stride - scroll_x
                cx = ((raw_x + stride) % strip_w) - stride + stride / 2
                if -card_w <= cx <= w + card_w:
                    _draw_reel_card(
                        draw,
                        card,
                        cx,
                        card_w,
                        card_top,
                        card_h,
                        scroll_speed,
                        fonts,
                        cursor_on,
                    )

            frame.paste(bg_overlay, (0, 0), fade_mask)
            proc.stdin.write(frame.tobytes())
    finally:
        proc.stdin.close()
    stderr = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
    if proc.wait() != 0:
        raise RuntimeError(f"ffmpeg MP4 encode failed: {stderr}")

    subprocess.run(
        [
            ffmpeg,
            "-y",
            "-i",
            str(mp4_path),
            "-an",
            "-c:v",
            "libvpx-vp9",
            "-crf",
            "40",
            "-b:v",
            "0",
            "-deadline",
            "good",
            "-cpu-used",
            "4",
            "-row-mt",
            "1",
            str(webm_path),
        ],
        check=True,
        capture_output=True,
    )
    return mp4_path, webm_path


# ---------------------------------------------------------------------------
# CLI entrypoint
# ---------------------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build all blog visuals into blog/assets/.")
    parser.add_argument("--samples", type=Path, default=DEFAULT_SAMPLES)
    parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY)
    parser.add_argument("--trainer-state", type=Path, default=DEFAULT_TRAINER_STATE)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument(
        "--only",
        choices=("all", "cards", "charts", "hero"),
        default="all",
        help="Generate only a subset of assets.",
    )
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="Force Pillow fallback instead of headless Chromium for card PNGs.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    samples = load_samples(args.samples)
    specs, _ = select_examples(samples)
    reel_selection = select_reel_samples(samples)
    overruns = find_overrun_ids(samples)

    print(f"Loaded {len(samples)} held-out samples ({len(overruns)} base overrun cases).")
    print("Selected 6 card examples (0-based sample_id / 1-based JSONL line):")
    for spec in specs:
        s = samples[spec.sample_id]
        print(
            f"  [{spec.category:16s}] id={spec.sample_id:3d} (line {spec.sample_id + 1:3d}) "
            f"| {s['span_type']:18s} | {s['path']} -> {spec.slug}"
        )
    print(f"Selected {len(reel_selection)} hero reel examples (0-based sample_id / 1-based line):")
    for idx, is_cmp in reel_selection:
        s = samples[idx]
        tag = "base-vs-adapter" if is_cmp else "adapter-win"
        print(
            f"  [{tag:15s}] id={idx:3d} (line {idx + 1:3d}) | {s['span_type']:18s} "
            f"| sim={s['finetuned_edit_sim']:.2f} | {s['path']}"
        )

    generated: list[Path] = []
    if args.only in ("all", "cards"):
        for html_p, png_p in generate_cards(
            samples, specs, args.out_dir, use_browser=not args.no_browser
        ):
            generated.extend([html_p, png_p])

    if args.only in ("all", "charts"):
        summary = load_json(args.summary)
        trainer_state = load_json(args.trainer_state)
        for fn, data in (
            (make_headline_chart, summary),
            (make_bucket_dumbbell_chart, summary),
            (make_length_ratio_chart, samples),
            (make_humaneval_matrix_chart, summary),
            (make_loss_curve_chart, trainer_state),
        ):
            svg_p, png_p = fn(data, args.out_dir)
            generated.extend([svg_p, png_p])

    if args.only in ("all", "hero"):
        mp4_p, webm_p = generate_hero_video(samples, reel_selection, args.out_dir)
        generated.extend([mp4_p, webm_p])

    manifest = {
        "samples_sha256": hashlib.sha256(args.samples.read_bytes()).hexdigest()[:16],
        "overrun_count": len(overruns),
        "cards": [
            {
                "slug": spec.slug,
                "category": spec.category,
                "sample_id": spec.sample_id,
                "line": spec.sample_id + 1,
                "path": samples[spec.sample_id]["path"],
                "span_type": samples[spec.sample_id]["span_type"],
            }
            for spec in specs
        ],
        "hero_reel": [
            {
                "sample_id": idx,
                "line": idx + 1,
                "compare_base": is_cmp,
                "path": samples[idx]["path"],
                "span_type": samples[idx]["span_type"],
                "edit_sim": samples[idx]["finetuned_edit_sim"],
            }
            for idx, is_cmp in reel_selection
        ],
        "files": [p.name for p in sorted(generated)],
    }
    print(f"Wrote {len(generated)} assets to {args.out_dir}")
    if args.only == "all":
        (args.out_dir / "manifest.json").write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
