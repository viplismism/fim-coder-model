"""Render the evaluation artifacts as one self-contained, offline HTML page.

Everything (CSS, SVG charts, JavaScript, data) is inlined; the page makes no
network requests. Static parts are escaped with :func:`html.escape`. Sample
data is embedded as JSON inside ``<script type="application/json">`` with
``<``, ``>`` and ``&`` escaped, and the explorer only ever writes it into the
DOM via ``textContent``, so arbitrary source code cannot break out of the page.
"""

from __future__ import annotations

import json
from html import escape

CONTEXT_CHARS = 1200  # prefix tail / suffix head shown per sample
MODEL_LABELS = {"base": "Base", "finetuned": "Fine-tuned"}


# --- formatting ---------------------------------------------------------------------------


def _pct(value: float | None) -> str:
    return "—" if value is None else f"{value * 100:.1f}%"


def _delta_points(value: float | None) -> float | None:
    """Delta in percentage points, rounded for display (so -0.0004 reads as 0.0)."""
    if value is None:
        return None
    points = round(value * 100, 1)
    return 0.0 if points == 0 else points


def _delta(value: float | None) -> str:
    points = _delta_points(value)
    if points is None:
        return "—"
    return "±0.0 pts" if points == 0 else f"{points:+.1f} pts"


def _delta_class(value: float | None) -> str:
    points = _delta_points(value)
    if not points:
        return "flat"
    return "up" if points > 0 else "down"


def _ci(bucket: dict, key: str, name: str) -> list[float] | None:
    return ((bucket.get("ci95") or {}).get(key) or {}).get(name)


def _ci_pct(ci: list[float] | None) -> str:
    return "" if not ci else f"[{ci[0] * 100:.1f}, {ci[1] * 100:.1f}]"


def _ci_delta(ci: list[float] | None) -> str:
    return "" if not ci else f"[{ci[0] * 100:+.1f}, {ci[1] * 100:+.1f}]"


def _metric(bucket: dict, model: str, name: str) -> float | None:
    return (bucket.get(model) or {}).get(name)


# --- sample preparation -------------------------------------------------------------------


def _tail(text: str, limit: int) -> tuple[str, bool]:
    if len(text) <= limit:
        return text, False
    cut = text[-limit:]
    nl = cut.find("\n")
    return (cut[nl + 1 :] if 0 <= nl < len(cut) - 1 else cut), True


def _head(text: str, limit: int) -> tuple[str, bool]:
    if len(text) <= limit:
        return text, False
    cut = text[:limit]
    nl = cut.rfind("\n")
    return (cut[: nl + 1] if nl > 0 else cut), True


def _outcome(row: dict, has_ft: bool) -> str:
    if not has_ft:
        return "base_exact" if row.get("base_em") else "base_miss"
    base, ft = bool(row.get("base_em")), bool(row.get("finetuned_em"))
    if base and ft:
        return "both_exact"
    if ft:
        return "finetuned_wins"
    if base:
        return "base_wins"
    return "both_miss"


def prepare_samples(rows: list[dict], has_ft: bool) -> list[dict]:
    """Trim context and keep only what the explorer displays."""
    out = []
    for row in rows:
        prefix, prefix_cut = _tail(row.get("prefix") or "", CONTEXT_CHARS)
        suffix, suffix_cut = _head(row.get("suffix") or "", CONTEXT_CHARS)
        sample = {
            "path": row.get("path") or "",
            "span_type": row.get("span_type") or "",
            "prefix": prefix,
            "prefix_cut": prefix_cut,
            "suffix": suffix,
            "suffix_cut": suffix_cut,
            "truth": row.get("ground_truth") or "",
            "base": row.get("base_prediction") or "",
            "base_em": bool(row.get("base_em")),
            "base_es": row.get("base_edit_sim"),
            "outcome": _outcome(row, has_ft),
        }
        if has_ft:
            sample |= {
                "ft": row.get("finetuned_prediction") or "",
                "ft_em": bool(row.get("finetuned_em")),
                "ft_es": row.get("finetuned_edit_sim"),
            }
        out.append(sample)
    return out


def embed_json(data: object) -> str:
    """JSON that is safe inside a ``<script>`` element (no ``</script>``, no ``<!--``)."""
    text = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    return (
        text.replace("&", "\\u0026")
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace(" ", "\\u2028")
        .replace(" ", "\\u2029")
    )


# --- static sections ----------------------------------------------------------------------


def _card(title: str, rows: list[tuple[str, ...]], note: str = "") -> str:
    """Rows are ``(label, value, css_class)`` plus an optional muted CI string."""
    parts = []
    for k, v, cls, *rest in rows:
        sub = rest[0] if rest else ""
        sub_html = f'<small class="ci">{escape(sub)}</small>' if sub else ""
        parts.append(
            f'<div class="kv"><span>{escape(k)}</span><b class="{cls}">{escape(v)}{sub_html}</b></div>'
        )
    body = "".join(parts)
    note_html = f'<p class="note">{escape(note)}</p>' if note else ""
    return f'<section class="card"><h3>{escape(title)}</h3>{body}{note_html}</section>'


def _metric_card(title: str, bucket: dict, name: str, has_ft: bool) -> str:
    rows = [("Base", _pct(_metric(bucket, "base", name)), "", _ci_pct(_ci(bucket, "base", name)))]
    if has_ft:
        d = _metric(bucket, "delta", name)
        rows += [
            (
                "Fine-tuned",
                _pct(_metric(bucket, "finetuned", name)),
                "",
                _ci_pct(_ci(bucket, "finetuned", name)),
            ),
            ("Δ", _delta(d), _delta_class(d), _ci_delta(_ci(bucket, "delta", name))),
        ]
    return _card(title, rows)


def _group_card(groups: dict, has_ft: bool) -> str:
    rows = []
    for g in ("ast", "random"):
        b = groups.get(g) or {}
        label = f"{g.upper() if g == 'ast' else 'Random'} ({b.get('count', 0)})"
        if has_ft:
            for name, short in (("edit_similarity", "Edit Sim"), ("exact_match", "EM")):
                d = _metric(b, "delta", name)
                ci = _ci_delta(_ci(b, "delta", name))
                rows.append((f"{label} Δ {short}", _delta(d), _delta_class(d), ci))
        else:
            rows.append((f"{label} Edit Sim", _pct(_metric(b, "base", "edit_similarity")), ""))
    return _card("AST vs. random spans", rows)


def _humaneval_card(he: dict) -> str:
    if he.get("status") != "ok":
        return _card(
            "HumanEval-Infilling pass@1",
            [("Status", "skipped", "muted")],
            he.get("reason") or "not run",
        )
    base, ft = he.get("base") or {}, he.get("finetuned")
    rows = [("Base", _pct(base.get("pass_at_1")), "", _ci_pct(base.get("ci95")))]
    counts = [f"base {base.get('passed')}/{base.get('num_tasks')}"]
    if ft:
        d = he.get("delta_pass_at_1")
        rows += [
            ("Fine-tuned", _pct(ft.get("pass_at_1")), "", _ci_pct(ft.get("ci95"))),
            ("Δ", _delta(d), _delta_class(d), _ci_delta(he.get("delta_ci95"))),
        ]
        counts.append(f"fine-tuned {ft.get('passed')}/{ft.get('num_tasks')}")
    note = (
        f"{he.get('benchmark', 'HumanEval-Infilling')}: unit tests executed, greedy decoding. "
        f"Passed: {', '.join(counts)}."
    )
    paired = he.get("paired_outcomes")
    if paired:
        note += (
            f" Only base passes {paired['base_only']}, only fine-tuned passes "
            f"{paired['finetuned_only']}."
        )
    return _card("HumanEval-Infilling pass@1", rows, note)


def _chart_rows(metrics: dict) -> list[tuple[str, int, dict]]:
    rows = [("overall", metrics["overall"]["count"], metrics["overall"])]
    rows += [(g, b["count"], b) for g, b in metrics["by_group"].items() if b["count"]]
    rows += [(t, b["count"], b) for t, b in metrics["by_span_type"].items()]
    return rows


def _svg_chart(title: str, rows: list[tuple[str, int, dict]], name: str, models: list[str]) -> str:
    label_w, bar_w, value_w, bar_h, gap = 190, 430, 70, 13, 12
    row_h = bar_h * len(models) + gap
    width = label_w + bar_w + value_w
    height = row_h * len(rows) + 8
    svg_open = (
        f'<svg class="chart" viewBox="0 0 {width} {height}" role="img" '
        f'aria-label="{escape(title)}" preserveAspectRatio="xMinYMin meet">'
    )
    parts = [svg_open]
    for i, (label, count, bucket) in enumerate(rows):
        y0 = i * row_h + 4
        parts.append(
            f'<text class="lbl" x="{label_w - 10}" y="{y0 + bar_h * len(models) / 2 + 4}" '
            f'text-anchor="end">{escape(label)} <tspan class="cnt">({count})</tspan></text>'
        )
        for j, model in enumerate(models):
            value = _metric(bucket, model, name)
            w = 0 if value is None else max(value * bar_w, 1.5)
            y = y0 + j * bar_h
            ci = _ci(bucket, model, name)
            tip = f"{label} · {MODEL_LABELS[model]}: {_pct(value)}"
            if ci:
                tip += f" (95% CI {_ci_pct(ci)})"
            parts.append(
                f'<rect class="bar {model}" x="{label_w}" y="{y}" width="{w:.1f}" '
                f'height="{bar_h - 3}" rx="2"><title>{escape(tip)}</title></rect>'
            )
            text_x = label_w + w + 5
            if ci:
                lo_x, hi_x = label_w + ci[0] * bar_w, label_w + ci[1] * bar_w
                mid = y + (bar_h - 3) / 2
                parts.append(
                    f'<path class="whisker" d="M{lo_x:.1f} {mid:.1f}H{hi_x:.1f}'
                    f"M{lo_x:.1f} {mid - 3:.1f}V{mid + 3:.1f}"
                    f'M{hi_x:.1f} {mid - 3:.1f}V{mid + 3:.1f}"/>'
                )
                text_x = max(text_x, hi_x + 5)
            parts.append(
                f'<text class="val" x="{text_x:.1f}" y="{y + bar_h - 4}">'
                f"{escape(_pct(value))}</text>"
            )
    parts.append("</svg>")
    legend = "".join(
        f'<span class="key"><i class="sw {m}"></i>{MODEL_LABELS[m]}</span>' for m in models
    )
    return (
        f'<figure><figcaption>{escape(title)}<span class="legend">{legend}</span></figcaption>'
        f'<div class="chartwrap">{"".join(parts)}</div></figure>'
    )


def _table(metrics: dict, has_ft: bool) -> str:
    head = [
        "Span Type",
        "Samples",
        "Base EM",
        "Fine-Tuned EM",
        "Δ EM",
        "Base Edit Sim",
        "Fine-Tuned Edit Sim",
        "Δ Edit Sim",
    ]
    rows = []
    for label, count, b in _chart_rows(metrics):
        cells = [f"<td><code>{escape(label)}</code></td>", f"<td class=num>{count}</td>"]
        for name in ("exact_match", "edit_similarity"):
            d = _metric(b, "delta", name) if has_ft else None
            d_ci = _ci_delta(_ci(b, "delta", name)) if has_ft else ""
            d_ci_html = f'<small class="ci">{escape(d_ci)}</small>' if d_ci else ""
            base_tip = _ci_pct(_ci(b, "base", name))
            ft_tip = _ci_pct(_ci(b, "finetuned", name)) if has_ft else ""
            cells += [
                f'<td class=num title="95% CI {base_tip}">{_pct(_metric(b, "base", name))}</td>'
                if base_tip
                else f"<td class=num>{_pct(_metric(b, 'base', name))}</td>",
                f'<td class=num title="95% CI {ft_tip}">{_pct(_metric(b, "finetuned", name))}</td>'
                if ft_tip
                else f"<td class=num>{_pct(_metric(b, 'finetuned', name)) if has_ft else '—'}</td>",
                f'<td class="num {_delta_class(d)}">{_delta(d)}{d_ci_html}</td>',
            ]
        group_row = ' class="grp"' if ":" not in label else ""
        rows.append(f"<tr{group_row}>{''.join(cells)}</tr>")
    ths = "".join(f"<th>{escape(h)}</th>" for h in head)
    return (
        f'<div class="tablewrap"><table><thead><tr>{ths}</tr></thead>'
        f"<tbody>{''.join(rows)}</tbody></table></div>"
    )


# --- page ---------------------------------------------------------------------------------

CSS = """
:root{--bg:#f7f7f5;--panel:#fff;--ink:#1d1d1f;--muted:#6b6b70;--line:#e3e3e0;--code:#f2f2ef;
--base:#8a8f98;--ft:#2f6fde;--up:#1a7f37;--down:#c0392b;--hole:#f5c542;--hole-ink:#1d1d1f;
--badge:#ececea;--accent:#2f6fde}
@media (prefers-color-scheme:dark){:root{--bg:#141416;--panel:#1c1c1f;--ink:#ececef;--muted:#9a9aa2;
--line:#2c2c31;--code:#232327;--base:#7c818b;--ft:#5b93f5;--up:#4cc06b;--down:#f0776a;--hole:#c99a1a;
--hole-ink:#141416;--badge:#2a2a2f;--accent:#5b93f5}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.5 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
main{max-width:1200px;margin:0 auto;padding:28px 16px 64px}
h1{font-size:22px;margin:0 0 4px}h2{font-size:17px;margin:36px 0 12px}h3{font-size:13px;margin:0 0 10px;color:var(--muted);font-weight:600;text-transform:uppercase;letter-spacing:.03em}
code,pre{font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;font-size:12.5px}
.meta{color:var(--muted);display:flex;flex-wrap:wrap;gap:6px 18px;margin:6px 0 0}
.meta b{color:var(--ink);font-weight:600}
.pill{display:inline-block;padding:1px 8px;border-radius:999px;background:var(--badge);font-size:12px}
.pill.ok{background:color-mix(in srgb,var(--up) 18%,transparent);color:var(--up)}
.note-top{margin:14px 0 0;color:var(--muted);font-size:13px}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:12px;margin-top:20px}
.card{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:14px 16px}
.kv{display:flex;justify-content:space-between;gap:10px;padding:3px 0}
.kv span{color:var(--muted)}.kv b{font-variant-numeric:tabular-nums}
.up{color:var(--up)}.down{color:var(--down)}.flat,.muted{color:var(--muted)}
.note{margin:8px 0 0;color:var(--muted);font-size:12px}
.ci{color:var(--muted);font-weight:400;font-size:11px;margin-left:6px}
td .ci{display:block;margin-left:0}
.chart .whisker{stroke:var(--ink);stroke-width:1;opacity:.55;fill:none}
.charts{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,520px),1fr));gap:12px}
figure{margin:0;background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:12px 14px}
figcaption{font-weight:600;margin-bottom:8px;display:flex;justify-content:space-between;flex-wrap:wrap;gap:8px}
.legend{font-weight:400;color:var(--muted);font-size:12px;display:flex;gap:12px}
.key{display:inline-flex;align-items:center;gap:5px}.sw{width:10px;height:10px;border-radius:2px;display:inline-block}
.sw.base,.bar.base{background:var(--base);fill:var(--base)}.sw.finetuned,.bar.finetuned{background:var(--ft);fill:var(--ft)}
.chartwrap{overflow-x:auto}.chart{width:100%;min-width:560px;height:auto;display:block}.chart text{fill:var(--ink);font-size:11px}
.chart .cnt,.chart .val{fill:var(--muted)}
.tablewrap{overflow-x:auto;background:var(--panel);border:1px solid var(--line);border-radius:10px}
table{border-collapse:collapse;width:100%;min-width:760px}
th,td{padding:7px 12px;border-bottom:1px solid var(--line);text-align:left;white-space:nowrap}
th{font-size:12px;color:var(--muted);font-weight:600}td.num{text-align:right;font-variant-numeric:tabular-nums}
tr.grp td{background:color-mix(in srgb,var(--badge) 55%,transparent);font-weight:600}
tbody tr:last-child td{border-bottom:0}
.controls{display:flex;flex-wrap:wrap;gap:10px;align-items:center;background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:10px 12px;position:sticky;top:0;z-index:2}
.controls select,.controls input{font:inherit;color:var(--ink);background:var(--bg);border:1px solid var(--line);border-radius:6px;padding:5px 8px}
.controls input{flex:1;min-width:180px}.controls .count{color:var(--muted);font-size:13px;margin-left:auto}
.sample{background:var(--panel);border:1px solid var(--line);border-radius:10px;margin-top:12px;overflow:hidden}
.shead{display:flex;flex-wrap:wrap;gap:6px 10px;align-items:center;padding:10px 14px;border-bottom:1px solid var(--line)}
.shead .path{font-family:ui-monospace,Menlo,Consolas,monospace;font-size:12.5px;word-break:break-all;flex:1 1 260px}
.badge{font-size:11.5px;padding:2px 8px;border-radius:999px;background:var(--badge);white-space:nowrap}
.badge.hit{color:var(--up)}.badge.miss{color:var(--muted)}.badge.type{color:var(--accent)}
details{padding:0 14px;border-bottom:1px solid var(--line)}summary{cursor:pointer;color:var(--muted);padding:8px 0;font-size:13px}
.ctx{max-height:320px}
.hole{background:var(--hole);color:var(--hole-ink);border-radius:3px;padding:0 4px;font-weight:600}
.cut{color:var(--muted);font-style:italic}
.cols{display:grid;grid-template-columns:repeat(var(--n),minmax(0,1fr))}
.col{border-right:1px solid var(--line);min-width:0}.col:last-child{border-right:0}
.col h4{margin:0;padding:7px 12px;font-size:12px;color:var(--muted);font-weight:600;border-bottom:1px solid var(--line);display:flex;justify-content:space-between}
pre{margin:0;padding:10px 12px;background:var(--code);overflow:auto;white-space:pre;tab-size:4;max-height:360px}
pre.empty::before{content:"(empty completion)";color:var(--muted);font-style:italic;font-family:system-ui,sans-serif}
.more{display:block;margin:16px auto 0;font:inherit;padding:8px 18px;border-radius:8px;border:1px solid var(--line);background:var(--panel);color:var(--ink);cursor:pointer}
.empty-state{color:var(--muted);text-align:center;padding:28px}
@media (max-width:720px){.cols{grid-template-columns:1fr}.col{border-right:0;border-bottom:1px solid var(--line)}.controls{position:static}}
"""

JS = r"""
(function () {
  "use strict";
  var SAMPLES = JSON.parse(document.getElementById("samples-data").textContent);
  var HAS_FT = document.body.getAttribute("data-has-ft") === "1";
  var PAGE = 50;
  var state = { span: "all", outcome: "all", q: "", shown: PAGE };

  function pct(v) { return (v === null || v === undefined) ? "—" : (v * 100).toFixed(1) + "%"; }
  function el(tag, cls, text) {
    var e = document.createElement(tag);
    if (cls) { e.className = cls; }
    if (text !== undefined) { e.textContent = text; }
    return e;
  }
  function codeBlock(text) {
    var pre = el("pre", text ? "" : "empty");
    pre.appendChild(el("code", "", text));
    return pre;
  }
  function badge(label, em, es) {
    return el("span", "badge " + (em ? "hit" : "miss"),
      label + " " + (em ? "EM ✓" : "EM ✗") + " · ES " + pct(es));
  }

  function matches(s) {
    if (state.span === "group:ast" && s.span_type.indexOf("ast:") !== 0) { return false; }
    if (state.span === "group:random" && s.span_type.indexOf("random:") !== 0) { return false; }
    if (state.span.indexOf("type:") === 0 && s.span_type !== state.span.slice(5)) { return false; }
    if (state.outcome !== "all" && s.outcome !== state.outcome) { return false; }
    if (state.q) {
      var hay = (s.path + "\n" + s.prefix + "\n" + s.suffix + "\n" + s.truth + "\n" + s.base +
        "\n" + (s.ft || "")).toLowerCase();
      if (hay.indexOf(state.q) === -1) { return false; }
    }
    return true;
  }

  function card(s) {
    var root = el("article", "sample");
    var head = el("div", "shead");
    head.appendChild(el("span", "path", s.path));
    head.appendChild(el("span", "badge type", s.span_type));
    head.appendChild(badge("Base", s.base_em, s.base_es));
    if (HAS_FT) { head.appendChild(badge("Fine-tuned", s.ft_em, s.ft_es)); }
    root.appendChild(head);

    var det = el("details");
    det.appendChild(el("summary", "", "FIM context (prefix · hole · suffix)"));
    var pre = el("pre", "ctx");
    var code = el("code");
    if (s.prefix_cut) { code.appendChild(el("span", "cut", "… (earlier context trimmed)\n")); }
    code.appendChild(document.createTextNode(s.prefix));
    code.appendChild(el("span", "hole", "<HOLE>"));
    code.appendChild(document.createTextNode(s.suffix));
    if (s.suffix_cut) { code.appendChild(el("span", "cut", "\n… (later context trimmed)")); }
    pre.appendChild(code);
    det.appendChild(pre);
    root.appendChild(det);

    var cols = el("div", "cols");
    var panes = [["Ground truth", s.truth, null], ["Base model", s.base, s.base_es]];
    if (HAS_FT) { panes.push(["Fine-tuned model", s.ft, s.ft_es]); }
    cols.style.setProperty("--n", String(panes.length));
    panes.forEach(function (p) {
      var col = el("div", "col");
      var h = el("h4");
      h.appendChild(el("span", "", p[0]));
      if (p[2] !== null) { h.appendChild(el("span", "", "ES " + pct(p[2]))); }
      col.appendChild(h);
      col.appendChild(codeBlock(p[1]));
      cols.appendChild(col);
    });
    root.appendChild(cols);
    return root;
  }

  var list = document.getElementById("samples");
  var more = document.getElementById("more");
  var count = document.getElementById("count");

  function render() {
    var hits = SAMPLES.filter(matches);
    var frag = document.createDocumentFragment();
    hits.slice(0, state.shown).forEach(function (s) { frag.appendChild(card(s)); });
    list.replaceChildren(frag);
    if (!hits.length) { list.appendChild(el("p", "empty-state", "No samples match these filters.")); }
    count.textContent = "Showing " + Math.min(state.shown, hits.length) + " of " + hits.length +
      " (" + SAMPLES.length + " total)";
    more.hidden = hits.length <= state.shown;
  }

  function bind(id, key, evt) {
    var input = document.getElementById(id);
    var timer = null;
    input.addEventListener(evt, function () {
      clearTimeout(timer);
      timer = setTimeout(function () {
        state[key] = key === "q" ? input.value.trim().toLowerCase() : input.value;
        state.shown = PAGE;
        render();
      }, key === "q" ? 150 : 0);
    });
  }
  bind("f-span", "span", "change");
  bind("f-outcome", "outcome", "change");
  bind("f-search", "q", "input");
  more.addEventListener("click", function () { state.shown += PAGE; render(); });
  render();
})();
"""


def _options(pairs: list[tuple[str, str]]) -> str:
    return "".join(f'<option value="{escape(v)}">{escape(label)}</option>' for v, label in pairs)


def render_report(summary: dict, rows: list[dict]) -> str:
    metrics = summary["metrics"]
    models = [m for m in metrics.get("models", []) if m in MODEL_LABELS] or ["base"]
    has_ft = "finetuned" in models
    he = summary.get("humaneval_infilling") or {"status": "skipped", "reason": "not recorded"}
    samples = prepare_samples(rows, has_ft)

    repo = escape(str(summary.get("repo", "")))
    model = escape(str(summary.get("model", "")))
    adapter = summary.get("adapter_path")
    adapter_html = f"<code>{escape(adapter)}</code>" if adapter else "base only"
    n = summary.get("num_samples", len(rows))
    scope = (
        '<span class="pill ok">Full held-out set</span>'
        if summary.get("full_held_out")
        else '<span class="pill">Subset (evaluation.max_samples)</span>'
    )

    cards = "".join(
        [
            _metric_card("Exact match (overall)", metrics["overall"], "exact_match", has_ft),
            _metric_card(
                "Edit similarity (overall)", metrics["overall"], "edit_similarity", has_ft
            ),
            _group_card(metrics["by_group"], has_ft),
            _humaneval_card(he),
        ]
    )
    ci_note = ""
    if metrics.get("ci"):
        ci_note = (
            " Brackets and chart whiskers are 95% confidence intervals: a paired bootstrap over "
            f"held-out samples ({metrics['ci'].get('n_boot')} resamples) for exact match and edit "
            "similarity, and Wilson intervals for pass@1 (paired bootstrap over tasks for its Δ)."
        )
    chart_rows = _chart_rows(metrics)
    charts = _svg_chart("Edit similarity", chart_rows, "edit_similarity", models) + _svg_chart(
        "Exact match", chart_rows, "exact_match", models
    )

    span_types = sorted({s["span_type"] for s in samples})
    span_opts = _options(
        [("all", "All span types"), ("group:ast", "ast:*"), ("group:random", "random:*")]
        + [(f"type:{t}", t) for t in span_types]
    )
    outcome_pairs = (
        [
            ("all", "All outcomes"),
            ("finetuned_wins", "Fine-tuned wins (EM)"),
            ("base_wins", "Base wins (EM)"),
            ("both_exact", "Both exact"),
            ("both_miss", "Both miss"),
        ]
        if has_ft
        else [("all", "All outcomes"), ("base_exact", "Exact"), ("base_miss", "Miss")]
    )

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>FIM Eval: {repo}</title>
<style>{CSS}</style>
</head>
<body data-has-ft="{1 if has_ft else 0}">
<main>
<header>
<h1>FIM autocomplete evaluation: {repo}</h1>
<div class="meta">
<span>Model <b>{model}</b></span>
<span>Adapter <b>{adapter_html}</b></span>
<span>Samples <b>{n}</b></span>
{scope}
</div>
<p class="note-top">Exact match and edit similarity compare completion text with the held-out
middle; nothing is executed. pass@1 is reported only for HumanEval-Infilling, where unit tests
are run.{escape(ci_note)}</p>
</header>
<div class="cards">{cards}</div>

<h2>By span type</h2>
<div class="charts">{charts}</div>

<h2>Breakdown</h2>
{_table(metrics, has_ft)}

<h2>Sample explorer</h2>
<div class="controls">
<select id="f-span" aria-label="Span type">{span_opts}</select>
<select id="f-outcome" aria-label="Outcome">{_options(outcome_pairs)}</select>
<input id="f-search" type="search" placeholder="Search path or code" aria-label="Search">
<span class="count" id="count"></span>
</div>
<div id="samples"></div>
<button class="more" id="more" type="button" hidden>Show more</button>
</main>
<script type="application/json" id="samples-data">{embed_json(samples)}</script>
<script>{JS}</script>
</body>
</html>
"""
