import json
import re
import shutil
import subprocess
from html.parser import HTMLParser
from pathlib import Path

import pytest
import yaml

from fim_coder import reporting
from fim_coder.cli import main
from fim_coder.config import HarnessConfig
from fim_coder.evaluation.metrics import aggregate_scores, score
from fim_coder.reporting.html import render_report

XSS = "</script><img src=x onerror=alert(1)>"
SPAN_TYPES = ["ast:function", "ast:struct", "ast:impl", "random:single_line", "random:multi_line"]


def make_rows(n: int, with_ft: bool = True) -> list[dict]:
    rows = []
    for i in range(n):
        truth = f"    let value_{i} = compute({i});\n"
        base = truth if i % 3 == 0 else f"    let value_{i} = other();\n"
        ft = truth if i % 4 != 1 else "    todo!()\n"
        row = {
            "path": f"crates/c{i % 7}/src/lib.rs",
            "span_type": SPAN_TYPES[i % len(SPAN_TYPES)],
            "prefix": f"fn f{i}() {{\n" + "    // filler\n" * 200,
            "suffix": "}\n" + "// tail\n" * 200,
            "ground_truth": truth,
            "base_prediction": base,
            **{f"base_{k}": v for k, v in score(base, truth).items()},
        }
        if with_ft:
            row["finetuned_prediction"] = ft
            row |= {f"finetuned_{k}": v for k, v in score(ft, truth).items()}
        else:
            row |= {f"finetuned_{k}": None for k in ("prediction", "em", "em_stripped", "edit_sim")}
        rows.append(row)
    return rows


def add_xss_row(rows: list[dict]) -> None:
    rows.append(
        {
            "path": "src/<b>evil</b>.rs",
            "span_type": "ast:function",
            "prefix": "// <!-- open comment\n",
            "suffix": "\n<script>alert(2)</script>\n",
            "ground_truth": XSS,
            "base_prediction": "a & b < c > d",
            **{f"base_{k}": v for k, v in score("a & b < c > d", XSS).items()},
            "finetuned_prediction": XSS,
            **{f"finetuned_{k}": v for k, v in score(XSS, XSS).items()},
        }
    )


def make_summary(rows: list[dict], he: dict | None = None, adapter="runs/toy/r1/adapter") -> dict:
    return {
        "repo": "toy",
        "model": "deepseek-ai/deepseek-coder-6.7b-base",
        "adapter_path": adapter,
        "num_samples": len(rows),
        "full_held_out": True,
        "metrics": aggregate_scores(rows),
        "humaneval_infilling": he
        or {
            "status": "ok",
            "benchmark": "HumanEval-SingleLineInfilling",
            "base": {"status": "ok", "num_tasks": 1033, "passed": 650, "pass_at_1": 0.6292},
            "finetuned": {"status": "ok", "num_tasks": 1033, "passed": 640, "pass_at_1": 0.6196},
            "delta_pass_at_1": -0.0096,
        },
    }


class _ScriptGrabber(HTMLParser):
    def __init__(self):
        super().__init__()
        self.scripts: list[tuple[dict, str]] = []
        self._attrs = None
        self.tags: list[str] = []

    def handle_starttag(self, tag, attrs):
        self.tags.append(tag)
        if tag == "script":
            self._attrs = dict(attrs)
            self.scripts.append((self._attrs, ""))

    def handle_data(self, data):
        if self._attrs is not None:
            attrs, text = self.scripts[-1]
            self.scripts[-1] = (attrs, text + data)

    def handle_endtag(self, tag):
        if tag == "script":
            self._attrs = None


def parse(html: str) -> _ScriptGrabber:
    grabber = _ScriptGrabber()
    grabber.feed(html)
    return grabber


# --- rendering ------------------------------------------------------------------------------


def test_report_is_self_contained_and_complete():
    rows = make_rows(40)
    html = render_report(make_summary(rows), rows)
    assert html.startswith("<!doctype html>")
    assert "http://" not in html and "https://" not in html
    assert "<link" not in html
    assert not re.search(r"<script[^>]*\bsrc=", html)
    assert "<svg" in html and 'class="bar finetuned"' in html and 'class="bar base"' in html

    for header in [
        "Span Type",
        "Samples",
        "Base EM",
        "Fine-Tuned EM",
        "Δ EM",
        "Base Edit Sim",
        "Fine-Tuned Edit Sim",
        "Δ Edit Sim",
    ]:
        assert f"<th>{header}</th>" in html
    for bucket in ["overall", "ast", "random", *SPAN_TYPES]:
        assert f"<code>{bucket}</code>" in html
    assert "Full held-out set" in html
    assert "runs/toy/r1/adapter" in html

    # pass@1 belongs to HumanEval only, never to the string-matching sections
    he_card = html[html.index("HumanEval-Infilling pass@1") :]
    assert "62.9%" in he_card and "-1.0 pts" in he_card
    assert "base 650/1033, fine-tuned 640/1033" in he_card
    breakdown = html[html.index("<h2>Breakdown</h2>") : html.index("<h2>Sample explorer</h2>")]
    charts = html[html.index("<h2>By span type</h2>") : html.index("<h2>Breakdown</h2>")]
    assert "pass@" not in breakdown and "pass@" not in charts

    scripts = parse(html).scripts
    assert [a.get("type") for a, _ in scripts] == ["application/json", None]
    data = json.loads(scripts[0][1])
    assert len(data) == 40
    assert data[0]["prefix_cut"] is True and len(data[0]["prefix"]) <= 1200
    assert data[0]["suffix"].startswith("}\n")


def test_untrusted_code_is_escaped():
    rows = make_rows(5)
    add_xss_row(rows)
    summary = make_summary(rows)
    summary["repo"] = "toy<script>alert(3)</script>"
    html = render_report(summary, rows)

    assert XSS not in html
    assert "<img" not in html
    assert "<b>evil" not in html
    assert "alert(3)</script>" not in html
    assert html.count("</script>") == 2  # only the two script elements the page emits
    assert "<!--" not in html

    grabber = parse(html)
    assert "img" not in grabber.tags  # the injected <img> never became an element
    data = json.loads(grabber.scripts[0][1])
    evil = next(s for s in data if s["path"] == "src/<b>evil</b>.rs")
    assert evil["truth"] == XSS and evil["ft"] == XSS
    assert evil["base"] == "a & b < c > d"
    assert evil["suffix"] == "\n<script>alert(2)</script>\n"


def test_base_only_report_renders_cleanly():
    rows = make_rows(12, with_ft=False)
    summary = make_summary(rows, he={"status": "skipped", "reason": "offline"}, adapter=None)
    html = render_report(summary, rows)
    assert 'data-has-ft="0"' in html
    visible = re.sub(r"<script.*?</script>", "", html, flags=re.DOTALL)
    assert "NaN" not in visible and "undefined" not in visible and "None" not in visible
    assert "base only" in html
    assert 'class="bar finetuned"' not in html
    assert "skipped" in html and "offline" in html
    assert '<option value="base_exact">' in html and "finetuned_wins" not in html
    data = json.loads(parse(html).scripts[0][1])
    assert all("ft" not in s for s in data)


def test_tiny_deltas_render_as_flat_zero():
    from fim_coder.reporting.html import _delta, _delta_class

    assert _delta(-0.0004) == "±0.0 pts" and _delta_class(-0.0004) == "flat"
    assert _delta(0.0) == "±0.0 pts" and _delta_class(None) == "flat"
    assert _delta(0.0123) == "+1.2 pts" and _delta_class(0.0123) == "up"
    assert _delta(-0.05) == "-5.0 pts" and _delta_class(-0.05) == "down"
    assert _delta(None) == "—"


def test_confidence_intervals_rendered():
    rows = make_rows(60)
    summary = make_summary(rows)
    summary["humaneval_infilling"] |= {
        "delta_ci95": [-0.03, 0.011],
        "paired_outcomes": {
            "both_pass": 600,
            "base_only": 50,
            "finetuned_only": 40,
            "neither": 343,
        },
    }
    summary["humaneval_infilling"]["base"]["ci95"] = [0.5995, 0.6578]
    summary["humaneval_infilling"]["finetuned"]["ci95"] = [0.5898, 0.6485]
    html = render_report(summary, rows)
    m = summary["metrics"]
    lo, hi = m["overall"]["ci95"]["delta"]["exact_match"]
    assert f"[{lo * 100:+.1f}, {hi * 100:+.1f}]" in html  # overall delta EM CI in card and table
    assert 'class="whisker"' in html
    assert "95% confidence intervals" in html and "2000 resamples" in html
    he_card = html[html.index("HumanEval-Infilling pass@1") : html.index("<h2>By span type</h2>")]
    assert "[60.0, 65.8]" in he_card and "[-3.0, +1.1]" in he_card
    assert "Only base passes 50, only fine-tuned passes 40" in he_card


def test_summary_without_cis_still_renders():
    rows = make_rows(10)
    summary = make_summary(rows)
    summary["metrics"] = aggregate_scores(rows, ci=False)
    html = render_report(summary, rows)
    assert 'class="whisker"' not in html and "confidence intervals" not in html
    assert 'class="ci"' not in html


def test_subset_badge():
    rows = make_rows(3)
    summary = make_summary(rows) | {"full_held_out": False}
    assert "Subset (evaluation.max_samples)" in render_report(summary, rows)


# --- explorer JavaScript (executed with node against a tiny DOM shim) -----------------------

DOM_SHIM = r"""
const fs = require("fs");
const html = fs.readFileSync(process.argv[2], "utf8");
const data = html.match(/<script type="application\/json" id="samples-data">([\s\S]*?)<\/script>/)[1];
const app = html.match(/<script>([\s\S]*?)<\/script>\s*<\/body>/)[1];
const hasFt = /data-has-ft="1"/.test(html);
class N {
  constructor(tag) { this.tag = tag; this.kids = []; this.className = ""; this.own = "";
    this.listeners = {}; this.hidden = false; this.value = "";
    this.style = { setProperty: (k, v) => { this.style[k] = v; } }; }
  appendChild(c) { if (c.frag) { this.kids.push(...c.kids); } else { this.kids.push(c); } return c; }
  replaceChildren(...cs) { this.kids = []; cs.forEach((c) => this.appendChild(c)); }
  set textContent(t) { this.own = String(t); this.kids = []; }
  get textContent() { return this.own + this.kids.map((k) => k.textContent).join(""); }
  addEventListener(e, f) { (this.listeners[e] = this.listeners[e] || []).push(f); }
  fire(e) { (this.listeners[e] || []).forEach((f) => f()); }
}
const ids = {};
["samples", "more", "count", "f-span", "f-outcome", "f-search"].forEach((i) => { ids[i] = new N("div"); });
ids["samples-data"] = { textContent: data };
global.document = {
  getElementById: (i) => ids[i],
  createElement: (t) => new N(t),
  createTextNode: (t) => { const n = new N("#text"); n.textContent = t; return n; },
  createDocumentFragment: () => { const f = new N("#frag"); f.frag = true; return f; },
  body: { getAttribute: () => (hasFt ? "1" : "0") },
};
global.setTimeout = (f) => f();
global.clearTimeout = () => {};
new Function(app)();
const snap = (label) => ({ label, count: ids.count.textContent, cards: ids.samples.kids.length,
  more: !ids.more.hidden, text: ids.samples.textContent });
const out = [snap("initial")];
ids.more.fire("click"); out.push(snap("more"));
const set = (id, v, evt) => { ids[id].value = v; ids[id].fire(evt); };
set("f-span", "group:random", "change"); out.push(snap("random"));
set("f-span", "type:ast:struct", "change"); out.push(snap("struct"));
set("f-span", "all", "change"); set("f-outcome", hasFt ? "finetuned_wins" : "base_miss", "change");
out.push(snap("outcome"));
set("f-outcome", "all", "change"); set("f-search", "EVIL", "input"); out.push(snap("search"));
set("f-search", "no-such-thing-anywhere", "input"); out.push(snap("none"));
console.log(JSON.stringify(out.map((o) => ({ ...o, text: o.text.slice(0, 4000) }))));
"""


def run_explorer(tmp_path: Path, html: str) -> dict:
    node = shutil.which("node")
    if node is None:
        pytest.skip("node not installed")
    page, shim = tmp_path / "report.html", tmp_path / "shim.js"
    page.write_text(html, encoding="utf-8")
    shim.write_text(DOM_SHIM, encoding="utf-8")
    proc = subprocess.run(
        [node, str(shim), str(page)], capture_output=True, text=True, timeout=60, check=False
    )
    assert proc.returncode == 0, proc.stderr
    return {snap["label"]: snap for snap in json.loads(proc.stdout)}


def test_explorer_filters_and_pagination(tmp_path):
    rows = make_rows(1500)
    add_xss_row(rows)
    snaps = run_explorer(tmp_path, render_report(make_summary(rows), rows))

    assert snaps["initial"]["cards"] == 50 and snaps["initial"]["more"] is True
    assert snaps["initial"]["count"] == "Showing 50 of 1501 (1501 total)"
    assert snaps["more"]["cards"] == 100
    assert snaps["random"]["count"] == "Showing 50 of 600 (1501 total)"
    assert snaps["struct"]["count"] == "Showing 50 of 300 (1501 total)"
    ft_wins = sum(1 for r in rows if r["finetuned_em"] and not r["base_em"])
    assert snaps["outcome"]["count"] == f"Showing 50 of {ft_wins} (1501 total)"
    assert snaps["search"]["count"] == "Showing 1 of 1 (1501 total)"
    assert XSS in snaps["search"]["text"]  # rendered as text, verbatim
    assert snaps["search"]["more"] is False
    assert snaps["none"]["cards"] == 1 and "No samples match" in snaps["none"]["text"]
    assert "NaN" not in snaps["initial"]["text"] and "undefined" not in snaps["initial"]["text"]


def test_explorer_base_only(tmp_path):
    rows = make_rows(30, with_ft=False)
    html = render_report(make_summary(rows, adapter=None), rows)
    snaps = run_explorer(tmp_path, html)
    misses = sum(1 for r in rows if not r["base_em"])
    assert snaps["initial"]["count"] == "Showing 30 of 30 (30 total)"
    assert snaps["outcome"]["count"] == f"Showing {misses} of {misses} (30 total)"
    assert "Fine-tuned" not in snaps["initial"]["text"]
    assert "NaN" not in snaps["initial"]["text"] and "undefined" not in snaps["initial"]["text"]


# --- stage / CLI ----------------------------------------------------------------------------


def make_cfg(tmp_path: Path) -> HarnessConfig:
    return HarnessConfig.model_validate(
        {
            "repo": {"name": "toy", "local_path": str(tmp_path), "language": "rust"},
            "model": {
                "name": "m",
                "fim_style": "qwen",
                "fim_tokens": {"begin": "<a>", "hole": "<b>", "end": "<c>"},
            },
            "evaluation": {"output_dir": str(tmp_path / "results")},
            "reporting": {"output_path": str(tmp_path / "out" / "report.html")},
        }
    )


def write_artifacts(cfg: HarnessConfig, rows: list[dict]) -> None:
    eval_dir = Path(cfg.evaluation.output_dir) / cfg.repo.name
    eval_dir.mkdir(parents=True, exist_ok=True)
    (eval_dir / "eval_summary.json").write_text(json.dumps(make_summary(rows)), "utf-8")
    (eval_dir / "eval_samples.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows), "utf-8"
    )


def test_run_writes_report(tmp_path):
    cfg = make_cfg(tmp_path)
    write_artifacts(cfg, make_rows(8))
    path = reporting.run(cfg)
    assert path == tmp_path / "out" / "report.html"
    assert path.read_text(encoding="utf-8").startswith("<!doctype html>")


def test_run_missing_summary_hints_eval(tmp_path):
    with pytest.raises(FileNotFoundError, match="fim-coder eval"):
        reporting.run(make_cfg(tmp_path))


def test_run_missing_samples_hints_eval(tmp_path):
    cfg = make_cfg(tmp_path)
    write_artifacts(cfg, make_rows(2))
    (Path(cfg.evaluation.output_dir) / "toy" / "eval_samples.jsonl").unlink()
    with pytest.raises(FileNotFoundError, match="eval_samples.jsonl"):
        reporting.run(cfg)


def test_cli_report_end_to_end(tmp_path, capsys):
    cfg = make_cfg(tmp_path)
    write_artifacts(cfg, make_rows(6))
    config_path = tmp_path / "cfg.yaml"
    config_path.write_text(yaml.safe_dump(cfg.model_dump(mode="json")), encoding="utf-8")
    assert main(["report", "--config", str(config_path)]) == 0
    assert (tmp_path / "out" / "report.html").is_file()
    assert "report.html" in capsys.readouterr().out
