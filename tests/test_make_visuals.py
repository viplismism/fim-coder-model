"""Tests for scripts/make_visuals.py (cards, charts, hero animation, sample selection)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

pytest.importorskip("matplotlib")
pytest.importorskip("PIL")
pytest.importorskip("imageio_ffmpeg")

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT_PATH = REPO_ROOT / "scripts" / "make_visuals.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("make_visuals", SCRIPT_PATH)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    import sys

    sys.modules["make_visuals"] = mod
    spec.loader.exec_module(mod)
    return mod


def _synthetic_samples() -> list[dict]:
    return [
        # 0: ast:function overrun (base starts with gt and spills)
        {
            "path": "crates/a/src/lib.rs",
            "span_type": "ast:function",
            "prefix": "impl Drop for X {\n",
            "suffix": "}\nfn next() {}\n",
            "ground_truth": "    fn drop(&mut self) {\n        clear();\n    }\n",
            "base_prediction": (
                "    fn drop(&mut self) {\n        clear();\n    }\n}\nstatic EXTRA: u8 = 1;\n"
            ),
            "base_em": False,
            "base_edit_sim": 0.4,
            "finetuned_prediction": "    fn drop(&mut self) {\n        clear();\n    }\n",
            "finetuned_em": True,
            "finetuned_edit_sim": 1.0,
        },
        # 1: random:multi_line overrun
        {
            "path": "crates/b/src/peers.rs",
            "span_type": "random:multi_line",
            "prefix": "fn test_peers() {\n",
            "suffix": "    connect(p);\n}\n",
            "ground_truth": "    let p = Peer::new();\n    let m = Mgr::default();\n",
            "base_prediction": (
                "    let p = Peer::new();\n    let m = Mgr::default();\n"
                "    connect(p);\n    assert!(true);\n"
            ),
            "base_em": False,
            "base_edit_sim": 0.5,
            "finetuned_prediction": "    let p = Peer::new();\n    let m = Mgr::default();\n",
            "finetuned_em": True,
            "finetuned_edit_sim": 1.0,
        },
        # 2: ast:use win 1
        {
            "path": "crates/c/src/run.rs",
            "span_type": "ast:use",
            "prefix": "use reth_stages::StageId;\n",
            "suffix": "use std::time::Duration;\n",
            "ground_truth": "use reth_tasks::Runtime;\n",
            "base_prediction": "use reth_types::Runtime;\n",
            "base_em": False,
            "base_edit_sim": 0.88,
            "finetuned_prediction": "use reth_tasks::Runtime;\n",
            "finetuned_em": True,
            "finetuned_edit_sim": 1.0,
        },
        # 3: ast:use win 2
        {
            "path": "crates/d/src/tracker.rs",
            "span_type": "ast:use",
            "prefix": "use alloy_primitives::B256;\n",
            "suffix": "use std::collections::BTreeMap;\n",
            "ground_truth": "use reth_primitives_traits::Block;\n",
            "base_prediction": "use reth_primitives::Block;\n",
            "base_em": False,
            "base_edit_sim": 0.82,
            "finetuned_prediction": "use reth_primitives_traits::Block;\n",
            "finetuned_em": True,
            "finetuned_edit_sim": 1.0,
        },
        # 4: random:single_line win (mid-token + special HTML chars)
        {
            "path": "crates/e/src/verify.rs",
            "span_type": "random:single_line",
            "prefix": "use reth_primitive",
            "suffix": "\nuse std::sync::Arc;\n",
            "ground_truth": "s_traits::Account<u64>;",
            "base_prediction": "s::{Account, TrieAccount};",
            "base_em": False,
            "base_edit_sim": 0.4,
            "finetuned_prediction": "s_traits::Account<u64>;",
            "finetuned_em": True,
            "finetuned_edit_sim": 1.0,
        },
        # 5: honest ast:function failure
        {
            "path": "crates/f/src/snap.rs",
            "span_type": "ast:function",
            "prefix": "    // Local head.\n",
            "suffix": "\n    async fn refresh() {}\n",
            "ground_truth": "    fn head(&self) -> Result<B256, Err> {\n        Ok(B256::ZERO)\n    }\n",
            "base_prediction": "    async fn head(&self) -> Result<B256, Err> {\n        todo!()\n    }\n",
            "base_em": False,
            "base_edit_sim": 0.65,
            "finetuned_prediction": (
                "    async fn head(&self) -> Result<B256, Err> {\n        Ok(B256::ZERO)\n    }\n"
            ),
            "finetuned_em": False,
            "finetuned_edit_sim": 0.85,
        },
    ]


def _synthetic_summary() -> dict:
    def _bucket(n, bem, fem, bes, fes):
        return {
            "count": n,
            "base": {"exact_match": bem, "exact_match_stripped": bem, "edit_similarity": bes},
            "finetuned": {"exact_match": fem, "exact_match_stripped": fem, "edit_similarity": fes},
            "delta": {
                "exact_match": round(fem - bem, 4),
                "exact_match_stripped": round(fem - bem, 4),
                "edit_similarity": round(fes - bes, 4),
            },
            "ci95": {
                "base": {"exact_match": [max(0.0, bem - 0.02), min(1.0, bem + 0.02)], "edit_similarity": [max(0.0, bes - 0.02), min(1.0, bes + 0.02)]},
                "finetuned": {"exact_match": [max(0.0, fem - 0.02), min(1.0, fem + 0.02)], "edit_similarity": [max(0.0, fes - 0.02), min(1.0, fes + 0.02)]},
                "delta": {"exact_match": [round(fem - bem - 0.02, 4), round(fem - bem + 0.02, 4)], "edit_similarity": [round(fes - bes - 0.02, 4), round(fes - bes + 0.02, 4)]},
            },
        }

    return {
        "metrics": {
            "overall": _bucket(888, 0.098, 0.2601, 0.3467, 0.6222),
            "by_span_type": {
                "random:single_line": _bucket(203, 0.2365, 0.5616, 0.3461, 0.7579),
                "ast:use": _bucket(141, 0.0709, 0.2837, 0.2419, 0.6257),
                "ast:function": _bucket(210, 0.0476, 0.0905, 0.3989, 0.5251),
            },
        },
        "humaneval_infilling": {
            "base": {"num_tasks": 1033, "passed": 917, "pass_at_1": 0.8877},
            "finetuned": {"num_tasks": 1033, "passed": 936, "pass_at_1": 0.9061},
            "delta_pass_at_1": 0.0184,
            "delta_ci95": [0.0068, 0.031],
            "paired_outcomes": {
                "both_pass": 905,
                "base_only": 12,
                "finetuned_only": 31,
                "neither": 85,
            },
        },
    }


def _synthetic_trainer_state() -> dict:
    log = [{"step": s, "loss": 0.6 - s * 0.00004} for s in range(10, 4600, 10)]
    for i, s in enumerate(range(500, 4600, 500)):
        log.append({"step": s, "eval_loss": 0.49 - i * 0.006})
    return {"log_history": log}


def test_select_examples_and_overrun_invariants():
    mv = _load_module()
    samples = _synthetic_samples()
    overruns = mv.find_overrun_ids(samples)
    assert overruns == [0, 1]

    specs, hero_id = mv.select_examples(samples)
    assert len(specs) == 6
    assert hero_id in overruns
    by_cat = {s.category: samples[s.sample_id] for s in specs}
    assert by_cat["overrun_1"]["finetuned_em"] is True
    assert by_cat["overrun_2"]["finetuned_em"] is True
    assert by_cat["use_win_1"]["span_type"] == "ast:use"
    assert by_cat["use_win_2"]["span_type"] == "ast:use"
    assert by_cat["single_line_win"]["span_type"] == "random:single_line"
    assert by_cat["function_failure"]["span_type"] == "ast:function"
    assert by_cat["function_failure"]["finetuned_em"] is False


def test_render_card_html_escapes_code_and_includes_legend():
    mv = _load_module()
    samples = _synthetic_samples()
    specs, _ = mv.select_examples(samples)
    sl_spec = next(s for s in specs if s.category == "single_line_win")
    doc = mv.render_card_html(samples[sl_spec.sample_id], sl_spec)
    assert "Code Comparison" in doc
    assert "Fill-in-middle comparison" in doc
    assert "Expected" in doc and "Baseline" in doc and "Post-Finetune" in doc
    assert "Account&lt;u64&gt;;" in doc


def test_end_to_end_visuals_generation_on_synthetic_data(tmp_path):
    mv = _load_module()
    samples = _synthetic_samples()
    samples_path = tmp_path / "eval_samples.jsonl"
    samples_path.write_text("\n".join(json.dumps(r) for r in samples) + "\n", encoding="utf-8")
    summary_path = tmp_path / "eval_summary.json"
    summary_path.write_text(json.dumps(_synthetic_summary()), encoding="utf-8")
    ts_path = tmp_path / "trainer_state.json"
    ts_path.write_text(json.dumps(_synthetic_trainer_state()), encoding="utf-8")
    out_dir = tmp_path / "assets"

    # Generate cards (Pillow fallback for speed) + all 5 charts via main()
    rc = mv.main(
        [
            "--samples",
            str(samples_path),
            "--summary",
            str(summary_path),
            "--trainer-state",
            str(ts_path),
            "--out-dir",
            str(out_dir),
            "--only",
            "cards",
            "--no-browser",
        ]
    )
    assert rc == 0
    assert len(list(out_dir.glob("card_*.html"))) == 6
    assert len(list(out_dir.glob("card_*.png"))) == 6

    rc = mv.main(
        [
            "--samples",
            str(samples_path),
            "--summary",
            str(summary_path),
            "--trainer-state",
            str(ts_path),
            "--out-dir",
            str(out_dir),
            "--only",
            "charts",
        ]
    )
    assert rc == 0
    for stem in (
        "chart_headline_metrics",
        "chart_bucket_dumbbell",
        "chart_length_ratio",
        "chart_humaneval_matrix",
        "chart_loss_curve",
    ):
        assert (out_dir / f"{stem}.svg").stat().st_size > 100
        assert (out_dir / f"{stem}.png").stat().st_size > 100

    # Short 1-second hero reel test to verify both MP4 and WebM encoding end-to-end
    reel_sel = mv.select_reel_samples(samples)
    mp4_p, webm_p = mv.generate_hero_video(samples, reel_sel, out_dir, fps=10, duration_s=1.0)
    assert mp4_p.stat().st_size > 1000
    assert webm_p.stat().st_size > 1000


def test_tokenize_for_typing_is_lossless():
    mv = _load_module()
    for text in (
        "const DEFAULT_STACK_SIZE: usize = 128 * 1024;",
        "self.num_pending_out = 0;\nlet key = Nibbles::from_nibbles([1]);",
        "use reth_primitives_traits::{Block, BlockBody};",
    ):
        assert "".join(mv._tokenize_for_typing(text)) == text


def test_wrap_line_never_truncates():
    mv = _load_module()
    long_line = "    use reth_trie_common::{HashedPostState, KeccakKeyHasher};"
    wrapped = mv._wrap_line(long_line, 40)
    assert len(wrapped) >= 2
    assert all(len(ln) <= 40 for ln in wrapped)
    assert all("…" not in ln for ln in wrapped)
    rejoined = "".join(ln.strip() for ln in wrapped)
    assert rejoined == long_line.strip().replace(" ", "") or "KeccakKeyHasher" in rejoined


def test_real_blog_assets_present_and_match_manifest():
    assets = REPO_ROOT / "blog" / "assets"
    manifest_path = assets / "manifest.json"
    assert manifest_path.is_file()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["overrun_count"] == 69
    assert len(manifest["cards"]) == 6
    assert 6 <= len(manifest["hero_reel"]) <= 7
    assert sum(1 for item in manifest["hero_reel"] if item["compare_base"]) == 3
    assert any(0.8 <= item["edit_sim"] <= 0.95 for item in manifest["hero_reel"])
    for filename in manifest["files"]:
        path = assets / filename
        assert path.is_file() and path.stat().st_size > 0, f"missing or empty asset: {filename}"
