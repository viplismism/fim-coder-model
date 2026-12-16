import hashlib
import json
from pathlib import Path

import pytest

from fim_coder.config import HarnessConfig
from fim_coder.evaluation import gguf_eval
from fim_coder.evaluation.inference import resolve_adapter_path

pytest.importorskip("transformers")

QWEN = {"begin": "<|fim_prefix|>", "hole": "<|fim_suffix|>", "end": "<|fim_middle|>"}
HELD_OUT = [
    ("pkg/a.py", "ast:function", "def f0(x):\n", "    return x + 0\n", "\n"),
    ("pkg/b.py", "random:single_line", "y = ", "f1(2)", "\nprint(y)\n"),
    ("pkg/c.py", "ast:function", "def f2(x):\n", "    return x + 2\n", ""),
]


def make_cfg(tmp_path: Path, model_dir: Path, n_rows: int = 3) -> HarnessConfig:
    cfg = HarnessConfig.model_validate(
        {
            "repo": {"name": "toy", "local_path": str(tmp_path), "language": "python"},
            "model": {
                "name": str(model_dir),
                "fim_style": "qwen",
                "fim_tokens": QWEN,
                "max_length": 128,
            },
            "datagen": {"output_dir": str(tmp_path / "data")},
            "quantization": {"load_in_4bit": True, "compute_dtype": "bfloat16"},
            "training": {"runs_dir": str(tmp_path / "runs")},
            "evaluation": {
                "output_dir": str(tmp_path / "results"),
                "max_new_tokens": 16,
                "batch_size": 4,
            },
        }
    )
    test = Path(cfg.datagen.output_dir) / "toy" / "test.jsonl"
    test.parent.mkdir(parents=True, exist_ok=True)
    test.write_text(
        "".join(
            json.dumps(
                {"path": p, "span_type": t, "prefix": a, "middle": m, "suffix": b, "text": ""}
            )
            + "\n"
            for p, t, a, m, b in HELD_OUT[:n_rows]
        ),
        encoding="utf-8",
    )
    return cfg


@pytest.fixture
def tok(tiny_model_dir):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(tiny_model_dir)


@pytest.fixture
def prompts(tmp_path, tiny_model_dir):
    cfg = make_cfg(tmp_path, tiny_model_dir)
    out = tmp_path / "prompts.jsonl"
    assert gguf_eval.prepare(cfg, out) == 3
    return cfg, gguf_eval.read_jsonl(out)


# --- prepare / reference config ----------------------------------------------------------------


def test_prepare_matches_eval_prompts(prompts, tok):
    from fim_coder.evaluation import _format_eval_prompt

    cfg, rows = prompts
    assert [r["index"] for r in rows] == [0, 1, 2]
    for r, (path, span, prefix, middle, suffix) in zip(rows, HELD_OUT, strict=True):
        assert (r["path"], r["span_type"], r["ground_truth"]) == (path, span, middle)
        assert r["prompt"] == _format_eval_prompt(prefix, suffix, tok, cfg)
        assert r["prompt"].startswith(QWEN["begin"]) and r["prompt"].endswith(QWEN["end"])
        assert r["hf_ids"] == tok(r["prompt"]).input_ids


def test_reference_config_scores_merged_model_without_adapter(tmp_path, tiny_model_dir):
    cfg = make_cfg(tmp_path, tiny_model_dir)
    (tmp_path / "runs/toy/r1/adapter").mkdir(parents=True)  # would be picked up by default
    assert resolve_adapter_path(cfg) is not None

    raw = gguf_eval.reference_config(cfg, tmp_path / "merged", tmp_path / "ref")
    ref = HarnessConfig.model_validate(raw)
    assert ref.model.name == str((tmp_path / "merged").resolve())
    assert ref.quantization.load_in_4bit is False
    assert ref.quantization.compute_dtype == "bfloat16"
    assert ref.evaluation.run_humaneval_infilling is False
    assert ref.evaluation.max_samples is None
    assert ref.evaluation.output_dir == str(tmp_path / "ref")
    assert resolve_adapter_path(ref) is None


# --- llama-server passes (fake server) --------------------------------------------------------


def test_tokcheck_reports_mismatches(prompts, monkeypatch):
    _, rows = prompts
    calls = []

    def fake_post(url, payload, timeout=900.0):
        calls.append((url, payload))
        row = next(r for r in rows if r["prompt"] == payload["content"])
        ids = list(row["hf_ids"])
        if row["index"] == 1:
            ids[2] += 1
        return {"tokens": ids}

    monkeypatch.setattr(gguf_eval, "_post", fake_post)
    res = gguf_eval.tokcheck(rows, "http://srv")
    assert res["prompts"] == 3 and res["identical"] == 2
    assert res["mismatches"] == [
        {
            "index": 1,
            "first_diff": 2,
            "llama_len": len(rows[1]["hf_ids"]),
            "hf_len": len(rows[1]["hf_ids"]),
        }
    ]
    assert all(u == "http://srv/tokenize" for u, _ in calls)
    assert all(p["add_special"] and p["parse_special"] for _, p in calls)


def test_generate_is_resumable(prompts, monkeypatch, tmp_path):
    _, rows = prompts
    seen = []

    def fake_post(url, payload, timeout=900.0):
        seen.append(payload)
        idx = next(r["index"] for r in rows if r["prompt"] == payload["prompt"])
        return {
            "tokens": [100 + idx, 7],
            "content": "x",
            "stop_type": "eos",
            "tokens_evaluated": 12,
            "tokens_predicted": 2,
        }

    monkeypatch.setattr(gguf_eval, "_post", fake_post)
    out = tmp_path / "preds.jsonl"
    out.write_text(
        json.dumps({"index": 0, "tokens": [1], "stop_type": "eos"}) + "\n" + '{"index": 1, "tok',
        encoding="utf-8",
    )  # killed mid-write

    assert (
        gguf_eval.generate(
            rows, "http://srv", out, workers=2, max_new_tokens=32, log=lambda m: None
        )
        == 2
    )
    recs = gguf_eval.read_jsonl(out)
    assert sorted(r["index"] for r in recs) == [0, 1, 2]
    assert {r["index"]: r["tokens"] for r in recs}[2] == [102, 7]
    assert len(seen) == 2
    assert all(
        p["temperature"] == 0.0
        and p["n_predict"] == 32
        and p["return_tokens"]
        and p["cache_prompt"] is False
        for p in seen
    )
    # nothing left to do on a rerun
    assert gguf_eval.generate(rows, "http://srv", out, log=lambda m: None) == 0
    assert len(seen) == 2


# --- scoring ------------------------------------------------------------------------------------


def test_gguf_predictions_cut_at_eos_and_sentinels(prompts, tok, tmp_path):
    cfg, _ = prompts
    eos = tok.eos_token_id
    preds = tmp_path / "preds.jsonl"
    recs = [
        {
            "index": 0,
            "tokens": tok("    return x + 0\n", add_special_tokens=False).input_ids + [eos, 5],
        },
        {
            "index": 1,
            "tokens": tok("f1(2)", add_special_tokens=False).input_ids
            + [tok.convert_tokens_to_ids(QWEN["begin"])]
            + tok("junk", add_special_tokens=False).input_ids,
        },
        {"index": 2, "tokens": tok("    return x - 2\n", add_special_tokens=False).input_ids},
    ]
    preds.write_text("".join(json.dumps(r) + "\n" for r in recs), encoding="utf-8")
    out = gguf_eval.load_predictions(cfg, "gguf", preds)
    assert out == {0: "    return x + 0\n", 1: "f1(2)", 2: "    return x - 2\n"}


def test_score_with_reference(prompts):
    _, rows = prompts
    preds = {0: "    return x + 0\n", 1: "f1(2)", 2: "    return x - 2\n"}
    ref = {0: "    return x + 0\n", 1: "f1(3)", 2: "    return x - 2\n"}
    res = gguf_eval.score(rows, preds, "q8_0", ref=ref, ref_name="merged-bf16")
    assert res["format"] == "q8_0" and res["num_samples"] == 3
    assert res["metrics"]["overall"]["base"]["exact_match"] == pytest.approx(2 / 3, abs=1e-4)
    assert set(res["metrics"]) == {"overall", "by_group", "by_span_type", "ci"}
    vs = res["vs_reference"]
    assert vs["reference"] == "merged-bf16" and vs["identical_predictions"] == 2
    assert vs["delta"]["exact_match"] == pytest.approx(1 / 3, abs=1e-4)
    assert len(vs["delta_ci95"]["exact_match"]) == 2
    assert gguf_eval.score(rows, preds, "x", limit=2)["num_samples"] == 2


def test_hf_predictions_pick_field(tmp_path, prompts):
    cfg, _ = prompts
    path = tmp_path / "eval_samples.jsonl"
    path.write_text(
        json.dumps({"base_prediction": "b", "finetuned_prediction": "f"}) + "\n", encoding="utf-8"
    )
    assert gguf_eval.load_predictions(cfg, "hf", path) == {0: "b"}
    assert gguf_eval.load_predictions(cfg, "hf", path, "finetuned") == {0: "f"}


# --- summarize ----------------------------------------------------------------------------------


def _summary_inputs(tmp_path, rows, tok, fim_type=3):
    work = tmp_path / "work"
    work.mkdir()
    ref = {
        "format": "merged-bf16",
        "num_samples": 3,
        "metrics": {"overall": {}},
        "vs_reference": {"reference": "adapter"},
    }
    (work / "score-merged-bf16.json").write_text(json.dumps(ref), encoding="utf-8")
    ggufs = []
    for fmt, stops in (("q8_0", ["eos", "limit", "eos"]), ("q4_k_m", ["limit", "eos", "eos"])):
        (work / f"score-{fmt}.json").write_text(
            json.dumps(
                {
                    "format": fmt,
                    "num_samples": 3,
                    "metrics": {"overall": {"fmt": fmt}},
                    "vs_reference": {"reference": "merged-bf16"},
                }
            ),
            encoding="utf-8",
        )
        (work / f"preds-{fmt}.jsonl").write_text(
            "".join(json.dumps({"index": i, "stop_type": s}) + "\n" for i, s in enumerate(stops)),
            encoding="utf-8",
        )
        (work / f"tokcheck-{fmt}.json").write_text(
            json.dumps({"prompts": 3, "identical": 3}), encoding="utf-8"
        )
        path = tmp_path / f"toy-{fmt}.gguf"
        path.write_bytes(f"GGUF-{fmt}".encode())
        ggufs.append((fmt, path, f"Toy-{fmt.upper()}.gguf"))
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    (adapter / "adapter_model.safetensors").write_bytes(b"weights")
    ref_eval = tmp_path / "eval_summary.json"
    ref_eval.write_text(
        json.dumps(
            {"metrics": {"overall": {"finetuned": {"exact_match": 0.26, "edit_similarity": 0.62}}}}
        ),
        encoding="utf-8",
    )
    fim = {
        text: {"id": tok.convert_tokens_to_ids(text), "type": fim_type} for text in QWEN.values()
    }

    def fake_reader(path, llama_cpp_dir, fim_texts):
        assert fim_texts == list(QWEN.values())
        return {
            "fim": fim,
            "add_bos_token": True,
            "bos_token_id": 1,
            "eos_token_id": 0,
            "pre_tokenizer": "default",
        }

    return work, ggufs, adapter, ref_eval, fake_reader


def _summarize(cfg, work, ggufs, adapter, ref_eval, reader, tmp_path):
    return gguf_eval.summarize(
        cfg,
        work,
        ggufs,
        adapter=adapter,
        adapter_step=4500,
        adapter_hf_repo="org/adapter",
        hf_repo="org/gguf",
        llama_cpp_dir=tmp_path,
        llama_cpp_build="cpu",
        reference_eval=ref_eval,
        server_slots=4,
        server_ctx=1024,
        read_tokenizer=reader,
    )


def test_summarize(prompts, tok, tmp_path):
    cfg, rows = prompts
    work, ggufs, adapter, ref_eval, reader = _summary_inputs(tmp_path, rows, tok)
    s = _summarize(cfg, work, ggufs, adapter, ref_eval, reader, tmp_path)

    assert list(s) == [
        "repo",
        "base_model",
        "adapter",
        "merge",
        "llama_cpp",
        "hf_repo",
        "eval",
        "tokenizer_checks",
        "reference_adapter_eval",
        "formats",
    ]
    assert s["adapter"] == {
        "path": str(adapter),
        "step": 4500,
        "hf_repo": "org/adapter",
        "adapter_model_sha256": hashlib.sha256(b"weights").hexdigest(),
    }
    assert s["llama_cpp"]["commit"] is None  # tmp_path is not a git checkout
    assert s["eval"]["num_samples"] == 3 and s["eval"]["full_held_out"] is True
    assert s["eval"]["dataset"].endswith("toy/test.jsonl (full held-out set)")
    assert "budgeted to max_length - max_new_tokens = 112 tokens" in s["eval"]["prompting"]
    assert "4 parallel slots, 256 ctx/slot" in s["eval"]["engines"]["gguf"]
    assert "batch 4" in s["eval"]["engines"]["merged-bf16"]
    tc = s["tokenizer_checks"]
    assert tc["fim_tokens"] == {t: tok.convert_tokens_to_ids(t) for t in QWEN.values()}
    assert tc["fim_tokens_present_as_control_tokens_with_hf_ids"] is True
    assert tc["llama_cpp_tokenization_identical_to_hf"] == {"q8_0": "3/3", "q4_k_m": "3/3"}
    assert s["reference_adapter_eval"]["source"].endswith(
        "eval_summary.json (adapter on 4-bit base)"
    )
    assert list(s["formats"]) == ["merged-bf16", "q8_0", "q4_k_m"]
    q8 = s["formats"]["q8_0"]
    assert q8["file"] == "Toy-Q8_0.gguf"
    assert q8["size_bytes"] == len(b"GGUF-q8_0")
    assert q8["sha256"] == hashlib.sha256(b"GGUF-q8_0").hexdigest()
    assert q8["stop_types"] == {"eos": 2, "limit": 1}
    assert list(s["formats"]["q4_k_m"]["stop_types"]) == ["limit", "eos"]  # first-seen order
    assert s["formats"]["merged-bf16"]["file"] is None


def test_summarize_flags_non_control_fim_tokens(prompts, tok, tmp_path):
    cfg, rows = prompts
    work, ggufs, adapter, ref_eval, reader = _summary_inputs(tmp_path, rows, tok, fim_type=1)
    s = _summarize(cfg, work, ggufs, adapter, ref_eval, reader, tmp_path)
    assert s["tokenizer_checks"]["fim_tokens_present_as_control_tokens_with_hf_ids"] is False


def test_summarize_rejects_inconsistent_ggufs(prompts, tok, tmp_path):
    cfg, rows = prompts
    work, ggufs, adapter, ref_eval, reader = _summary_inputs(tmp_path, rows, tok)

    def reader_with_drift(path, llama_cpp_dir, fim_texts):
        info = reader(path, llama_cpp_dir, fim_texts)
        return info | ({"add_bos_token": False} if "q4" in Path(path).name else {})

    with pytest.raises(ValueError, match="q4_k_m"):
        _summarize(cfg, work, ggufs, adapter, ref_eval, reader_with_drift, tmp_path)


def test_parse_gguf_spec():
    assert gguf_eval._parse_gguf("q8_0=out/m.gguf:Up.gguf") == (
        "q8_0",
        Path("out/m.gguf"),
        "Up.gguf",
    )
    assert gguf_eval._parse_gguf("q8_0=out/m.gguf") == ("q8_0", Path("out/m.gguf"), "m.gguf")
