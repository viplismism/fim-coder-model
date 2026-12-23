import json
from pathlib import Path

import pytest

from fim_coder import evaluation
from fim_coder.config import FIMTokensConfig, HarnessConfig
from fim_coder.evaluation.humaneval_infilling import (
    HumanEvalUnavailableError,
    evaluate_humaneval_infilling,
    execute_infilling_test,
    load_humaneval_infilling_tasks,
)
from fim_coder.evaluation.inference import (
    build_fim_prompt,
    clean_completion,
    generate_completions,
    resolve_adapter_path,
)
from fim_coder.evaluation.metrics import (
    aggregate_scores,
    edit_similarity,
    exact_match,
    exact_match_stripped,
    exact_match_transitions,
    file_clustered_bootstrap_ci,
    levenshtein,
    paired_bootstrap_ci,
    wilson_interval,
)

DEEPSEEK = FIMTokensConfig(begin="<｜fim▁begin｜>", hole="<｜fim▁hole｜>", end="<｜fim▁end｜>")
QWEN = FIMTokensConfig(begin="<|fim_prefix|>", hole="<|fim_suffix|>", end="<|fim_middle|>")

HE_TASKS = [
    {
        "task_id": "T/0",
        "prompt": "def add(a, b):\n",
        "suffix": "",
        "canonical_solution": "    return a + b\n",
        "test": "def check(candidate):\n    assert candidate(2, 3) == 5\n",
        "entry_point": "add",
    },
    {
        "task_id": "T/1",
        "prompt": "def is_even(n):\n    r = n % 2\n",
        "suffix": "\n\ndef unused():\n    pass\n",
        "canonical_solution": "    return r == 0\n",
        "test": "def check(candidate):\n    assert candidate(4)\n    assert not candidate(3)\n",
        "entry_point": "is_even",
    },
]


# --- metrics --------------------------------------------------------------------------


def test_exact_match_variants():
    assert exact_match("x = 1\n", "x = 1\n")
    assert not exact_match("x = 1", "x = 1\n")
    assert exact_match_stripped("  x = 1\n", "x = 1")
    assert not exact_match_stripped("x = 2", "x = 1")


@pytest.mark.parametrize(
    ("a", "b", "dist"),
    [("", "", 0), ("abc", "", 3), ("kitten", "sitting", 3), ("flaw", "lawn", 2), ("ab", "ab", 0)],
)
def test_levenshtein(a, b, dist):
    assert levenshtein(a, b) == dist == levenshtein(b, a)


def test_edit_similarity():
    assert edit_similarity("", "") == 1.0
    assert edit_similarity("abc", "abc") == 1.0
    assert edit_similarity("abc", "") == 0.0
    assert edit_similarity("kitten", "sitting") == pytest.approx(1 - 3 / 7)
    # whitespace-only difference: not an exact match, but nearly identical
    assert edit_similarity("    return x\n", "  return x\n") == pytest.approx(1 - 2 / 13)
    assert 0.0 <= edit_similarity("a" * 50, "b" * 7) <= 1.0


def _row(span_type, base, ft=None):
    row = {"span_type": span_type, "base_em": base[0], "base_em_stripped": base[1]}
    row["base_edit_sim"] = base[2]
    if ft is not None:
        row |= {"finetuned_em": ft[0], "finetuned_em_stripped": ft[1], "finetuned_edit_sim": ft[2]}
    return row


def test_aggregate_scores_buckets_and_delta():
    rows = [
        _row("ast:function", (False, False, 0.5), (True, True, 1.0)),
        _row("ast:struct", (True, True, 1.0), (True, True, 1.0)),
        _row("random:single_line", (False, True, 0.8), (False, False, 0.6)),
        _row("random:multi_line", (False, False, 0.2), (True, True, 1.0)),
    ]
    agg = aggregate_scores(rows)
    assert agg["models"] == ["base", "finetuned"]
    overall = agg["overall"]
    assert overall["count"] == 4
    assert overall["base"] == {
        "exact_match": 0.25,
        "exact_match_stripped": 0.5,
        "edit_similarity": 0.625,
    }
    assert overall["finetuned"]["exact_match"] == 0.75
    assert overall["delta"]["exact_match"] == 0.5
    assert overall["delta"]["edit_similarity"] == pytest.approx(0.275)

    assert agg["by_group"]["ast"]["count"] == 2
    assert agg["by_group"]["ast"]["delta"]["edit_similarity"] == 0.25
    assert agg["by_group"]["random"]["base"]["exact_match_stripped"] == 0.5
    assert list(agg["by_span_type"]) == [
        "ast:function",
        "ast:struct",
        "random:multi_line",
        "random:single_line",
    ]
    assert agg["by_span_type"]["random:single_line"]["delta"]["edit_similarity"] == -0.2


def test_aggregate_scores_base_only_and_empty_group():
    rows = [_row("ast:function", (True, True, 1.0)), {**_row("ast:impl", (False, False, 0.0))}]
    for r in rows:
        r |= {"finetuned_em": None, "finetuned_em_stripped": None, "finetuned_edit_sim": None}
    agg = aggregate_scores(rows)
    assert agg["models"] == ["base"]
    assert "finetuned" not in agg["overall"] and "delta" not in agg["overall"]
    assert agg["overall"]["base"]["exact_match"] == 0.5
    empty = dict.fromkeys(["exact_match", "exact_match_stripped", "edit_similarity"])
    assert agg["by_group"]["random"] == {"count": 0, "base": empty, "ci95": {"base": empty}}
    assert "delta" not in agg["overall"]["ci95"]
    assert aggregate_scores(rows, ci=False)["by_group"]["random"] == {"count": 0, "base": empty}


def test_wilson_interval():
    assert wilson_interval(0, 0) is None
    assert wilson_interval(50, 100) == pytest.approx([0.4038, 0.5962], abs=1e-4)
    assert wilson_interval(0, 20) == pytest.approx([0.0, 0.1611], abs=1e-4)
    assert wilson_interval(20, 20) == pytest.approx([0.8389, 1.0], abs=1e-4)
    lo, hi = wilson_interval(650, 1033)
    assert lo < 650 / 1033 < hi


def test_file_clustered_bootstrap_and_transitions():
    rows = []
    for file_i, path in enumerate(("a.rs", "b.rs", "c.rs")):
        for j in range(4):
            base_hit = file_i == 0 and j == 0
            ft_hit = not (file_i == 2 and j == 3)
            row = _row(
                "ast:function" if j % 2 == 0 else "random:single_line",
                (base_hit, base_hit, 0.2),
                (ft_hit, ft_hit, 0.8),
            )
            row["path"] = path
            rows.append(row)
    clustered = file_clustered_bootstrap_ci(rows, n_boot=200, seed=0)
    assert clustered["unit"] == "file"
    assert clustered["n_files"] == 3
    assert clustered["n_resamples"] == 200
    assert clustered == file_clustered_bootstrap_ci(rows, n_boot=200, seed=0)
    lo, hi = clustered["overall"]["exact_match"]["ci95"]
    assert lo <= clustered["overall"]["exact_match"]["delta"] <= hi
    assert clustered["by_group"]["ast"]["files"] == 3
    transitions = exact_match_transitions(rows)
    assert transitions["overall"]["miss_to_hit"] + transitions["overall"]["hit_to_miss"] + transitions[
        "overall"
    ]["both_hit"] + transitions["overall"]["both_miss"] == 12
    assert transitions["overall"]["net"] == (
        transitions["overall"]["miss_to_hit"] - transitions["overall"]["hit_to_miss"]
    )


def test_paired_bootstrap_ci():
    base = [0.0] * 60 + [1.0] * 40
    ft = [1.0] * 70 + [0.0] * 30
    diff = [b - a for a, b in zip(base, ft)]
    ci = paired_bootstrap_ci({"base": base, "ft": ft, "diff": diff})
    assert ci == paired_bootstrap_ci({"base": base, "ft": ft, "diff": diff})  # deterministic
    assert ci["base"][0] < 0.4 < ci["base"][1]
    assert ci["ft"][0] < 0.7 < ci["ft"][1]
    assert ci["diff"][0] < 0.3 < ci["diff"][1]
    assert paired_bootstrap_ci({"x": [1.0]}) == {"x": None}
    with pytest.raises(ValueError):
        paired_bootstrap_ci({"a": [1.0, 2.0], "b": [1.0]})


def test_aggregate_scores_cis_cover_means_and_deltas():
    rows = []
    for i in range(200):
        base_em = i % 4 == 0
        ft_em = i % 4 != 3
        rows.append(
            _row(
                "ast:function" if i % 2 else "random:single_line",
                (base_em, base_em, 0.5 + 0.5 * base_em),
                (ft_em, ft_em, 0.5 + 0.5 * ft_em),
            )
        )
    agg = aggregate_scores(rows)
    assert agg["ci"] == {
        "level": 0.95,
        "method": "paired percentile bootstrap over held-out samples",
        "n_boot": 2000,
        "seed": 0,
    }
    for bucket in [agg["overall"], *agg["by_group"].values(), *agg["by_span_type"].values()]:
        for key in ("base", "finetuned", "delta"):
            for name, (lo, hi) in bucket["ci95"][key].items():
                assert lo <= bucket[key][name] <= hi, (key, name)
    lo, hi = agg["overall"]["ci95"]["delta"]["exact_match"]
    assert lo > 0  # a clear improvement excludes zero


# --- prompting / cleaning --------------------------------------------------------------


@pytest.mark.parametrize("tokens", [DEEPSEEK, QWEN], ids=["deepseek", "qwen"])
def test_build_fim_prompt(tokens):
    prompt = build_fim_prompt("def f():\n", "\n", tokens)
    assert prompt == f"{tokens.begin}def f():\n{tokens.hole}\n{tokens.end}"


def test_clean_completion_keeps_indentation_and_stops():
    assert clean_completion("    return x\n", QWEN) == "    return x\n"
    assert clean_completion("    return x\n<eos>junk", QWEN, "<eos>") == "    return x\n"
    assert clean_completion("  a<|fim_suffix|>b<eos>", QWEN, "<eos>") == "  a"
    assert clean_completion("x<|fim_middle|>y<|fim_prefix|>", QWEN) == "x"
    assert clean_completion("<eos>", QWEN, "<eos>") == ""
    assert clean_completion("ok", QWEN, None) == "ok"


# --- generation with a fake tensor model --------------------------------------------------


class _Encoded(dict):
    def to(self, device):
        return self


class FakeTokenizer:
    eos_token, eos_token_id = "<eos>", 0
    pad_token, pad_token_id = "<eos>", 0

    def __init__(self):
        self.padding_side = "right"
        self.sides_seen = []
        self.decode_kwargs = []

    def __call__(self, batch, return_tensors, padding):
        import torch

        self.sides_seen.append(self.padding_side)
        ids = [[ord(c) for c in text] for text in batch]
        width = max(map(len, ids))
        padded = [[self.pad_token_id] * (width - len(r)) + r for r in ids]  # left padding
        return _Encoded(input_ids=torch.tensor(padded), attention_mask=torch.ones(len(ids), width))

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        return [ord(c) for c in text]

    def decode(self, ids, **kwargs):
        self.decode_kwargs.append(kwargs)
        return "".join(chr(i) for i in ids)


class FakeModel:
    device = "cpu"

    def __init__(self, continuations):
        self.continuations = continuations
        self.calls = []

    def generate(self, input_ids, attention_mask, **kwargs):
        import torch

        self.calls.append(kwargs)
        rows = []
        for row in input_ids.tolist():
            prompt = "".join(chr(i) for i in row if i)
            new = [ord(c) for c in self.continuations[prompt]]
            rows.append(row + new)
        width = max(map(len, rows))
        return torch.tensor([r + [0] * (width - len(r)) for r in rows])


def test_generate_completions_decodes_only_new_tokens():
    pytest.importorskip("torch")
    tok = FakeTokenizer()
    prompts = [build_fim_prompt("def f():\n", "", QWEN), build_fim_prompt("x = (", ")", QWEN)]
    model = FakeModel({prompts[0]: "    return 1\n", prompts[1]: "1 + 2<|fim_prefix|>junk"})

    out = generate_completions(model, tok, prompts, batch_size=1, max_new_tokens=16, tokens=QWEN)

    assert out == ["    return 1\n", "1 + 2"]
    assert tok.sides_seen == ["left", "left"]
    assert tok.padding_side == "right"  # restored
    assert all(
        kw == {"skip_special_tokens": False, "clean_up_tokenization_spaces": False}
        for kw in tok.decode_kwargs
    )
    assert all(c["do_sample"] is False and c["max_new_tokens"] == 16 for c in model.calls)


def test_generate_completions_restores_padding_side_on_error():
    pytest.importorskip("torch")
    tok = FakeTokenizer()
    with pytest.raises(KeyError):
        generate_completions(FakeModel({}), tok, ["p"], batch_size=4, max_new_tokens=4, tokens=QWEN)
    assert tok.padding_side == "right"


# --- HumanEval-Infilling (real subprocess execution) ----------------------------------------


def test_execute_passing_completion():
    t = HE_TASKS[0]
    assert execute_infilling_test(
        t["prompt"], "    return a + b\n", t["suffix"], t["test"], t["entry_point"]
    )


def test_execute_failing_assertion():
    t = HE_TASKS[0]
    assert not execute_infilling_test(
        t["prompt"], "    return a - b\n", t["suffix"], t["test"], t["entry_point"]
    )


def test_execute_syntax_error():
    t = HE_TASKS[0]
    assert not execute_infilling_test(
        t["prompt"], "    return a +\n", t["suffix"], t["test"], t["entry_point"]
    )


def test_execute_infinite_loop_times_out():
    t = HE_TASKS[0]
    assert not execute_infilling_test(
        t["prompt"],
        "    while True:\n        pass\n",
        t["suffix"],
        t["test"],
        t["entry_point"],
        timeout=1.0,
    )


def test_evaluate_humaneval_pass_at_1():
    seen = []

    def generate(pairs):
        seen.extend(pairs)
        return ["    return a + b\n", "    return r == 1\n"]  # second is wrong

    result = evaluate_humaneval_infilling(HE_TASKS, generate)
    assert seen == [(t["prompt"], t["suffix"]) for t in HE_TASKS]
    assert result["status"] == "ok"
    assert (result["num_tasks"], result["passed"], result["pass_at_1"]) == (2, 1, 0.5)
    assert [r["passed"] for r in result["results"]] == [True, False]


def test_load_tasks_from_local_jsonl(tmp_path):
    path = tmp_path / "he.jsonl"
    path.write_text("".join(json.dumps(t) + "\n" for t in HE_TASKS), encoding="utf-8")
    assert load_humaneval_infilling_tasks(path) == HE_TASKS
    with pytest.raises(HumanEvalUnavailableError, match="not found"):
        load_humaneval_infilling_tasks(tmp_path / "missing.jsonl")
    bad = tmp_path / "bad.jsonl"
    bad.write_text('{"task_id": "x"}\n', encoding="utf-8")
    with pytest.raises(HumanEvalUnavailableError, match="missing fields"):
        load_humaneval_infilling_tasks(bad)


def test_load_tasks_offline_raises_clean_error(monkeypatch):
    import huggingface_hub

    def offline(*args, **kwargs):
        raise OSError("network is unreachable")

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", offline)
    with pytest.raises(HumanEvalUnavailableError, match="network is unreachable"):
        load_humaneval_infilling_tasks()


# --- adapter resolution ----------------------------------------------------------------------


def make_cfg(tmp_path: Path, **evaluation_overrides) -> HarnessConfig:
    return HarnessConfig.model_validate(
        {
            "repo": {"name": "toy", "local_path": str(tmp_path), "language": "python"},
            "model": {"name": "some/model", "fim_style": "qwen", "fim_tokens": QWEN.model_dump()},
            "datagen": {"output_dir": str(tmp_path / "data")},
            "training": {"runs_dir": str(tmp_path / "runs")},
            "evaluation": {"output_dir": str(tmp_path / "results"), **evaluation_overrides},
        }
    )


def test_resolve_adapter_path(tmp_path):
    cfg = make_cfg(tmp_path)
    assert resolve_adapter_path(cfg) is None

    older = tmp_path / "runs/toy/20260101-000000/adapter"
    newer = tmp_path / "runs/toy/20260102-000000/adapter"
    older.mkdir(parents=True)
    newer.mkdir(parents=True)
    import os

    os.utime(older, (1, 1))
    os.utime(newer, (2, 2))
    assert resolve_adapter_path(cfg) == newer

    explicit = cfg.model_copy(
        update={"serving": cfg.serving.model_copy(update={"adapter_path": str(older)})}
    )
    assert resolve_adapter_path(explicit) == older
    missing = cfg.model_copy(
        update={"serving": cfg.serving.model_copy(update={"adapter_path": str(tmp_path / "nope")})}
    )
    with pytest.raises(FileNotFoundError):
        resolve_adapter_path(missing)


# --- end-to-end run() with mocked model -------------------------------------------------------

HELD_OUT = [
    ("pkg/a.py", "ast:function", "def a():\n", "    return 1\n", "\n"),
    ("pkg/b.py", "ast:class", "", "class B:\n    pass\n", "\nx = B()\n"),
    ("pkg/c.py", "random:single_line", "x = ", "compute(1, 2)", "\n"),
    ("pkg/d.py", "random:multi_line", "def d():\n", "    a = 1\n    return a", "\n"),
    ("pkg/e.py", "ast:function", "def e():\n", "    return 'e'\n", ""),
]


def write_held_out(cfg: HarnessConfig, rows=HELD_OUT) -> None:
    path = Path(cfg.datagen.output_dir) / cfg.repo.name / "test.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    for p, t, prefix, middle, suffix in rows:
        lines.append(
            json.dumps(
                {
                    "path": p,
                    "span_type": t,
                    "prefix": prefix,
                    "middle": middle,
                    "suffix": suffix,
                    "text": "unused",
                }
            )
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


@pytest.fixture
def fake_stack(monkeypatch, tmp_path):
    """Base model gets every held-out middle wrong except one; fine-tuned gets all right."""
    answers = {build_fim_prompt(r[2], r[4], QWEN): r[3] for r in HELD_OUT}
    answers |= {
        build_fim_prompt(t["prompt"], t["suffix"], QWEN): t["canonical_solution"] for t in HE_TASKS
    }
    state = {"prompts": [], "adapter": None}

    def fake_generate(model, tokenizer, prompts, *, batch_size, max_new_tokens, tokens):
        state["prompts"].append((model, list(prompts)))
        if model == "finetuned-model":
            return [answers[p] for p in prompts]
        return [answers[p] if i == 0 else "pass" for i, p in enumerate(prompts)]

    def fake_attach(model, path):
        state["adapter"] = path
        assert model == "base-model"
        return "finetuned-model"

    monkeypatch.setattr(evaluation, "load_tokenizer", lambda model_cfg: FakeTokenizer())
    monkeypatch.setattr(evaluation, "load_eval_model", lambda cfg: "base-model")
    monkeypatch.setattr(evaluation, "attach_adapter", fake_attach)
    monkeypatch.setattr(evaluation, "generate_completions", fake_generate)
    return state


def offline_he(monkeypatch):
    def raise_offline(path=None):
        raise HumanEvalUnavailableError("offline: could not download tasks")

    monkeypatch.setattr(evaluation, "load_humaneval_infilling_tasks", raise_offline)


def test_run_full_held_out_base_and_finetuned(tmp_path, fake_stack, monkeypatch):
    he_path = tmp_path / "he.jsonl"
    he_path.write_text("".join(json.dumps(t) + "\n" for t in HE_TASKS), encoding="utf-8")
    cfg = make_cfg(tmp_path, humaneval_infilling_path=str(he_path))
    write_held_out(cfg)
    adapter = tmp_path / "runs/toy/20260101-000000/adapter"
    adapter.mkdir(parents=True)

    summary_path = evaluation.run(cfg)

    assert summary_path == tmp_path / "results/toy/eval_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["repo"] == "toy" and summary["model"] == "some/model"
    assert summary["adapter_path"] == str(adapter)
    assert summary["num_samples"] == 5 and summary["full_held_out"] is True
    m = summary["metrics"]
    assert m["overall"]["base"]["exact_match"] == 0.2
    assert m["overall"]["finetuned"]["exact_match"] == 1.0
    assert m["overall"]["delta"]["exact_match"] == 0.8
    assert set(m["by_group"]) == {"ast", "random"}
    assert "random:multi_line" in m["by_span_type"]

    he = summary["humaneval_infilling"]
    assert he["status"] == "ok"
    assert he["base"]["pass_at_1"] == 0.5  # only the first task gets a real solution
    assert he["finetuned"]["pass_at_1"] == 1.0
    assert he["delta_pass_at_1"] == 0.5
    assert he["base"]["ci95"] == pytest.approx([0.0945, 0.9055], abs=1e-4)  # Wilson, 1/2
    assert he["finetuned"]["ci95"][1] == 1.0
    assert he["paired_outcomes"] == {
        "both_pass": 1,
        "base_only": 0,
        "finetuned_only": 1,
        "neither": 0,
    }
    assert len(he["delta_ci95"]) == 2 and he["delta_ci95"][0] <= 0.5 <= he["delta_ci95"][1]
    assert "Wilson" in he["ci_method"]
    assert m["overall"]["ci95"]["delta"]["exact_match"][0] <= 0.8
    assert "results" not in he["base"]
    assert "pass" not in json.dumps(m)  # string metrics never claim pass@k

    rows = [
        json.loads(line)
        for line in (tmp_path / "results/toy/eval_samples.jsonl").read_text("utf-8").splitlines()
    ]
    assert len(rows) == 5
    assert set(rows[0]) == {
        "path",
        "span_type",
        "prefix",
        "suffix",
        "ground_truth",
        "base_prediction",
        "base_em",
        "base_em_stripped",
        "base_edit_sim",
        "finetuned_prediction",
        "finetuned_em",
        "finetuned_em_stripped",
        "finetuned_edit_sim",
    }
    assert rows[1]["ground_truth"] == "class B:\n    pass\n"
    assert rows[1]["base_prediction"] == "pass" and rows[1]["base_em"] is False
    assert rows[1]["finetuned_em"] is True and rows[1]["finetuned_edit_sim"] == 1.0

    he_rows = (tmp_path / "results/toy/humaneval_infilling_results.jsonl").read_text("utf-8")
    assert len(he_rows.splitlines()) == 4

    # base passes (held-out, HumanEval) all run before the adapter is attached
    models_in_order = [model for model, _ in fake_stack["prompts"]]
    assert models_in_order == ["base-model"] * 2 + ["finetuned-model"] * 2


def test_run_respects_max_samples(tmp_path, fake_stack, monkeypatch):
    offline_he(monkeypatch)
    cfg = make_cfg(tmp_path, max_samples=2)
    write_held_out(cfg)
    summary = json.loads(evaluation.run(cfg).read_text(encoding="utf-8"))
    assert summary["num_samples"] == 2
    assert summary["full_held_out"] is False
    rows = (tmp_path / "results/toy/eval_samples.jsonl").read_text("utf-8").splitlines()
    assert [json.loads(r)["path"] for r in rows] == ["pkg/a.py", "pkg/b.py"]


def test_run_base_only_and_humaneval_skipped_offline(tmp_path, fake_stack, monkeypatch):
    offline_he(monkeypatch)
    cfg = make_cfg(tmp_path)
    write_held_out(cfg)
    summary = json.loads(evaluation.run(cfg).read_text(encoding="utf-8"))
    assert summary["adapter_path"] is None
    assert summary["metrics"]["models"] == ["base"]
    assert summary["humaneval_infilling"] == {
        "status": "skipped",
        "reason": "offline: could not download tasks",
    }
    row = json.loads(
        (tmp_path / "results/toy/eval_samples.jsonl").read_text("utf-8").split("\n")[0]
    )
    assert row["finetuned_prediction"] is None and row["finetuned_em"] is None
    assert fake_stack["adapter"] is None
    assert not (tmp_path / "results/toy/humaneval_infilling_results.jsonl").exists()


def test_run_humaneval_disabled(tmp_path, fake_stack):
    cfg = make_cfg(tmp_path, run_humaneval_infilling=False)
    write_held_out(cfg)
    he = json.loads(evaluation.run(cfg).read_text(encoding="utf-8"))["humaneval_infilling"]
    assert he["status"] == "skipped" and "disabled" in he["reason"]


def test_run_uses_budgeted_fim_prompt_identically_for_base_and_ft(tmp_path, monkeypatch):
    offline_he(monkeypatch)
    cfg = make_cfg(tmp_path, max_new_tokens=10)
    cfg = cfg.model_copy(update={"model": cfg.model.model_copy(update={"max_length": 72})})
    prefix = "0123456789ABCDEFGHIJKLMNOPQRST"
    suffix = "abcdefghij0123456789"
    expected_prompt = f"{QWEN.begin}FGHIJKLMNOPQRST{QWEN.hole}abcde{QWEN.end}"
    write_held_out(cfg, [("pkg/long.py", "ast:function", prefix, "mid", suffix)])
    adapter = tmp_path / "runs/toy/20260101-000000/adapter"
    adapter.mkdir(parents=True)

    seen = []

    def fake_generate(model, tokenizer, prompts, *, batch_size, max_new_tokens, tokens):
        seen.append((model, list(prompts)))
        return ["mid"] * len(prompts)

    monkeypatch.setattr(evaluation, "load_tokenizer", lambda model_cfg: FakeTokenizer())
    monkeypatch.setattr(evaluation, "load_eval_model", lambda cfg: "base-model")
    monkeypatch.setattr(evaluation, "attach_adapter", lambda model, path: "ft-model")
    monkeypatch.setattr(evaluation, "generate_completions", fake_generate)

    evaluation.run(cfg)
    assert seen == [("base-model", [expected_prompt]), ("ft-model", [expected_prompt])]


def test_run_missing_test_jsonl(tmp_path):
    with pytest.raises(FileNotFoundError, match="fim-coder datagen"):
        evaluation.run(make_cfg(tmp_path))


def test_run_empty_test_jsonl(tmp_path):
    cfg = make_cfg(tmp_path)
    path = Path(cfg.datagen.output_dir) / "toy" / "test.jsonl"
    path.parent.mkdir(parents=True)
    path.write_text("\n", encoding="utf-8")
    with pytest.raises(ValueError, match="empty"):
        evaluation.run(cfg)


# --- real tiny-model smoke test (CPU, offline) ---------------------------------------------


def test_tiny_model_eval_cpu_smoke(tmp_path, tiny_model_dir, cpu_env):
    """Real tokenizer guard, generate(), PeftModel adapter and test execution, on CPU."""
    import subprocess
    import sys

    import yaml
    from conftest import build_tiny_adapter

    build_tiny_adapter(tiny_model_dir, tmp_path / "runs/toy/20260101-000000/adapter")
    he_path = tmp_path / "he.jsonl"
    he_path.write_text("".join(json.dumps(t) + "\n" for t in HE_TASKS), encoding="utf-8")

    raw = make_cfg(
        tmp_path,
        max_samples=3,
        batch_size=2,
        max_new_tokens=8,
        humaneval_infilling_path=str(he_path),
    ).model_dump(mode="json")
    raw["model"]["name"] = str(tiny_model_dir)
    raw["model"]["max_length"] = 128
    raw["quantization"].update(load_in_4bit=False, compute_dtype="float32")
    config_path = tmp_path / "tiny.yaml"
    config_path.write_text(yaml.safe_dump(raw, allow_unicode=True), encoding="utf-8")
    write_held_out(HarnessConfig.model_validate(raw))

    proc = subprocess.run(
        [sys.executable, "-m", "fim_coder.cli", "eval", "--config", str(config_path)],
        cwd=tmp_path,
        env=cpu_env,
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr

    summary = json.loads((tmp_path / "results/toy/eval_summary.json").read_text("utf-8"))
    assert summary["num_samples"] == 3 and summary["full_held_out"] is False
    assert summary["metrics"]["models"] == ["base", "finetuned"]
    he = summary["humaneval_infilling"]
    assert he["status"] == "ok" and he["base"]["num_tasks"] == 2
    assert 0.0 <= he["base"]["pass_at_1"] <= 1.0
    rows = [
        json.loads(line)
        for line in (tmp_path / "results/toy/eval_samples.jsonl").read_text("utf-8").splitlines()
    ]
    assert all(isinstance(r["base_prediction"], str) for r in rows)
    assert all(isinstance(r["finetuned_prediction"], str) for r in rows)
    # random weights: the adapter must actually change at least one prediction
    assert any(r["base_prediction"] != r["finetuned_prediction"] for r in rows)


# --- device placement ------------------------------------------------------------------------


@pytest.mark.parametrize(("cuda", "expected"), [(True, {"": 0}), (False, {"": "cpu"})])
def test_eval_model_is_pinned_to_one_device(tmp_path, monkeypatch, cuda, expected):
    torch = pytest.importorskip("torch")
    import transformers

    from fim_coder.evaluation import inference

    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    seen = {}

    class FakeModel:
        def eval(self):
            seen["eval"] = True

    def fake_from_pretrained(name, **kwargs):
        seen.update(kwargs)
        return FakeModel()

    monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_pretrained", fake_from_pretrained)
    cfg = make_cfg(tmp_path)
    cfg = cfg.model_copy(
        update={"quantization": cfg.quantization.model_copy(update={"load_in_4bit": False})}
    )
    inference.load_eval_model(cfg)
    assert seen["device_map"] == expected  # never "auto": no silent disk offload
    assert seen["eval"] is True
