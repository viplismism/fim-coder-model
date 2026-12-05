import json
from pathlib import Path

import pytest
from test_evaluation import HE_TASKS, HELD_OUT, QWEN, FakeTokenizer, make_cfg, write_held_out

from fim_coder import evaluation
from fim_coder.config import HarnessConfig
from fim_coder.evaluation.cache import (
    CACHE_VERSION,
    PhaseCache,
    adapter_fingerprint,
    generation_fingerprint,
    prompt_key,
)
from fim_coder.evaluation.inference import build_fim_prompt

FP = {"version": CACHE_VERSION, "model": "m", "phase": "heldout.base"}


# --- PhaseCache ---------------------------------------------------------------------------


def test_roundtrip_and_persistence(tmp_path):
    path = tmp_path / "cache" / "heldout.base.jsonl"
    cache = PhaseCache(path, FP)
    assert cache.missing(["a", "b", "a"]) == ["a", "b"]
    cache.add(["a"], ["    let x = 1;\n"])
    assert "a" in cache and cache.get("a") == "    let x = 1;\n"

    reopened = PhaseCache(path, FP)
    assert reopened.get("a") == "    let x = 1;\n"  # whitespace preserved exactly
    assert reopened.missing(["a", "b"]) == ["b"]
    reopened.add(["b"], ["y"])

    lines = path.read_text(encoding="utf-8").splitlines()
    assert json.loads(lines[0]) == {"fingerprint": FP}
    assert len(lines) == 3  # header written once across both sessions
    assert json.loads(lines[1]) == {"key": prompt_key("a"), "prediction": "    let x = 1;\n"}


def test_fingerprint_change_discards_phase(tmp_path):
    path = tmp_path / "heldout.base.jsonl"
    PhaseCache(path, FP).add(["a", "b"], ["1", "2"])

    changed = FP | {"max_new_tokens": 128}
    cache = PhaseCache(path, changed)
    assert cache.discarded == 2 and cache.entries == {} and not path.exists()
    cache.add(["a"], ["3"])
    assert PhaseCache(path, changed).get("a") == "3"


def test_partial_trailing_line_is_truncated(tmp_path):
    path = tmp_path / "heldout.base.jsonl"
    PhaseCache(path, FP).add(["a"], ["1"])
    with path.open("a", encoding="utf-8") as fh:
        fh.write('{"key": "abc", "predic')  # process killed mid-write

    cache = PhaseCache(path, FP)
    assert cache.entries == {prompt_key("a"): "1"}
    assert path.read_text(encoding="utf-8").endswith("\n")
    cache.add(["b"], ["2"])
    assert PhaseCache(path, FP).missing(["a", "b"]) == []


def test_corrupt_header_discards(tmp_path):
    path = tmp_path / "heldout.base.jsonl"
    path.write_text('not json\n{"key": "k", "prediction": "p"}\n', encoding="utf-8")
    cache = PhaseCache(path, FP)
    assert cache.entries == {} and cache.discarded == 1 and not path.exists()


def test_memory_only_cache_writes_nothing(tmp_path):
    cache = PhaseCache(None, FP)
    cache.add(["a"], ["1"])
    assert cache.get("a") == "1"
    assert list(tmp_path.iterdir()) == []


def test_add_rejects_mismatched_lengths(tmp_path):
    with pytest.raises(ValueError):
        PhaseCache(tmp_path / "c.jsonl", FP).add(["a", "b"], ["1"])


def test_adapter_fingerprint_tracks_weights(tmp_path):
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    (adapter / "adapter_config.json").write_text("{}", encoding="utf-8")
    (adapter / "adapter_model.safetensors").write_bytes(b"weights-1")
    first = adapter_fingerprint(adapter)
    assert set(first["files"]) == {"adapter_config.json", "adapter_model.safetensors"}
    (adapter / "adapter_model.safetensors").write_bytes(b"weights-2")
    assert adapter_fingerprint(adapter) != first


def test_generation_fingerprint_ignores_batch_size(tmp_path):
    base = generation_fingerprint(make_cfg(tmp_path))
    assert generation_fingerprint(make_cfg(tmp_path, batch_size=32)) == base
    assert generation_fingerprint(make_cfg(tmp_path, max_new_tokens=64)) != base


# --- resumable run() -------------------------------------------------------------------------


class SimulatedKill(Exception):
    pass


@pytest.fixture
def stack(monkeypatch):
    """Fake model stack that counts loads/attaches/generate calls and can 'die' on call N."""
    answers = {build_fim_prompt(r[2], r[4], QWEN): r[3] for r in HELD_OUT}
    answers |= {
        build_fim_prompt(t["prompt"], t["suffix"], QWEN): t["canonical_solution"] for t in HE_TASKS
    }
    state = {"calls": [], "loads": 0, "attaches": 0, "die_on_call": None}

    def fake_generate(model, tokenizer, prompts, *, batch_size, max_new_tokens, tokens):
        state["calls"].append((model, len(prompts)))
        if state["die_on_call"] == len(state["calls"]):
            raise SimulatedKill(f"killed during generate call {len(state['calls'])}")
        if model == "finetuned-model":
            return [answers[p] for p in prompts]
        return ["    pass\n" for _ in prompts]

    def fake_load(cfg):
        state["loads"] += 1
        return "base-model"

    def fake_attach(model, path):
        state["attaches"] += 1
        assert model == "base-model"
        return "finetuned-model"

    monkeypatch.setattr(evaluation, "load_tokenizer", lambda model_cfg: FakeTokenizer())
    monkeypatch.setattr(evaluation, "load_eval_model", fake_load)
    monkeypatch.setattr(evaluation, "attach_adapter", fake_attach)
    monkeypatch.setattr(evaluation, "generate_completions", fake_generate)

    def reset(**kw):
        state.update(calls=[], loads=0, attaches=0, die_on_call=None, **kw)

    state["reset"] = reset
    return state


def setup_run(root: Path, **evaluation_overrides) -> HarnessConfig:
    """5 held-out samples and 2 HumanEval tasks, batch_size 2, with a trained adapter."""
    root.mkdir(parents=True, exist_ok=True)
    he_path = root / "he.jsonl"
    he_path.write_text("".join(json.dumps(t) + "\n" for t in HE_TASKS), encoding="utf-8")
    cfg = make_cfg(
        root, batch_size=2, humaneval_infilling_path=str(he_path), **evaluation_overrides
    )
    write_held_out(cfg)
    adapter = root / "runs/toy/20260101-000000/adapter"
    adapter.mkdir(parents=True)
    (adapter / "adapter_config.json").write_text("{}", encoding="utf-8")
    (adapter / "adapter_model.safetensors").write_bytes(b"weights")
    return cfg


def cache_lines(cfg: HarnessConfig, phase: str) -> int:
    path = Path(cfg.evaluation.output_dir) / "toy" / "cache" / f"{phase}.jsonl"
    return len(path.read_text(encoding="utf-8").splitlines()) - 1 if path.exists() else 0


def outputs(cfg: HarnessConfig) -> dict:
    out = Path(cfg.evaluation.output_dir) / "toy"
    summary = json.loads((out / "eval_summary.json").read_text(encoding="utf-8"))
    return {
        "samples": (out / "eval_samples.jsonl").read_bytes(),
        "humaneval_rows": (out / "humaneval_infilling_results.jsonl").read_bytes(),
        "metrics": summary["metrics"],
        "humaneval": summary["humaneval_infilling"],
        "cache": summary["prediction_cache"],
    }


# Generate calls for an uninterrupted run (batch_size 2):
#   heldout.base 2+2+1, humaneval.base 2, heldout.finetuned 2+2+1, humaneval.finetuned 2
FULL_CALLS = [("base-model", n) for n in (2, 2, 1, 2)] + [
    ("finetuned-model", n) for n in (2, 2, 1, 2)
]


def test_uninterrupted_run_records_cache_stats(tmp_path, stack):
    cfg = setup_run(tmp_path)
    evaluation.run(cfg)
    assert stack["calls"] == FULL_CALLS
    cache = outputs(cfg)["cache"]
    assert cache["enabled"] is True and cache["dir"].endswith("results/toy/cache")
    assert cache["phases"]["heldout.base"] == {"prompts": 5, "reused": 0, "generated": 5}
    assert cache["phases"]["humaneval.finetuned"] == {"prompts": 2, "reused": 0, "generated": 2}


def test_resume_after_kill_between_phases(tmp_path, stack):
    cfg = setup_run(tmp_path / "resumed")
    stack["die_on_call"] = 5  # first fine-tuned held-out batch
    with pytest.raises(SimulatedKill):
        evaluation.run(cfg)
    assert not (Path(cfg.evaluation.output_dir) / "toy" / "eval_summary.json").exists()
    assert cache_lines(cfg, "heldout.base") == 5
    assert cache_lines(cfg, "humaneval.base") == 2
    assert cache_lines(cfg, "heldout.finetuned") == 0

    stack["reset"]()
    evaluation.run(cfg)
    assert stack["calls"] == FULL_CALLS[4:]  # only the fine-tuned phases are generated
    assert (stack["loads"], stack["attaches"]) == (1, 1)
    phases = outputs(cfg)["cache"]["phases"]
    assert phases["heldout.base"] == {"prompts": 5, "reused": 5, "generated": 0}
    assert phases["humaneval.base"] == {"prompts": 2, "reused": 2, "generated": 0}
    assert phases["heldout.finetuned"] == {"prompts": 5, "reused": 0, "generated": 5}

    # The resumed result is identical to a run that was never interrupted.
    clean = setup_run(tmp_path / "clean")
    stack["reset"]()
    evaluation.run(clean)
    resumed, fresh = outputs(cfg), outputs(clean)
    for key in ("samples", "humaneval_rows", "metrics", "humaneval"):
        assert resumed[key] == fresh[key], key


def test_resume_after_kill_mid_phase(tmp_path, stack):
    cfg = setup_run(tmp_path)
    stack["die_on_call"] = 2  # second batch of the base held-out phase
    with pytest.raises(SimulatedKill):
        evaluation.run(cfg)
    assert cache_lines(cfg, "heldout.base") == 2  # first batch survived the kill

    stack["reset"]()
    evaluation.run(cfg)
    assert stack["calls"][:2] == [("base-model", 2), ("base-model", 1)]  # remaining 3 only
    assert stack["calls"][2:] == FULL_CALLS[3:]
    phases = outputs(cfg)["cache"]["phases"]
    assert phases["heldout.base"] == {"prompts": 5, "reused": 2, "generated": 3}


def test_fully_cached_rerun_never_loads_the_model(tmp_path, stack):
    cfg = setup_run(tmp_path)
    evaluation.run(cfg)
    first = outputs(cfg)

    stack["reset"]()
    evaluation.run(cfg)
    assert stack["calls"] == [] and stack["loads"] == 0 and stack["attaches"] == 0
    second = outputs(cfg)
    for key in ("samples", "humaneval_rows", "metrics", "humaneval"):
        assert first[key] == second[key], key
    assert all(p["generated"] == 0 for p in second["cache"]["phases"].values())


def test_changed_adapter_regenerates_only_finetuned_phases(tmp_path, stack):
    cfg = setup_run(tmp_path)
    evaluation.run(cfg)
    adapter = Path(cfg.training.runs_dir) / "toy/20260101-000000/adapter"
    (adapter / "adapter_model.safetensors").write_bytes(b"retrained-weights")

    stack["reset"]()
    evaluation.run(cfg)
    assert stack["calls"] == FULL_CALLS[4:]
    phases = outputs(cfg)["cache"]["phases"]
    assert phases["heldout.base"]["reused"] == 5
    assert phases["heldout.finetuned"] == {
        "prompts": 5,
        "reused": 0,
        "generated": 5,
        "discarded_stale": 5,
    }


def test_changed_generation_settings_regenerate_everything(tmp_path, stack):
    cfg = setup_run(tmp_path)
    evaluation.run(cfg)

    stack["reset"]()
    evaluation.run(
        cfg.model_copy(
            update={"evaluation": cfg.evaluation.model_copy(update={"max_new_tokens": 64})}
        )
    )
    assert stack["calls"] == FULL_CALLS
    phases = outputs(cfg)["cache"]["phases"]
    assert all(p["discarded_stale"] == p["prompts"] for p in phases.values())


def test_cache_disabled(tmp_path, stack):
    cfg = setup_run(tmp_path, cache_predictions=False)
    evaluation.run(cfg)
    out = Path(cfg.evaluation.output_dir) / "toy"
    assert not (out / "cache").exists()
    assert outputs(cfg)["cache"] == {
        "enabled": False,
        "dir": None,
        "phases": {
            "heldout.base": {"prompts": 5, "reused": 0, "generated": 5},
            "humaneval.base": {"prompts": 2, "reused": 0, "generated": 2},
            "heldout.finetuned": {"prompts": 5, "reused": 0, "generated": 5},
            "humaneval.finetuned": {"prompts": 2, "reused": 0, "generated": 2},
        },
    }
    stack["reset"]()
    evaluation.run(cfg)
    assert stack["calls"] == FULL_CALLS  # nothing reused
