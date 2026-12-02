import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import ClassVar

import pytest
import yaml

from fim_coder.config import HarnessConfig, LoraConfig, QuantizationConfig

torch = pytest.importorskip("torch")
pytest.importorskip("trl")

from fim_coder import training
from fim_coder.training.data import load_datasets
from fim_coder.training.qlora import (
    build_bnb_config,
    build_lora_config,
    build_sft_config,
    resolve_dtype,
)

QWEN_TOKENS = {"begin": "<|fim_prefix|>", "hole": "<|fim_suffix|>", "end": "<|fim_middle|>"}


def make_cfg(tmp_path: Path, model_name="some/model", **training_overrides) -> HarnessConfig:
    training_cfg = {"runs_dir": str(tmp_path / "runs"), "bf16": False, **training_overrides}
    return HarnessConfig.model_validate(
        {
            "repo": {"name": "toy", "local_path": str(tmp_path), "language": "python"},
            "model": {"name": model_name, "fim_style": "qwen", "fim_tokens": QWEN_TOKENS},
            "datagen": {"output_dir": str(tmp_path / "data")},
            "training": training_cfg,
        }
    )


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def fim_rows(n: int) -> list[dict]:
    rows = []
    for i in range(n):
        prefix, middle, suffix = f"def f{i}(x):\n    ", f"return x + {i}\n", "\n"
        rows.append(
            {
                "path": f"pkg/m{i}.py",
                "span_type": "ast:function" if i % 2 else "random:single_line",
                "prefix": prefix,
                "suffix": suffix,
                "middle": middle,
                "text": "<|fim_prefix|>"
                + prefix
                + "<|fim_suffix|>"
                + suffix
                + "<|fim_middle|>"
                + middle,
            }
        )
    return rows


def write_dataset(cfg: HarnessConfig, n_train=8, n_val=4, n_test=0) -> None:
    data_dir = Path(cfg.datagen.output_dir) / cfg.repo.name
    write_jsonl(data_dir / "train.jsonl", fim_rows(n_train))
    if n_val:
        write_jsonl(data_dir / "val.jsonl", fim_rows(n_val))
    if n_test:
        write_jsonl(data_dir / "test.jsonl", fim_rows(n_test))


# --- builders -----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "dtype"),
    [("bfloat16", "bfloat16"), ("float16", "float16"), ("float32", "float32")],
)
def test_resolve_dtype(name, dtype):
    assert resolve_dtype(name) is getattr(torch, dtype)


def test_resolve_dtype_rejects_unknown():
    with pytest.raises(ValueError, match="int8"):
        resolve_dtype("int8")


def test_bnb_config_disabled_returns_none():
    assert build_bnb_config(QuantizationConfig(load_in_4bit=False)) is None


def test_bnb_config_4bit():
    cfg = QuantizationConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        compute_dtype="float16",
    )
    bnb = build_bnb_config(cfg)
    assert bnb.load_in_4bit is True
    assert bnb.bnb_4bit_quant_type == "nf4"
    assert bnb.bnb_4bit_use_double_quant is True
    assert bnb.bnb_4bit_compute_dtype is torch.float16


def test_lora_config_mapping():
    lora = build_lora_config(
        LoraConfig(r=64, alpha=128, dropout=0.1, bias="none", target_modules=["q_proj", "v_proj"])
    )
    assert lora.r == 64
    assert lora.lora_alpha == 128
    assert lora.lora_dropout == 0.1
    assert lora.bias == "none"
    assert set(lora.target_modules) == {"q_proj", "v_proj"}
    assert str(lora.task_type.value if hasattr(lora.task_type, "value") else lora.task_type) == (
        "CAUSAL_LM"
    )


def test_sft_config_with_eval_and_wandb(tmp_path):
    cfg = make_cfg(tmp_path, wandb_enabled=True, eval_steps=50, save_steps=100)
    sft = build_sft_config(cfg, tmp_path / "out", has_eval=True)
    assert sft.output_dir == str(tmp_path / "out")
    assert str(sft.eval_strategy.value) == "steps"
    assert sft.eval_steps == 50
    assert sft.load_best_model_at_end is True
    assert sft.metric_for_best_model == "eval_loss"
    assert sft.report_to == ["wandb"]
    assert sft.push_to_hub is False
    assert sft.max_length == cfg.model.max_length == 4096
    assert sft.completion_only_loss is True
    assert sft.gradient_checkpointing_kwargs == {"use_reentrant": False}
    assert sft.save_total_limit == 3


def test_sft_config_without_eval_or_wandb(tmp_path):
    cfg = make_cfg(tmp_path, learning_rate=2e-5, gradient_accumulation_steps=8, weight_decay=0.001)
    sft = build_sft_config(cfg, tmp_path / "out", has_eval=False)
    assert str(sft.eval_strategy.value) == "no"
    assert sft.load_best_model_at_end is False
    assert sft.report_to == []
    assert sft.push_to_hub is False
    assert sft.learning_rate == 2e-5
    assert sft.gradient_accumulation_steps == 8
    assert sft.weight_decay == 0.001


# --- dataset loading ------------------------------------------------------------------


def test_missing_train_jsonl_hints_datagen(tmp_path):
    with pytest.raises(FileNotFoundError, match="fim-coder datagen"):
        load_datasets(make_cfg(tmp_path))


def test_empty_train_jsonl_rejected(tmp_path):
    cfg = make_cfg(tmp_path)
    path = Path(cfg.datagen.output_dir) / "toy" / "train.jsonl"
    path.parent.mkdir(parents=True)
    path.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="empty"):
        load_datasets(cfg)


def test_missing_fim_columns_rejected(tmp_path):
    cfg = make_cfg(tmp_path)
    write_jsonl(Path(cfg.datagen.output_dir) / "toy" / "train.jsonl", [{"prefix": "a"}])
    with pytest.raises(ValueError, match="missing required FIM column"):
        load_datasets(cfg)


def test_loads_train_and_optional_val_ignoring_test(tmp_path):
    cfg = make_cfg(tmp_path)
    write_dataset(cfg, n_train=5, n_val=0, n_test=4)
    train, eval_ds = load_datasets(cfg)
    assert len(train) == 5 and {"prefix", "suffix", "middle"} <= set(train.column_names)
    assert eval_ds is None  # test.jsonl must never be loaded for training eval

    write_dataset(cfg, n_train=5, n_val=3, n_test=4)
    _, eval_ds = load_datasets(cfg)
    assert len(eval_ds) == 3


# --- run() with mocked model / tokenizer / trainer ------------------------------------


class FakeTokenizer:
    eos_token = "<eos>"

    def __init__(self):
        self.saved_to = None
        specials = [*QWEN_TOKENS.values(), self.eos_token]
        self._tok2id = {t: 1000 + i for i, t in enumerate(specials)}
        self._id2tok = {v: k for k, v in self._tok2id.items()}

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        ids = []
        i = 0
        while i < len(text):
            matched = next((s for s in self._tok2id if text.startswith(s, i)), None)
            if matched is not None:
                ids.append(self._tok2id[matched])
                i += len(matched)
            else:
                ids.append(ord(text[i]))
                i += 1
        return ids

    def decode(self, ids, **kwargs) -> str:
        return "".join(self._id2tok.get(i, chr(i)) for i in ids)

    def save_pretrained(self, path):
        self.saved_to = path


class FakeTrainer:
    instances: ClassVar[list] = []

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.saved_to = None
        self.evaluated = False
        FakeTrainer.instances.append(self)

    def train(self):
        return SimpleNamespace(training_loss=1.25, global_step=7)

    def evaluate(self):
        self.evaluated = True
        return {"eval_loss": 0.75}

    def save_model(self, path):
        self.saved_to = path


@pytest.fixture
def mocked(monkeypatch):
    calls = []
    tokenizer = FakeTokenizer()
    model = object()

    def fake_load_tokenizer(model_cfg):
        calls.append("tokenizer")
        return tokenizer

    def fake_load_model(cfg):
        calls.append("model")
        return model

    FakeTrainer.instances = []
    monkeypatch.setattr(training, "load_tokenizer", fake_load_tokenizer)
    monkeypatch.setattr(training, "load_model", fake_load_model)
    monkeypatch.setattr("trl.SFTTrainer", FakeTrainer)
    return SimpleNamespace(calls=calls, tokenizer=tokenizer, model=model)


def test_run_writes_snapshot_adapter_and_metrics(tmp_path, mocked):
    cfg = make_cfg(tmp_path)
    write_dataset(cfg, n_train=6, n_val=2)

    run_dir = training.run(cfg)

    assert run_dir.parent == tmp_path / "runs" / "toy"
    assert mocked.calls == ["tokenizer", "model"]  # whitespace guard before model load

    snapshot = yaml.safe_load((run_dir / "config_snapshot.yaml").read_text(encoding="utf-8"))
    assert snapshot == cfg.model_dump(mode="json")

    trainer = FakeTrainer.instances[0]
    assert trainer.kwargs["model"] is mocked.model
    assert trainer.kwargs["processing_class"] is mocked.tokenizer
    assert len(trainer.kwargs["train_dataset"]) == 6
    assert len(trainer.kwargs["eval_dataset"]) == 2
    assert set(trainer.kwargs["train_dataset"].column_names) == {"prompt", "completion"}
    assert trainer.kwargs["train_dataset"][0]["completion"].endswith("<eos>")
    assert trainer.kwargs["peft_config"].r == cfg.lora.r
    assert trainer.kwargs["args"].push_to_hub is False
    assert trainer.kwargs["args"].completion_only_loss is True
    assert trainer.evaluated
    assert trainer.saved_to == str(run_dir / "adapter")
    assert mocked.tokenizer.saved_to == str(run_dir / "adapter")

    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["repo"] == "toy"
    assert metrics["model"] == "some/model"
    assert metrics["run_dir"] == str(run_dir)
    assert metrics["train_samples"] == 6
    assert metrics["train_dropped"] == 0
    assert metrics["mean_supervised_tokens"] > 0
    assert metrics["eval_samples"] == 2
    assert metrics["train_loss"] == 1.25
    assert metrics["eval_loss"] == 0.75
    assert metrics["global_step"] == 7
    assert metrics["elapsed_seconds"] >= 0


def test_run_without_eval_skips_evaluate(tmp_path, mocked):
    cfg = make_cfg(tmp_path)
    write_dataset(cfg, n_train=4, n_val=0)
    run_dir = training.run(cfg)
    trainer = FakeTrainer.instances[0]
    assert trainer.kwargs["eval_dataset"] is None
    assert not trainer.evaluated
    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    assert "eval_loss" not in metrics and metrics["eval_samples"] == 0


def test_run_sets_wandb_project(tmp_path, mocked, monkeypatch):
    monkeypatch.delenv("WANDB_PROJECT", raising=False)
    cfg = make_cfg(tmp_path, wandb_enabled=True, wandb_project="fim-test")
    write_dataset(cfg)
    training.run(cfg)
    assert os.environ["WANDB_PROJECT"] == "fim-test"


def test_run_dirs_do_not_collide(tmp_path, mocked):
    cfg = make_cfg(tmp_path)
    write_dataset(cfg)
    assert training.run(cfg) != training.run(cfg)


# --- real tiny-model smoke test (CPU, offline) ----------------------------------------


def test_tiny_model_cpu_smoke(tmp_path, tiny_model_dir, cpu_env):
    """Real SFTTrainer + PEFT run on a 2-layer random model, forced onto CPU."""
    model_dir = tiny_model_dir

    cfg = make_cfg(
        tmp_path,
        model_name=str(model_dir),
        num_epochs=1,
        per_device_batch_size=2,
        gradient_accumulation_steps=1,
        learning_rate=1e-3,
        warmup_steps=0,
        optim="adamw_torch",
        gradient_checkpointing=False,
        save_steps=2,
        eval_steps=2,
        logging_steps=1,
    )
    raw = cfg.model_dump(mode="json")
    raw["model"]["max_length"] = 128
    raw["quantization"].update(load_in_4bit=False, compute_dtype="float32")
    raw["lora"].update(r=4, alpha=8, target_modules=["q_proj", "v_proj"])
    config_path = tmp_path / "tiny.yaml"
    config_path.write_text(yaml.safe_dump(raw, allow_unicode=True), encoding="utf-8")
    write_dataset(HarnessConfig.model_validate(raw), n_train=8, n_val=4)

    proc = subprocess.run(
        [sys.executable, "-m", "fim_coder.cli", "train", "--config", str(config_path)],
        cwd=tmp_path,
        env=cpu_env,
        check=False,
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr

    (run_dir,) = (tmp_path / "runs" / "toy").iterdir()
    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["global_step"] == 4
    assert metrics["train_samples"] == 8 and metrics["eval_samples"] == 4
    assert metrics["train_loss"] > 0 and metrics["eval_loss"] > 0
    adapter = run_dir / "adapter"
    assert (adapter / "adapter_config.json").is_file()
    assert (adapter / "adapter_model.safetensors").is_file()
    assert (adapter / "tokenizer.json").is_file()


def test_completion_only_loss_masks_prompt_and_supervises_middle_plus_eos(tmp_path, tiny_model_dir):
    """End-to-end check that SFTTrainer masks prompt tokens to -100 and keeps middle+EOS."""
    from transformers import AutoModelForCausalLM
    from trl import SFTTrainer

    from fim_coder.tokenizer import load_tokenizer
    from fim_coder.training.data import prepare_fim_datasets

    cfg = make_cfg(tmp_path, model_name=str(tiny_model_dir), gradient_checkpointing=False)
    cfg = cfg.model_copy(update={"model": cfg.model.model_copy(update={"max_length": 128})})
    write_dataset(cfg, n_train=4, n_val=2)

    tokenizer = load_tokenizer(cfg.model)
    raw_train, raw_val = load_datasets(cfg)
    train_ds, val_ds, stats = prepare_fim_datasets(raw_train, raw_val, tokenizer, cfg)
    assert stats["train"].kept == 4 and stats["train"].dropped == 0

    model = AutoModelForCausalLM.from_pretrained(tiny_model_dir)
    trainer = SFTTrainer(
        model=model,
        args=build_sft_config(cfg, tmp_path / "out", has_eval=True),
        train_dataset=train_ds,
        eval_dataset=val_ds,
        processing_class=tokenizer,
    )
    batch = trainer.data_collator([trainer.train_dataset[0]])
    input_ids = batch["input_ids"][0].tolist()
    labels = batch["labels"][0].tolist()
    prompt_ids = tokenizer.encode(train_ds[0]["prompt"], add_special_tokens=True)

    assert labels[: len(prompt_ids)] == [-100] * len(prompt_ids)
    assert labels[len(prompt_ids) :] == input_ids[len(prompt_ids) :]
    assert labels[-1] == tokenizer.eos_token_id

