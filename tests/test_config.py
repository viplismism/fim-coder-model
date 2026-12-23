from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from fim_coder.config import HarnessConfig, load_config

REPO_ROOT = Path(__file__).resolve().parent.parent
RETH_CONFIG = REPO_ROOT / "configs" / "reth.yaml"


def _base_raw() -> dict:
    return yaml.safe_load(RETH_CONFIG.read_text(encoding="utf-8"))


def test_loads_reth_config():
    cfg = load_config(RETH_CONFIG)
    assert cfg.repo.name == "reth"
    assert cfg.repo.url == "https://github.com/paradigmxyz/reth"
    assert cfg.repo.commit == "92ee83ff5e09b379e323542f4c4d7d0d5737eeae"
    assert cfg.repo.language == "rust"
    assert cfg.model.name == "deepseek-ai/deepseek-coder-6.7b-base"
    assert cfg.model.fim_style == "deepseek"
    assert cfg.model.fim_tokens.begin == "<｜fim▁begin｜>"
    assert cfg.model.fim_tokens.hole == "<｜fim▁hole｜>"
    assert cfg.model.fim_tokens.end == "<｜fim▁end｜>"
    assert cfg.datagen.ast_ratio == 0.5
    assert cfg.datagen.random_ratio == 0.5
    assert cfg.datagen.train_split == 0.98
    assert cfg.datagen.val_split == pytest.approx(0.024)
    assert cfg.training.learning_rate == pytest.approx(5e-5)
    assert cfg.evaluation.max_samples is None
    assert cfg.evaluation.run_humaneval_infilling is True


def test_rejects_ratios_not_summing_to_one():
    raw = _base_raw()
    raw["datagen"]["ast_ratio"] = 0.7
    raw["datagen"]["random_ratio"] = 0.7
    with pytest.raises(ValidationError):
        HarnessConfig.model_validate(raw)


def test_rejects_ratio_out_of_range():
    raw = _base_raw()
    raw["datagen"]["ast_ratio"] = 1.5
    raw["datagen"]["random_ratio"] = -0.5
    with pytest.raises(ValidationError):
        HarnessConfig.model_validate(raw)


@pytest.mark.parametrize("split", [0.0, 1.0])
def test_rejects_bad_train_split(split):
    raw = _base_raw()
    raw["datagen"]["train_split"] = split
    with pytest.raises(ValidationError):
        HarnessConfig.model_validate(raw)


@pytest.mark.parametrize("val_split", [-0.1, 0.98, 1.0])
def test_rejects_bad_val_split(val_split):
    raw = _base_raw()
    raw["datagen"]["val_split"] = val_split
    with pytest.raises(ValidationError):
        HarnessConfig.model_validate(raw)


def test_rejects_short_commit_sha():
    raw = _base_raw()
    raw["repo"]["commit"] = "92ee83ff"
    with pytest.raises(ValidationError):
        HarnessConfig.model_validate(raw)


def test_rejects_missing_url_and_local_path():
    raw = _base_raw()
    del raw["repo"]["url"]
    with pytest.raises(ValidationError):
        HarnessConfig.model_validate(raw)


def test_rejects_unsupported_language():
    raw = _base_raw()
    raw["repo"]["language"] = "cobol"
    with pytest.raises(ValidationError):
        HarnessConfig.model_validate(raw)


def test_rejects_unsupported_fim_style():
    raw = _base_raw()
    raw["model"]["fim_style"] = "starcoder"
    with pytest.raises(ValidationError):
        HarnessConfig.model_validate(raw)


def test_rejects_unknown_keys():
    raw = _base_raw()
    raw["datagen"]["ast_ration"] = 0.5
    with pytest.raises(ValidationError):
        HarnessConfig.model_validate(raw)


def test_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "nope.yaml")


def test_loads_synthetic_python_repo_config(tmp_path):
    path = tmp_path / "py.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "repo": {
                    "name": "toyproject",
                    "local_path": "/tmp/toyproject",
                    "language": "python",
                },
                "model": {
                    "name": "Qwen/Qwen2.5-Coder-1.5B",
                    "fim_style": "qwen",
                    "fim_tokens": {
                        "begin": "<|fim_prefix|>",
                        "hole": "<|fim_suffix|>",
                        "end": "<|fim_middle|>",
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    cfg = load_config(path)
    assert cfg.repo.name == "toyproject"
    assert cfg.repo.language == "python"
    assert cfg.repo.url is None
    assert cfg.model.fim_style == "qwen"
    assert "reth" not in cfg.model_dump_json().lower()


def test_export_quantization_accepts_one_or_many():
    raw = _base_raw()
    assert HarnessConfig.model_validate(raw).export.quantization == ["q4_k_m", "q8_0"]
    raw["export"]["quantization"] = "q5_k_m"
    assert HarnessConfig.model_validate(raw).export.quantization == ["q5_k_m"]
    del raw["export"]["quantization"]
    assert HarnessConfig.model_validate(raw).export.quantization == ["q4_k_m"]


@pytest.mark.parametrize("bad", [[], ["q4_k_m", "q4_k_m"], ["q3_k_s"], "f16"])
def test_export_quantization_rejects_bad_values(bad):
    raw = _base_raw()
    raw["export"]["quantization"] = bad
    with pytest.raises(ValidationError):
        HarnessConfig.model_validate(raw)
