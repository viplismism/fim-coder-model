"""Typed, validated configuration schema for the FIM harness.

Every pipeline stage consumes a :class:`HarnessConfig`; nothing in this module
assumes a particular target repository.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class _Section(BaseModel):
    """Base for all config sections: reject unknown keys so typos fail loudly."""

    model_config = ConfigDict(extra="forbid")


class RepoConfig(_Section):
    name: str
    url: str | None = None
    local_path: str | None = None
    language: Literal["rust", "python"]
    branch: str | None = None
    # Optional full commit SHA. When set, datagen checks out this revision after clone.
    commit: str | None = None
    exclude_globs: list[str] = Field(default_factory=list)

    @field_validator("commit")
    @classmethod
    def _commit_sha(cls, value: str | None) -> str | None:
        if value is None:
            return None
        sha = value.strip().lower()
        if len(sha) != 40 or any(c not in "0123456789abcdef" for c in sha):
            raise ValueError("repo.commit must be a 40-character git SHA")
        return sha

    @model_validator(mode="after")
    def _require_source(self) -> RepoConfig:
        if not self.url and not self.local_path:
            raise ValueError("repo requires at least one of 'url' or 'local_path'")
        return self


class DatagenConfig(_Section):
    ast_ratio: float = 0.5
    random_ratio: float = 0.5
    train_split: float = 0.98
    val_split: float = 0.0
    chunk_sizes: list[int] = Field(default_factory=lambda: [8000, 16000])
    min_span: int = 10
    max_span_ratio: int = 10
    seed: int = 42
    output_dir: str = "data"

    @model_validator(mode="after")
    def _check_ratios(self) -> DatagenConfig:
        if not 0.0 <= self.ast_ratio <= 1.0:
            raise ValueError("ast_ratio must be within [0.0, 1.0]")
        if not 0.0 <= self.random_ratio <= 1.0:
            raise ValueError("random_ratio must be within [0.0, 1.0]")
        if abs((self.ast_ratio + self.random_ratio) - 1.0) >= 1e-6:
            raise ValueError("ast_ratio + random_ratio must equal 1.0")
        if not 0.0 < self.train_split < 1.0:
            raise ValueError("train_split must be strictly between 0.0 and 1.0")
        if not 0.0 <= self.val_split < self.train_split:
            raise ValueError("val_split must be within [0.0, train_split)")
        return self


class FIMTokensConfig(_Section):
    begin: str
    hole: str
    end: str


class ModelConfig(_Section):
    name: str
    fim_style: Literal["deepseek", "qwen"]
    fim_tokens: FIMTokensConfig
    max_length: int = 4096


class LoraConfig(_Section):
    r: int = 16
    alpha: int = 32
    dropout: float = 0.05
    bias: str = "none"
    target_modules: list[str] = Field(
        default_factory=lambda: [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ]
    )


class QuantizationConfig(_Section):
    load_in_4bit: bool = True
    bnb_4bit_quant_type: str = "nf4"
    bnb_4bit_use_double_quant: bool = True
    compute_dtype: Literal["bfloat16", "float16", "float32"] = "bfloat16"


class TrainingConfig(_Section):
    num_epochs: int = 1
    per_device_batch_size: int = 1
    gradient_accumulation_steps: int = 16
    learning_rate: float = 2e-4
    warmup_steps: int = 100
    lr_scheduler_type: str = "cosine"
    weight_decay: float = 0.0
    max_grad_norm: float = 1.0
    optim: str = "paged_adamw_8bit"
    bf16: bool = True
    gradient_checkpointing: bool = True
    seed: int = 42
    save_steps: int = 500
    eval_steps: int = 500
    logging_steps: int = 10
    runs_dir: str = "runs"
    wandb_project: str | None = None
    wandb_enabled: bool = False


class EvaluationConfig(_Section):
    # None means "evaluate on the full held-out set".
    max_samples: int | None = None
    batch_size: int = 8
    max_new_tokens: int = 256
    run_humaneval_infilling: bool = True
    # Local HumanEval-Infilling JSONL; None downloads the single-line set from the Hub.
    humaneval_infilling_path: str | None = None
    # Append predictions to <output_dir>/<repo>/cache/ after every batch and reuse them,
    # so an interrupted eval resumes. Delete the cache dir (or set false) to regenerate.
    cache_predictions: bool = True
    output_dir: str = "results"


GGUFQuant = Literal["q4_k_m", "q5_k_m", "q8_0"]


class ExportConfig(_Section):
    # One quantization or a list; all are produced from a single f16 GGUF conversion.
    # The first entry is the primary one (plain `Modelfile`).
    quantization: list[GGUFQuant] = Field(default_factory=lambda: ["q4_k_m"])
    ollama_model_name: str = "fim-coder"
    output_dir: str = "exports"

    @field_validator("quantization", mode="before")
    @classmethod
    def _one_or_many(cls, value: object) -> object:
        return [value] if isinstance(value, str) else value

    @model_validator(mode="after")
    def _check_quantization(self) -> ExportConfig:
        if not self.quantization:
            raise ValueError("export.quantization must name at least one quantization")
        if len(set(self.quantization)) != len(self.quantization):
            raise ValueError("export.quantization contains duplicates")
        return self


class ServingConfig(_Section):
    host: str = "127.0.0.1"
    port: int = 8000
    adapter_path: str | None = None


class ReportingConfig(_Section):
    output_path: str = "results/report.html"


class HarnessConfig(_Section):
    repo: RepoConfig
    model: ModelConfig
    datagen: DatagenConfig = Field(default_factory=DatagenConfig)
    lora: LoraConfig = Field(default_factory=LoraConfig)
    quantization: QuantizationConfig = Field(default_factory=QuantizationConfig)
    training: TrainingConfig = Field(default_factory=TrainingConfig)
    evaluation: EvaluationConfig = Field(default_factory=EvaluationConfig)
    export: ExportConfig = Field(default_factory=ExportConfig)
    serving: ServingConfig = Field(default_factory=ServingConfig)
    reporting: ReportingConfig = Field(default_factory=ReportingConfig)


def load_config(path: str | Path) -> HarnessConfig:
    """Load and validate a YAML config file.

    Raises:
        FileNotFoundError: if ``path`` does not exist.
        TypeError: if the file is not a YAML mapping.
        pydantic.ValidationError: if the contents fail schema validation.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"config file not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    if not isinstance(raw, dict):
        raise TypeError(f"config file must contain a YAML mapping: {path}")
    return HarnessConfig.model_validate(raw)
