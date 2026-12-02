"""Shared fixtures: a tiny, offline, randomly initialised causal LM for CPU smoke tests."""

import os
from pathlib import Path

import pytest

QWEN_TOKENS = {"begin": "<|fim_prefix|>", "hole": "<|fim_suffix|>", "end": "<|fim_middle|>"}


def _corpus() -> list[str]:
    rows = []
    for i in range(50):
        rows.append(
            f"{QWEN_TOKENS['begin']}def f{i}(x):\n    {QWEN_TOKENS['hole']}\n"
            f"{QWEN_TOKENS['end']}return x + {i}\n"
        )
    return rows


def build_tiny_model(model_dir: Path) -> Path:
    """Byte-level BPE tokenizer + 2-layer Llama with FIM special tokens, saved to ``model_dir``."""
    torch = pytest.importorskip("torch")
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=400,
        special_tokens=["<eos>", *QWEN_TOKENS.values()],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    tok.train_from_iterator(_corpus(), trainer)
    hf_tok = PreTrainedTokenizerFast(
        tokenizer_object=tok,
        eos_token="<eos>",
        additional_special_tokens=list(QWEN_TOKENS.values()),
    )
    hf_tok.save_pretrained(model_dir)

    config = LlamaConfig(
        vocab_size=len(hf_tok),
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        max_position_embeddings=256,
        eos_token_id=hf_tok.eos_token_id,
    )
    torch.manual_seed(0)
    LlamaForCausalLM(config).save_pretrained(model_dir)
    return model_dir


def build_tiny_adapter(model_dir: Path, adapter_dir: Path) -> Path:
    """An untrained LoRA adapter for the tiny model (non-zero B so it changes outputs)."""
    torch = pytest.importorskip("torch")
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(model_dir)
    lora = LoraConfig(task_type="CAUSAL_LM", r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"])
    peft_model = get_peft_model(model, lora)
    torch.manual_seed(1)
    with torch.no_grad():
        for name, param in peft_model.named_parameters():
            if "lora_B" in name:
                param.normal_(0, 0.5)
    peft_model.save_pretrained(adapter_dir)
    return adapter_dir


@pytest.fixture
def tiny_model_dir(tmp_path: Path) -> Path:
    return build_tiny_model(tmp_path / "tiny-model")


@pytest.fixture
def cpu_env() -> dict[str, str]:
    """Environment for subprocesses that must not touch a GPU or external services."""
    return {**os.environ, "CUDA_VISIBLE_DEVICES": "", "WANDB_DISABLED": "true"}
