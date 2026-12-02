"""Single-model completion engine shared by every request."""

from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Any

from fim_coder.config import HarnessConfig
from fim_coder.evaluation.inference import (
    attach_adapter,
    budget_fim_prompt,
    build_fim_prompt,
    clean_completion,
    cut_at_stop_ids,
    load_eval_model,
    resolve_adapter_path,
    truncate_at,
)
from fim_coder.tokenizer import decode_preserving_whitespace, load_tokenizer


@dataclass(frozen=True)
class Generation:
    """Raw model output: new tokens decoded with special tokens kept, cut at EOS."""

    text: str
    prompt_tokens: int
    completion_tokens: int
    hit_eos: bool


class CompletionEngine:
    """Loads the tokenizer (whitespace-guarded), base model and optional adapter on first use."""

    def __init__(self, cfg: HarnessConfig) -> None:
        self.cfg = cfg
        self.model: Any = None
        self.tokenizer: Any = None
        self.adapter_path = None
        self.eos_token: str | None = None
        self._load_lock = threading.Lock()
        self._generate_lock = threading.Lock()

    def load(self) -> None:
        with self._load_lock:
            if self.model is not None:
                return
            tokenizer = load_tokenizer(self.cfg.model)
            model = load_eval_model(self.cfg)
            self.adapter_path = resolve_adapter_path(self.cfg)
            if self.adapter_path is not None:
                model = attach_adapter(model, self.adapter_path)
            self.tokenizer, self.eos_token, self.model = tokenizer, tokenizer.eos_token, model

    def _generate(self, text: str, *, max_tokens: int, temperature: float) -> Generation:
        import torch

        tok = self.tokenizer
        enc = tok(text, return_tensors="pt").to(self.model.device)
        sampling = (
            {"do_sample": True, "temperature": temperature}
            if temperature > 0
            else {"do_sample": False}
        )
        with self._generate_lock, torch.no_grad():
            out = self.model.generate(
                input_ids=enc["input_ids"],
                attention_mask=enc["attention_mask"],
                max_new_tokens=max_tokens,
                pad_token_id=tok.pad_token_id,
                eos_token_id=tok.eos_token_id,
                **sampling,
            )
        prompt_len = enc["input_ids"].shape[1]
        stop_ids = {i for i in (tok.eos_token_id, tok.pad_token_id) if i is not None}
        ids, hit_eos = cut_at_stop_ids(out[0, prompt_len:].tolist(), stop_ids)
        return Generation(
            text=decode_preserving_whitespace(tok, ids, skip_special_tokens=False),
            prompt_tokens=prompt_len,
            completion_tokens=len(ids),
            hit_eos=hit_eos,
        )

    def complete(
        self,
        prompt: str,
        *,
        suffix: str | None = None,
        max_tokens: int = 128,
        temperature: float = 0.0,
        stop: list[str] | None = None,
    ) -> dict:
        """FIM completion when ``suffix`` is given, plain continuation otherwise."""
        self.load()
        tokens = self.cfg.model.fim_tokens
        if suffix is not None:
            max_prompt_tokens = max(1, self.cfg.model.max_length - max_tokens)
            budgeted = budget_fim_prompt(prompt, suffix, self.tokenizer, tokens, max_prompt_tokens)
            if budgeted is None:
                budgeted = budget_fim_prompt(
                    prompt, suffix, self.tokenizer, tokens, self.cfg.model.max_length
                )
            text = budgeted if budgeted is not None else build_fim_prompt(prompt, suffix, tokens)
        else:
            text = prompt
        gen = self._generate(text, max_tokens=max_tokens, temperature=temperature)

        completion = truncate_at(clean_completion(gen.text, tokens, self.eos_token), stop or [])
        stopped = gen.hit_eos or completion != gen.text
        return {
            "text": completion,
            "finish_reason": "stop" if stopped else "length",
            "prompt_tokens": gen.prompt_tokens,
            "completion_tokens": gen.completion_tokens,
        }
