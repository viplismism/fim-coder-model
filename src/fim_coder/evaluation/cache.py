"""Resumable, per-phase prediction cache for ``fim-coder eval``.

Evaluation generates completions in four phases: held-out and HumanEval-Infilling,
for the base model and then for the fine-tuned model. Each phase appends its
completions to ``<evaluation.output_dir>/<repo>/cache/<phase>.jsonl`` after every
generation batch, so a stopped run loses at most one batch. On the next run, cached
completions are reused and only the missing ones are generated.

Cache validity:

- The first line of each file is a fingerprint of everything besides the prompt that
  determines a greedy completion: base model name, quantization, prompt/generation
  limits, FIM tokens, the cache format version, and for fine-tuned phases the
  SHA-256 of the adapter files. If the fingerprint differs, that phase's file is
  discarded and regenerated.
- Entries are keyed by the SHA-256 of the exact prompt string, so a prompt that
  changed (different data, budgeting, or tokenizer) never reuses a stale completion.
- A partial trailing line left by an interrupted write is truncated on load.

``evaluation.batch_size`` is deliberately not part of the fingerprint: it does not
change what is generated, only how prompts are grouped (left-padding can shift
low-order floating-point bits, which greedy decoding almost never surfaces).
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Iterable
from pathlib import Path

from fim_coder.config import HarnessConfig

# Bump whenever prompt formatting, decoding or completion cleaning changes in a way
# that would make previously cached completions differ from fresh ones.
CACHE_VERSION = 1
PHASES = ("heldout.base", "humaneval.base", "heldout.finetuned", "humaneval.finetuned")
ADAPTER_FILES = ("adapter_config.json", "adapter_model.safetensors", "adapter_model.bin")


def prompt_key(prompt: str) -> str:
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()


def file_sha256(path: Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        while chunk := fh.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def adapter_fingerprint(adapter_path: Path) -> dict:
    """Identify an adapter by the content of its config and weight files."""
    adapter_path = Path(adapter_path)
    files = {
        name: file_sha256(adapter_path / name)
        for name in ADAPTER_FILES
        if (adapter_path / name).is_file()
    }
    return {"path": str(adapter_path), "files": files}


def generation_fingerprint(cfg: HarnessConfig) -> dict:
    """Settings shared by every phase that affect what the base model generates."""
    return {
        "version": CACHE_VERSION,
        "model": cfg.model.name,
        "fim_tokens": cfg.model.fim_tokens.model_dump(mode="json"),
        "max_length": cfg.model.max_length,
        "max_new_tokens": cfg.evaluation.max_new_tokens,
        "quantization": cfg.quantization.model_dump(mode="json"),
    }


class PhaseCache:
    """Prompt -> completion store for one phase, persisted as append-only JSONL.

    With ``path=None`` the cache lives in memory only (caching disabled).
    """

    def __init__(self, path: Path | None, fingerprint: dict) -> None:
        self.path = Path(path) if path is not None else None
        self.fingerprint = fingerprint
        self.entries: dict[str, str] = {}
        self.discarded = 0  # stale entries dropped because the fingerprint changed
        self._header_written = False
        if self.path is not None:
            self._load()

    def _load(self) -> None:
        if not self.path.is_file():
            return
        raw = self.path.read_bytes()
        complete = raw[: raw.rfind(b"\n") + 1]
        if len(complete) != len(raw):  # interrupted mid-write: drop the partial line
            with self.path.open("r+b") as fh:
                fh.truncate(len(complete))
        lines = complete.decode("utf-8").splitlines()
        if not lines:
            return
        try:
            header = json.loads(lines[0])
        except json.JSONDecodeError:
            header = None
        if not isinstance(header, dict) or header.get("fingerprint") != self.fingerprint:
            self.discarded = max(len(lines) - 1, 0)
            self.path.unlink()
            return
        self._header_written = True
        for line in lines[1:]:
            try:
                record = json.loads(line)
                self.entries[record["key"]] = record["prediction"]
            except (json.JSONDecodeError, KeyError, TypeError):
                continue

    def __contains__(self, prompt: str) -> bool:
        return prompt_key(prompt) in self.entries

    def get(self, prompt: str) -> str:
        return self.entries[prompt_key(prompt)]

    def missing(self, prompts: Iterable[str]) -> list[str]:
        """Prompts without a cached completion, de-duplicated, in first-seen order."""
        seen: set[str] = set()
        out = []
        for prompt in prompts:
            key = prompt_key(prompt)
            if key not in self.entries and key not in seen:
                seen.add(key)
                out.append(prompt)
        return out

    def add(self, prompts: list[str], completions: list[str]) -> None:
        """Record completions and, when persistent, flush them to disk immediately."""
        if len(prompts) != len(completions):
            raise ValueError(f"{len(prompts)} prompts but {len(completions)} completions")
        records = [(prompt_key(p), c) for p, c in zip(prompts, completions, strict=True)]
        self.entries.update(records)
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8", newline="\n") as fh:
            if not self._header_written:
                fh.write(json.dumps({"fingerprint": self.fingerprint}, ensure_ascii=False) + "\n")
                self._header_written = True
            fh.writelines(
                json.dumps({"key": k, "prediction": c}, ensure_ascii=False) + "\n"
                for k, c in records
            )
            fh.flush()
            os.fsync(fh.fileno())
