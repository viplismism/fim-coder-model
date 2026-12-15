# fim-coder-model

A config-driven harness that turns any Rust or Python codebase into a repo-specific
Fill-in-the-Middle (FIM) autocomplete model. It extracts AST and random spans from the repo,
fine-tunes a code model with QLoRA, compares base and fine-tuned models on a held-out split
(plus an execution-verified HumanEval-Infilling forgetting check), exports to GGUF/Ollama,
serves an OpenAI-compatible completions API, and renders a self-contained HTML report.
`configs/reth.yaml` ([paradigmxyz/reth](https://github.com/paradigmxyz/reth) with
DeepSeek-Coder-6.7B) is the reference config.

## Install

```bash
pip install -e ".[train,serve,dev]"
```

- Python ≥ 3.10. Training needs a CUDA GPU (bitsandbytes 4-bit).
- Rust repos need a Rust toolchain (`cargo`): `datagen` builds `ast_extractor/` with
  `cargo build --release` on first use.
- `export` needs [llama.cpp](https://github.com/ggml-org/llama.cpp): set `LLAMA_CPP_DIR` to a
  built checkout (or put `convert_hf_to_gguf.py` and `llama-quantize` on `PATH`).

## Quickstart

```bash
fim-coder validate --config configs/reth.yaml   # check the config
fim-coder datagen  --config configs/reth.yaml   # clone/read repo -> data/<repo>/{train,test}.jsonl
fim-coder train    --config configs/reth.yaml   # QLoRA -> runs/<repo>/<timestamp>/adapter/
fim-coder eval     --config configs/reth.yaml   # base vs fine-tuned -> results/<repo>/eval_summary.json
fim-coder report   --config configs/reth.yaml   # -> results/report.html (offline, single file)
fim-coder export   --config configs/reth.yaml   # merge + GGUFs + Modelfiles -> exports/<repo>/
fim-coder serve    --config configs/reth.yaml   # POST /v1/completions on 127.0.0.1:8000
```

To target another repo, copy `configs/reth.yaml` and change `repo` (`url` or `local_path`,
`language: rust|python`, `exclude_globs`) and `model` (name, `fim_style`, `fim_tokens`).
Nothing is pushed to the Hugging Face Hub or Ollama; `export` only prints the
`ollama create` commands. `export.quantization` takes one type or a list
(`[q4_k_m, q8_0]`): the merged model is converted to f16 GGUF once and quantized to each,
with a `Modelfile.<quant>` per file (`Modelfile` points at the first).

```bash
curl -s localhost:8000/v1/completions -H 'content-type: application/json' \
  -d '{"prompt": "fn add(a: u64, b: u64) -> u64 {\n", "suffix": "\n}\n", "max_tokens": 32}'
```

## Metrics

- **Exact match / edit similarity**: string comparisons against the held-out middle, reported
  overall, for `ast` vs `random` spans, and per `span_type`. They are not `pass@1`.
- **HumanEval-Infilling `pass@1`**: completions are spliced into each function and the unit
  tests are executed. It's skipped with a recorded reason if the tasks can't be downloaded
  (set `evaluation.humaneval_infilling_path` to a local JSONL to run offline).
- **Confidence intervals**: 95% paired bootstrap over held-out samples for exact match and edit
  similarity (base, fine-tuned and Δ share resamples), Wilson intervals for `pass@1`.
- **Resuming**: `eval` appends predictions to `results/<repo>/cache/` after every batch, so
  rerunning a stopped eval only generates what's missing. Changing the model, adapter weights,
  quantization or generation limits invalidates the affected phases automatically; delete the
  cache directory (or set `evaluation.cache_predictions: false`) to force a fresh run.
- **GGUF sanity eval**: `python -m fim_coder.evaluation.gguf_eval` scores exported GGUFs (served
  by `llama-server`) and the merged model on the same held-out prompts, checks that llama.cpp
  tokenizes every prompt exactly like the HF tokenizer, and writes `gguf_eval_summary.json`.
  The module docstring has the exact commands behind `results/reth/gguf_eval_summary.json`.

## Whitespace

`transformers` is pinned to `4.49.0` to keep DeepSeek-Coder whitespace round-trips intact.
Every stage loads tokenizers through `fim_coder.tokenizer.load_tokenizer`, which fails fast if
encode → decode changes any indentation, spacing or newline (including the configured FIM
tokens), and decodes with `clean_up_tokenization_spaces=False`.

## Layout

```
configs/            YAML configs (reth.yaml is the reference)
ast_extractor/      Rust crate: syn-based AST spans -> NDJSON
src/fim_coder/      CLI, config schema, tokenizer guard, and one package per stage:
                    datagen/ training/ evaluation/ export/ serving/ reporting/
tests/              pytest suite (CPU-only; tiny offline models for smoke tests)
```

Run the checks with `ruff check src tests`, `pytest`, and `cd ast_extractor && cargo test`.
