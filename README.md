<a name="top"></a>

<p align="center">
  <img src="assets/logo.svg" alt="Reth-FIM logo" width="120">
</p>

<h1 align="center">fim-coder-model</h1>

<h3 align="center">Turn any codebase into its own fill-in-the-middle autocomplete model</h3>

<p align="center">
  <a href="LICENSE">
    <img alt="Harness: MIT" src="https://img.shields.io/badge/Harness-MIT-3da639?style=flat-square">
  </a>
  <a href="pyproject.toml">
    <img alt="Python 3.10+" src="https://img.shields.io/badge/Python-3.10%2B-3776ab?logo=python&amp;logoColor=white&amp;style=flat-square">
  </a>
  <a href="#pipeline">
    <img alt="QLoRA with PyTorch" src="https://img.shields.io/badge/PyTorch-QLoRA-ee4c2c?logo=pytorch&amp;logoColor=white&amp;style=flat-square">
  </a>
  <a href="#whitespace">
    <img alt="transformers 4.49.0" src="https://img.shields.io/badge/transformers-4.49.0-ffd21e?logo=huggingface&amp;logoColor=black&amp;style=flat-square">
  </a>
  <a href="ast_extractor">
    <img alt="Rust AST extractor (syn)" src="https://img.shields.io/badge/AST-Rust%20%C2%B7%20syn-dea584?logo=rust&amp;logoColor=black&amp;style=flat-square">
  </a>
  <a href="#use-the-released-gguf">
    <img alt="GGUF for llama.cpp and Ollama" src="https://img.shields.io/badge/GGUF-llama.cpp%20%C2%B7%20Ollama-111827?logo=ollama&amp;logoColor=white&amp;style=flat-square">
  </a>
</p>

<p align="center">
  <a href="#overview">Overview</a> &nbsp;·&nbsp;
  <a href="#highlights">Highlights</a> &nbsp;·&nbsp;
  <a href="#models">Models</a> &nbsp;·&nbsp;
  <a href="#quickstart">Quick Start</a> &nbsp;·&nbsp;
  <a href="#results">Results</a> &nbsp;·&nbsp;
  <a href="#pipeline">Pipeline</a> &nbsp;·&nbsp;
  <a href="#reproducibility">Reproducibility</a> &nbsp;·&nbsp;
  <a href="#configuration">Configuration</a> &nbsp;·&nbsp;
  <a href="#layout">Layout</a> &nbsp;·&nbsp;
  <a href="#acknowledgements">Acknowledgements</a> &nbsp;·&nbsp;
  <a href="#citation">Citation</a> &nbsp;·&nbsp;
  <a href="#license">License</a>
</p>

<p align="center">
  <a href="https://jyosalabs.ai/">Jyosa Labs</a> &nbsp;·&nbsp;
  <a href="https://viplismism.github.io/2026/12/06/training-your-own-code-completion-model">Release writeup</a> &nbsp;·&nbsp;
  <a href="docs/reproducibility.md">Reproducibility</a>
</p>

---

<a name="overview"></a>

## 🎯 Overview

General code models autocomplete well in general and poorly in *your* repository: they don't
know its private APIs, naming conventions or idioms. **fim-coder-model** is a config-driven
harness that turns any Rust or Python codebase into a repo-specific **fill-in-the-middle (FIM)**
model and measures, honestly, whether it got better.

```text
# Generic code model
prefix + suffix  -->  plausible code that guesses at the repo's APIs and conventions

# fim-coder
repo  -->  AST + random FIM spans  -->  QLoRA  -->  held-out eval + forgetting check  -->  GGUF / Ollama / OpenAI API
```

[paradigmxyz/reth](https://github.com/paradigmxyz/reth) with DeepSeek-Coder-6.7B is the
reference run (`configs/reth.yaml`); its model is released as **Reth-FIM 6.7B**.

<a name="highlights"></a>

## ✨ Highlights

- **AST-aware datagen**: a parallel Rust extractor (`syn`) or Python's `ast` emits node spans;
  datagen mixes AST and random spans 50/50, tags every sample with its `span_type`, and splits by
  **file** so no file leaks between train, validation and test.
- **QLoRA with a whitespace guard**: 4-bit QLoRA with completion-only loss; every stage loads
  tokenizers through a guard that fails fast if encode → decode alters any indentation or newline.
- **Honest evaluation**: exact match and edit similarity per `span_type` on the full held-out set
  with paired sample-level bootstrap CIs and a file-clustered bootstrap; `pass@1` only where unit
  tests actually run (HumanEval-Infilling).
- **Resumable runs**: eval caches predictions per phase after every batch and picks up where a
  stopped run left off.
- **Ship it**: LoRA merge → GGUF (`q4_k_m`, `q8_0`, …) with Ollama Modelfiles, plus an
  OpenAI-compatible `/v1/completions` server with `suffix` support.
- **One-file report**: a self-contained, offline HTML comparison of base vs. fine-tuned with a
  sample explorer.

<a name="models"></a>

## 🤗 Models

Reth-FIM 6.7B was built with this harness from `configs/reth.yaml`
(DeepSeek-Coder-6.7B-base, QLoRA r=64 / α=128, best checkpoint at step 4,500).

| Model | Format | Size | Held-out EM / ES | Hugging Face |
| --- | --- | ---: | :---: | --- |
| Reth-FIM-6.7B | LoRA adapter (PEFT) | 640 MB (639,691,872 bytes) | 26.0 / 62.2 | [jyosalabs/Reth-FIM-6.7B](https://huggingface.co/jyosalabs/Reth-FIM-6.7B) |
| Reth-FIM-6.7B-GGUF · `Q4_K_M` | GGUF (llama.cpp, Ollama, LM Studio) | 4.08 GB | 25.8 / 62.7 | [jyosalabs/Reth-FIM-6.7B-GGUF](https://huggingface.co/jyosalabs/Reth-FIM-6.7B-GGUF) |
| Reth-FIM-6.7B-GGUF · `Q8_0` | GGUF (llama.cpp, Ollama, LM Studio) | 7.16 GB | 25.6 / 62.2 | [jyosalabs/Reth-FIM-6.7B-GGUF](https://huggingface.co/jyosalabs/Reth-FIM-6.7B-GGUF) |

EM = exact match, ES = edit similarity, on 888 held-out reth samples. The adapter row is measured on
the 4-bit base model; the merged bf16 model scores 25.7 / 62.1. `fim-coder export` names its files
`reth-fim-<quant>.gguf` (from `export.ollama_model_name`); they were renamed
`Reth-FIM-6.7B-<QUANT>.gguf` on the Hub.

<a name="quickstart"></a>

## 🚀 Quick Start

```bash
git clone https://github.com/viplismism/fim-coder-model.git && cd fim-coder-model
pip install -e ".[train,serve,dev]"
```

- Python ≥ 3.10. Training needs a CUDA GPU (bitsandbytes 4-bit).
- Rust repos need a Rust toolchain (`cargo`): `datagen` builds `ast_extractor/` with
  `cargo build --release` on first use.
- `export` needs [llama.cpp](https://github.com/ggml-org/llama.cpp): set `LLAMA_CPP_DIR` to a
  built checkout (or put `convert_hf_to_gguf.py` and `llama-quantize` on `PATH`).

Run the whole pipeline on the reference config:

```bash
fim-coder validate --config configs/reth.yaml   # check the config
fim-coder datagen  --config configs/reth.yaml   # clone/read repo -> data/<repo>/{train,val,test}.jsonl
fim-coder train    --config configs/reth.yaml   # QLoRA -> runs/<repo>/<timestamp>/adapter/
fim-coder eval     --config configs/reth.yaml   # base vs fine-tuned -> results/<repo>/eval_summary.json
fim-coder report   --config configs/reth.yaml   # -> results/report.html (offline, single file)
fim-coder export   --config configs/reth.yaml   # merge + GGUFs + Modelfiles -> exports/<repo>/
fim-coder serve    --config configs/reth.yaml   # POST /v1/completions on 127.0.0.1:8000
```

Ask the server for a fill-in-the-middle completion by sending a `suffix`:

```bash
curl -s localhost:8000/v1/completions -H 'content-type: application/json' \
  -d '{"prompt": "fn add(a: u64, b: u64) -> u64 {\n", "suffix": "\n}\n", "max_tokens": 32}'
```

<a name="use-the-released-gguf"></a>

### Use the released GGUF with Ollama

```bash
hf download jyosalabs/Reth-FIM-6.7B-GGUF Reth-FIM-6.7B-Q4_K_M.gguf --local-dir .
```

`Modelfile` (the one `fim-coder export` writes, pointed at the downloaded file):

```text
FROM ./Reth-FIM-6.7B-Q4_K_M.gguf

TEMPLATE """{{ if .Suffix }}<｜fim▁begin｜>{{ .Prompt }}<｜fim▁hole｜>{{ .Suffix }}<｜fim▁end｜>{{ else }}{{ .Prompt }}{{ end }}"""

PARAMETER temperature 0.2
PARAMETER num_ctx 4096
PARAMETER num_predict 128
PARAMETER stop "<｜fim▁begin｜>"
PARAMETER stop "<｜fim▁hole｜>"
PARAMETER stop "<｜fim▁end｜>"
```

All evals are greedy, so set temperature 0 for reproducible output (the Modelfile default is 0.2). Tested with Ollama 0.40.22.

```bash
ollama create reth-fim -f Modelfile
curl -s localhost:11434/api/generate -d '{"model": "reth-fim", "stream": false,
  "prompt": "fn add(a: u64, b: u64) -> u64 {\n", "suffix": "\n}\n"}'
```

Nothing is pushed to the Hugging Face Hub or Ollama by the harness; `export` only prints the
`ollama create` commands.

<a name="results"></a>

## 📊 Results

Held-out reth: 888 samples from 26 files that never appear in training. Δ is fine-tuned minus base,
with a 95% paired bootstrap CI.

<p align="center">
  <img src="assets/results-six-panel.png" alt="Reth-FIM 6.7B versus DeepSeek-Coder-6.7B on held-out reth and HumanEval-Infilling" width="720">
  <br>
  <em>Reth-FIM 6.7B (QLoRA r=64) versus DeepSeek-Coder-6.7B-base on held-out reth and HumanEval-Infilling.</em>
</p>

| Held-out reth (n=888) | Base | Fine-tuned | Δ (95% CI) |
| --- | ---: | ---: | ---: |
| Exact match | 9.8% | **26.0%** | +16.2 [+13.9, +18.7] |
| Edit similarity | 34.7% | **62.2%** | +27.6 [+25.3, +29.7] |
| Exact match, AST spans (444) | 5.6% | 16.2% | +10.6 [+7.7, +13.7] |
| Exact match, random spans (444) | 14.0% | 35.8% | +21.9 [+18.2, +25.9] |
| HumanEval-Infilling single-line `pass@1` (1,033 tasks) | 88.8% | **90.6%** | +1.8 [+0.7, +3.1] |

- **Robust to file clustering**: resampling whole files instead of samples, the gains stay clearly
  positive (Δ EM [+12.5, +18.9], Δ ES [+21.6, +30.9]).
- **Few regressions**: 146 completions went from miss to exact match, 2 went the other way.
- **No forgetting**: HumanEval-Infilling improved slightly; only the fine-tuned model passes 31 tasks,
  only the base passes 12.

| Format (same 888 samples) | Exact match | Edit similarity | llama.cpp tokenization = HF |
| --- | ---: | ---: | :---: |
| Merged bf16 (transformers) | 25.7% | 62.1% | n/a |
| `Q8_0` GGUF (llama.cpp) | 25.6% | 62.2% | 888 / 888 |
| `Q4_K_M` GGUF (llama.cpp) | 25.8% | 62.7% | 888 / 888 |

Full numbers, per-`span_type` breakdowns and CIs are in
[`results/reth/eval_summary.json`](results/reth/eval_summary.json) and
[`results/reth/gguf_eval_summary.json`](results/reth/gguf_eval_summary.json).

### What the numbers mean

- **Exact match / edit similarity**: string comparisons against the held-out middle, reported
  overall, for `ast` vs `random` spans, and per `span_type`. They are not `pass@1`.
- **HumanEval-Infilling `pass@1`**: completions are spliced into each function and the unit
  tests are executed. It's skipped with a recorded reason if the tasks can't be downloaded
  (set `evaluation.humaneval_infilling_path` to a local JSONL to run offline).
- **Confidence intervals**: 95% paired bootstrap over held-out samples for exact match and edit
  similarity (base, fine-tuned and Δ share resamples; 2,000 resamples, seed 0), Wilson intervals
  for `pass@1`. A file-clustered bootstrap (10,000 resamples, seed 0) is written to
  `file_level_ci95` in `eval_summary.json`.
- **Resuming**: `eval` appends predictions to `results/<repo>/cache/` after every batch, so
  rerunning a stopped eval only generates what's missing. Changing the model, adapter weights,
  quantization or generation limits invalidates the affected phases automatically; delete the
  cache directory (or set `evaluation.cache_predictions: false`) to force a fresh run.
- **GGUF sanity eval**: `python -m fim_coder.evaluation.gguf_eval` scores exported GGUFs (served
  by `llama-server`) and the merged model on the same held-out prompts, checks that llama.cpp
  tokenizes every prompt exactly like the HF tokenizer, and writes `gguf_eval_summary.json`.
  The module docstring has the exact commands behind `results/reth/gguf_eval_summary.json`.

<a name="pipeline"></a>

## 🧩 Pipeline

```mermaid
flowchart LR
    A[Target repo] --> B[datagen<br/>AST + random spans]
    B --> C[train<br/>QLoRA]
    C --> D[eval<br/>held-out + HumanEval]
    D --> E[report<br/>HTML]
    C --> F[export<br/>merge → GGUF]
    F --> G[Ollama / llama.cpp]
    C --> H[serve<br/>/v1/completions]
```

| Stage | Command | What it does | Output |
| --- | --- | --- | --- |
| Validate | `fim-coder validate` | Loads and type-checks the YAML config | summary table |
| Datagen | `fim-coder datagen` | Clones or reads the repo, extracts AST nodes, samples AST and random FIM spans, splits by file | `data/<repo>/{train,val,test}.jsonl` |
| Train | `fim-coder train` | 4-bit QLoRA with completion-only loss; keeps the best checkpoint by validation loss | `runs/<repo>/<timestamp>/adapter/` |
| Eval | `fim-coder eval` | Base vs. adapter on the full held-out set, per-`span_type` metrics with CIs, HumanEval-Infilling | `results/<repo>/eval_summary.json` |
| Report | `fim-coder report` | Renders the eval artifacts as one offline HTML page | `results/report.html` |
| Export | `fim-coder export` | Merges the adapter, converts to f16 GGUF once, quantizes to each listed type | `exports/<repo>/` + `Modelfile.<quant>` |
| Serve | `fim-coder serve` | OpenAI-compatible completions with `suffix` for FIM | `127.0.0.1:8000` |

<a name="whitespace"></a>

### Whitespace

`transformers` is pinned to `4.49.0` to keep DeepSeek-Coder whitespace round-trips intact.
Every stage loads tokenizers through `fim_coder.tokenizer.load_tokenizer`, which fails fast if
encode → decode changes any indentation, spacing or newline (including the configured FIM
tokens), and decodes with `clean_up_tokenization_spaces=False`.

<a name="reproducibility"></a>

## Reproducibility

[`docs/reproducibility.md`](docs/reproducibility.md) records the verified
datagen, split, hole, window, loss, training, and eval settings. The reference
run pins reth at `92ee83ff5e09b379e323542f4c4d7d0d5737eeae`. Re-running
`fim-coder datagen --config configs/reth.yaml` rebuilds the file-disjoint
splits; the generated JSONL is not committed.

<a name="configuration"></a>

## ⚙️ Configuration

To target another repo, copy `configs/reth.yaml` and change `repo` and `model`:

```yaml
repo:
  name: my-project
  local_path: /path/to/my-project      # or url: https://github.com/org/my-project
  language: python                     # rust | python
  exclude_globs: ["**/tests/**"]
model:
  name: deepseek-ai/deepseek-coder-6.7b-base
  fim_style: deepseek                  # deepseek | qwen
  fim_tokens: {begin: "<｜fim▁begin｜>", hole: "<｜fim▁hole｜>", end: "<｜fim▁end｜>"}
export:
  quantization: [q4_k_m, q8_0]         # one type or a list
```

`export.quantization` takes one type or a list: the merged model is converted to f16 GGUF once
and quantized to each, with a `Modelfile.<quant>` per file (`Modelfile` points at the first).

<a name="layout"></a>

## 🗂️ Layout

```
configs/            YAML configs (reth.yaml is the reference)
docs/               reproducibility notes for the reference run
ast_extractor/      Rust crate: syn-based AST spans -> NDJSON
src/fim_coder/      CLI, config schema, tokenizer guard, and one package per stage:
                    datagen/ training/ evaluation/ export/ serving/ reporting/
results/reth/       committed eval summaries for the reference model
assets/             README logo and results chart
tests/              pytest suite (CPU-only; tiny offline models for smoke tests)
CITATION.cff        citation metadata for the harness and Reth-FIM 6.7B
```

Run the checks with `ruff check src tests`, `pytest`, and `cd ast_extractor && cargo test`.
GitHub Actions runs the same checks on push and pull request to `main`.

<a name="acknowledgements"></a>

## 🙏 Acknowledgements

Reth-FIM 6.7B is a QLoRA adapter on
[deepseek-ai/deepseek-coder-6.7b-base](https://huggingface.co/deepseek-ai/deepseek-coder-6.7b-base),
trained on [paradigmxyz/reth](https://github.com/paradigmxyz/reth).
The harness is from [Jyosa Labs](https://jyosalabs.ai/). The reference run is
written up in
[Training your own code completion model](https://viplismism.github.io/2026/12/06/training-your-own-code-completion-model).

<a name="citation"></a>

## Citation

Machine-readable metadata is in [`CITATION.cff`](CITATION.cff). Until an arXiv
identifier is assigned, cite the public harness and model pages:

```bibtex
@misc{maheshwari2026fimcoder,
  author       = {Maheshwari, Vipul},
  title        = {fim-coder-model: a harness for repo-specific fill-in-the-middle models},
  year         = {2026},
  organization = {Jyosa Labs},
  url          = {https://github.com/viplismism/fim-coder-model}
}

@misc{maheshwari2026rethfim,
  author       = {Maheshwari, Vipul},
  title        = {Reth-{FIM} 6.7B: a repo-specific fill-in-the-middle code completion model},
  year         = {2026},
  organization = {Jyosa Labs},
  howpublished = {\url{https://huggingface.co/jyosalabs/Reth-FIM-6.7B}},
  note         = {QLoRA adapter on deepseek-ai/deepseek-coder-6.7b-base, trained on paradigmxyz/reth}
}
```

<a name="license"></a>

## 📄 License

The harness code is MIT-licensed (see [LICENSE](LICENSE); copyright 2026 Vipul
Maheshwari). That license covers this repository only.

The released Reth-FIM 6.7B adapter and GGUF files are derivatives of
[deepseek-ai/deepseek-coder-6.7b-base](https://huggingface.co/deepseek-ai/deepseek-coder-6.7b-base)
and are distributed under the
[DeepSeek Model License](https://github.com/deepseek-ai/DeepSeek-Coder/blob/main/LICENSE-MODEL),
including its use-based restrictions. See the
[adapter card](https://huggingface.co/jyosalabs/Reth-FIM-6.7B) and
[GGUF card](https://huggingface.co/jyosalabs/Reth-FIM-6.7B-GGUF).

Training samples are source snippets from
[paradigmxyz/reth](https://github.com/paradigmxyz/reth) at commit
`92ee83ff5e09b379e323542f4c4d7d0d5737eeae`. reth is dual-licensed MIT or
Apache-2.0; copyright in that code remains with the reth contributors.

<p align="center">
  <a href="#top">↑ Back to top</a>
</p>
