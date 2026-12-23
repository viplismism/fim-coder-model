# Reproducibility

This note records only what the harness code, `configs/reth.yaml`, and the
committed result files actually do. Numbers below were checked by running
`fim-coder datagen` on `paradigmxyz/reth` at the pinned commit. Training was
not re-run.

## Reference sources

| Item | Value |
| --- | --- |
| Target repo | [paradigmxyz/reth](https://github.com/paradigmxyz/reth) |
| Commit | `92ee83ff5e09b379e323542f4c4d7d0d5737eeae` (`configs/reth.yaml` `repo.commit`) |
| Base model | `deepseek-ai/deepseek-coder-6.7b-base` |
| Config | [`configs/reth.yaml`](../configs/reth.yaml) |
| Held-out eval | [`results/reth/eval_summary.json`](../results/reth/eval_summary.json) |
| GGUF eval | [`results/reth/gguf_eval_summary.json`](../results/reth/gguf_eval_summary.json) |
| Adapter step | 4500 (`gguf_eval_summary.json`) |

`repo.local_path` wins when set. Otherwise datagen clones `repo.url`. With
`repo.commit` set, the clone is fetched and detached at that SHA.

The generated JSONL files are not stored in this repository (`data/` is
gitignored). Re-run `fim-coder datagen --config configs/reth.yaml` to rebuild
them.

## File discovery and parsing

Rust: `ast_extractor` walks the checkout, skips hidden entries and `target/`
directories, keeps `.rs` files, and drops paths matching `repo.exclude_globs`.
The reference config excludes `target/**`, `**/tests/**`, and `**/testdata/**`.
Each remaining file is parsed with `syn`. Unreadable or unparsable files are
skipped.

Python: every `.py` file is walked, skipping `.git`, `__pycache__`, `.venv`,
`venv`, and other hidden directories, then the same exclude globs. Files that
fail UTF-8 decode or `ast.parse` are skipped.

A fresh extract of the pinned reth commit reported **1,283 parsed files and 1
skipped file** (`docs/cli/help.rs`, which `syn` does not parse).

There is **no content-level or near-duplicate deduplication**. The only
duplicate filter is inside random-span sampling: a `(file, start, end)` triple
is kept once.

## File-level split

Files are sorted by path, shuffled with `random.Random(seed)` (`seed: 42`),
and split by file so a path cannot appear in more than one of train, validation,
and test.

- Test size: `round(n_files * (1 - train_split))`, with `train_split: 0.98`.
  At least one test file is kept when `n_files >= 2`.
- Validation size: `round(n_files * val_split)` with `val_split: 0.024`, carved
  from the remaining files with `random.Random(f"{seed}:val")`.

On the pinned reth commit this split is:

| Split | Files assigned | Files with ≥1 sample | Samples |
| --- | ---: | ---: | ---: |
| Train | 1,226 | 1,176 | 37,216 |
| Validation | 31 | 31 | 496 |
| Test | 26 | 26 | 888 |

The held-out test set matches the committed eval: 888 samples, 444 AST and 444
random, from 26 files. `crates/net/network/src/peers.rs` contributes 244 of
those 888 samples.

The Hugging Face model card currently lists 1,191 / 30 / 26 files and
36,850 / 862 / 888 samples. Those train and validation counts are **not** what
the current harness produces from `configs/reth.yaml`. The test counts match.

## Hole generation

AST and random samples are mixed 50/50 (`ast_ratio: 0.5`, `random_ratio: 0.5`).
Each split uses `random.Random(f"{seed}:{split}")`.

AST holes are whole lines covering one extracted node, trailing newline
included. Rust node kinds: `function`, `struct`, `enum`, `const` (also
`static`), `type_alias`, `use`, `impl`, `trait`, `mod`. Python node kinds:
`function`, `method`, `class`, `import`, `assign`. A candidate is kept only if
the middle is at least `min_span` (10) characters, is not whitespace-only, and
fits the chosen window (`len(middle) * max_span_ratio <= window` with
`max_span_ratio: 10`).

Random holes are drawn by sampling files in proportion to character length.
Each draw is single-line or multi-line with equal probability:

- Single-line: from the first non-indent character, or from a random column, to
  the end of that line.
- Multi-line: 2–8 contiguous lines, starting on a non-blank line at column 0 or
  after indentation.

The split size is anchored on the number of usable AST nodes (or the file
count, if larger). Random sampling retries up to `20 * target` times.

## Windowing and truncation

Datagen picks a character window uniformly from `chunk_sizes: [8000, 16000]`.
`prefix + middle + suffix` is at most that many characters. leftover budget is
split as evenly as possible around the hole, and cuts snap to line boundaries
when possible.

Training and evaluation then apply a **token** budget of `max_length: 4096`:

- Training keeps `middle + eos` and trims prefix (from the left) and suffix
  (from the right). Default prefix share of the remaining context is 0.75.
  Examples that cannot fit are dropped. Loss is computed only on the
  completion (`completion_only_loss: true`), which is the middle plus the
  tokenizer EOS token.
- Evaluation budgets the prompt to `max_length - max_new_tokens = 3840` tokens
  and generates at most 256 new tokens.

## Training hyperparameters (`configs/reth.yaml`)

| Setting | Value |
| --- | --- |
| Method | 4-bit QLoRA, NF4, double quantization, bf16 compute |
| LoRA | r=64, α=128, dropout 0.05, bias none |
| Target modules | `q_proj k_proj v_proj o_proj gate_proj up_proj down_proj` |
| Epochs | 1 |
| Batch | 1 per device × 8 gradient accumulation |
| Optimizer | `paged_adamw_8bit`, lr 5e-5, cosine, 100 warmup steps, weight decay 0.001, max grad norm 1.0 |
| Seed | 42 |
| Checkpointing | save/eval every 500 steps; keep the lowest validation loss (`save_total_limit: 3`) |
| Precision | bf16, gradient checkpointing with `use_reentrant: false` |

`transformers` is pinned to 4.49.0. Tokenizers are loaded through a whitespace
round-trip guard.

## Evaluation

Held-out scoring uses greedy decoding (`do_sample=False`), `max_new_tokens:
256`, and stops at EOS or a FIM sentinel. Exact match and edit similarity are
string metrics, not `pass@1`.

Sample-level intervals: 95% paired percentile bootstrap, 2,000 resamples, seed
0. HumanEval-Infilling `pass@1` uses a Wilson interval; the paired delta uses
the same sample bootstrap over tasks. The HumanEval set is
`loubnabnl/humaneval_infilling` / `HumanEval-SingleLineInfilling` (1,033 tasks
in the committed summary).

File-clustered intervals: 95% percentile bootstrap that resamples held-out
files with replacement (10,000 resamples, seed 0). The committed
`eval_summary.json` reports Δ EM `[+12.5, +18.9]` and Δ ES `[+21.6, +30.9]`
under that scheme. `fim-coder eval` writes `file_level_ci95` and
`exact_match_transitions`.

Serving defaults to temperature 0 (greedy). The Ollama Modelfile written by
`fim-coder export` sets temperature 0.2; use 0 to match the eval.

## What this repository does not contain

- The generated `train.jsonl` / `val.jsonl` / `test.jsonl` files
- Training run directories, optimizer state, or `training_args.bin`
- Merged bf16 weights (the GGUF summary records that they were not uploaded)
