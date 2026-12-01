# fim-coder-model

An end-to-end harness for turning any target codebase into a repo-specific Fill-in-the-Middle (FIM) code completion model:

1. **Datagen** — AST + random span extraction (`span_type`-tagged JSONL)
2. **Training** — Config-driven QLoRA fine-tuning with tokenizer whitespace guards
3. **Evaluation** — Full held-out in-domain metrics (per-span-type exact match & edit similarity) + HumanEval-Infilling forgetting check
4. **Export & Serving** — LoRA merge, GGUF quantization, and OpenAI-compatible FIM server
5. **Reporting** — Self-contained HTML side-by-side comparison report

`reth` is the first reference run through this harness.
