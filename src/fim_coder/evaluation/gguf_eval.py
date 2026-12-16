"""Sanity-evaluate exported GGUF files against the merged model on the held-out FIM set.

GGUF models are served by llama.cpp's ``llama-server``. Prompts are built with the
same formatting and token budget as ``fim-coder eval`` and sent as *text*, so the
GGUF tokenizer (FIM special tokens, BOS) is exercised exactly as a real client
would; completions are decoded with the HF tokenizer, cleaned and scored with
:mod:`fim_coder.evaluation.metrics`. The merged bf16 reference is scored from a
normal ``fim-coder eval`` run (see ``reference-config``).

Reproducing ``results/reth/gguf_eval_summary.json`` (W is any scratch directory)::

    fim-coder export --config configs/reth.yaml      # merged/ + <name>-<quant>.gguf
    M=python -m fim_coder.evaluation.gguf_eval
    $M prepare --config configs/reth.yaml --out $W/prompts.jsonl
    $M reference-config --config configs/reth.yaml --merged exports/reth/merged \\
        --output-dir $W/hf-bf16 --out $W/merged-bf16.yaml
    fim-coder eval --config $W/merged-bf16.yaml      # GPU otherwise idle
    # per quant (q8_0, q4_k_m): serve it, then
    $LLAMA_CPP_DIR/build/bin/llama-server -m exports/reth/reth-fim-q8_0.gguf -ngl 99 \\
        -np 16 -c 73728 --host 127.0.0.1 --port 8091 --no-webui
    $M tokcheck --prompts $W/prompts.jsonl --server http://127.0.0.1:8091 \\
        --out $W/tokcheck-q8_0.json
    $M generate --prompts $W/prompts.jsonl --server http://127.0.0.1:8091 \\
        --out $W/preds-q8_0.jsonl --workers 16
    $M score --config configs/reth.yaml --prompts $W/prompts.jsonl --kind gguf \\
        --preds $W/preds-q8_0.jsonl --name q8_0 --out $W/score-q8_0.json \\
        --ref-kind hf --ref-preds $W/hf-bf16/reth/eval_samples.jsonl --ref-name merged-bf16
    $M score --config configs/reth.yaml --prompts $W/prompts.jsonl --kind hf \\
        --preds $W/hf-bf16/reth/eval_samples.jsonl --name merged-bf16 \\
        --out $W/score-merged-bf16.json --ref-kind hf \\
        --ref-preds results/reth/eval_samples.jsonl --ref-field finetuned \\
        --ref-name "adapter on 4-bit base (results/reth/eval_summary.json)"
    $M summarize --config configs/reth.yaml --work-dir $W \\
        --gguf q8_0=exports/reth/reth-fim-q8_0.gguf:Reth-FIM-6.7B-Q8_0.gguf \\
        --gguf q4_k_m=exports/reth/reth-fim-q4_k_m.gguf:Reth-FIM-6.7B-Q4_K_M.gguf \\
        --adapter runs/reth/20261202-212204/adapter --adapter-step 4500 \\
        --adapter-hf-repo jyosalabs/Reth-FIM-6.7B --hf-repo jyosalabs/Reth-FIM-6.7B-GGUF \\
        --llama-cpp-build "CUDA 13.0, sm_121a (NVIDIA GB10)" \\
        --out results/reth/gguf_eval_summary.json

``-c`` is llama-server's total context, split evenly over the ``-np`` slots. Each
slot must fit the prompt budget plus ``max_new_tokens`` (3840 + 256 = 4096 for reth);
the reth run used 73728 / 16 = 4608 per slot. Pass the same ``--server-slots`` /
``--server-ctx`` to ``summarize`` so the summary records them.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import subprocess
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from importlib.metadata import version
from pathlib import Path
from typing import Any

from fim_coder.config import HarnessConfig, load_config

CONTROL_TOKEN_TYPE = 3  # gguf TokenType.CONTROL
NOTE = (
    "GGUF rows differ from bf16 by both engine and quantization; parallel-slot batching in "
    "llama-server is not bit-reproducible run to run"
)


# --- small io helpers ---------------------------------------------------------------------


def _post(url: str, payload: dict, timeout: float = 900.0) -> dict:
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read())


def read_jsonl(path: Path) -> list[dict]:
    """Rows of a JSONL file; a partial trailing line (interrupted write) is skipped."""
    path = Path(path)
    if not path.is_file():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    return rows


def _write_json(path: Path, data: object) -> None:
    Path(path).write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        while chunk := fh.read(1 << 24):
            digest.update(chunk)
    return digest.hexdigest()


# --- prepare / reference config -----------------------------------------------------------


def prepare(cfg: HarnessConfig, out: Path) -> int:
    """Write the held-out prompts (eval formatting and budget) with their HF token ids."""
    from fim_coder.evaluation import _format_eval_prompt, load_held_out
    from fim_coder.tokenizer import load_tokenizer

    samples, _ = load_held_out(cfg)
    tok = load_tokenizer(cfg.model)
    with Path(out).open("w", encoding="utf-8", newline="\n") as fh:
        for i, s in enumerate(samples):
            prompt = _format_eval_prompt(s["prefix"], s["suffix"], tok, cfg)
            row = {
                "index": i,
                "path": s["path"],
                "span_type": s["span_type"],
                "prefix": s["prefix"],
                "suffix": s["suffix"],
                "prompt": prompt,
                "hf_ids": tok(prompt).input_ids,
                "ground_truth": s["middle"],
            }
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    return len(samples)


def reference_config(cfg: HarnessConfig, merged: Path, output_dir: Path) -> dict:
    """Config for scoring the merged model with ``fim-coder eval``: full precision, no adapter."""
    raw = cfg.model_dump(mode="json")
    raw["model"]["name"] = str(Path(merged).resolve())
    raw["quantization"]["load_in_4bit"] = False
    raw["evaluation"].update(
        run_humaneval_infilling=False, max_samples=None, output_dir=str(output_dir)
    )
    # The adapter is already merged in: point at a runs dir with no adapters.
    raw["training"]["runs_dir"] = str(Path(output_dir) / "no-adapter-runs")
    raw["serving"]["adapter_path"] = None
    return HarnessConfig.model_validate(raw).model_dump(mode="json")


# --- llama-server passes -------------------------------------------------------------------


def tokcheck(prompts: list[dict], server: str) -> dict:
    """Compare llama-server tokenization (BOS + special tokens) with the HF ids."""
    mismatches = []
    for r in prompts:
        got = _post(
            f"{server}/tokenize",
            {"content": r["prompt"], "add_special": True, "parse_special": True},
        )["tokens"]
        if got != r["hf_ids"]:
            first = next(
                (i for i, (a, b) in enumerate(zip(got, r["hf_ids"])) if a != b),
                min(len(got), len(r["hf_ids"])),
            )
            mismatches.append(
                {
                    "index": r["index"],
                    "first_diff": first,
                    "llama_len": len(got),
                    "hf_len": len(r["hf_ids"]),
                }
            )
    return {
        "prompts": len(prompts),
        "identical": len(prompts) - len(mismatches),
        "mismatches": mismatches[:20],
    }


def generate(
    prompts: list[dict],
    server: str,
    out: Path,
    *,
    workers: int = 16,
    max_new_tokens: int = 256,
    log=print,
) -> int:
    """Greedy completions from llama-server, appended per prompt (resumable). Returns # new."""
    out = Path(out)
    done = {r["index"] for r in read_jsonl(out)}
    todo = [r for r in prompts if r["index"] not in done]
    log(f"{len(done)} cached, {len(todo)} to generate")
    if not todo:
        return 0
    lock = threading.Lock()
    started = time.time()

    def one(r: dict) -> dict:
        res = _post(
            f"{server}/completion",
            {
                "prompt": r["prompt"],
                "n_predict": max_new_tokens,
                "temperature": 0.0,
                "top_k": 1,
                "cache_prompt": False,
                "return_tokens": True,
                "stream": False,
            },
        )
        return {
            "index": r["index"],
            "tokens": res.get("tokens", []),
            "content": res.get("content", ""),
            "stop_type": res.get("stop_type"),
            "prompt_tokens": res.get("tokens_evaluated"),
            "predicted": res.get("tokens_predicted"),
        }

    # A partial trailing line from an interrupted run would corrupt the next record.
    if out.is_file() and out.stat().st_size and not out.read_bytes().endswith(b"\n"):
        with out.open("a", encoding="utf-8") as fh:
            fh.write("\n")
    with ThreadPoolExecutor(max_workers=workers) as pool, out.open("a", encoding="utf-8") as fh:
        futures = [pool.submit(one, r) for r in todo]
        for n, fut in enumerate(as_completed(futures), 1):
            rec = fut.result()
            with lock:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fh.flush()
            if n % 25 == 0 or n == len(todo):
                rate = n / max(time.time() - started, 1e-9)
                log(
                    f"{n}/{len(todo)} done, {rate:.2f}/s, eta {(len(todo) - n) / rate / 60:.1f} min"
                )
    return len(todo)


# --- scoring -------------------------------------------------------------------------------


def load_predictions(cfg: HarnessConfig, kind: str, path: Path, field: str = "base") -> dict:
    """Cleaned completions keyed by prompt index.

    ``gguf``: llama-server records from :func:`generate` (token ids decoded with the HF
    tokenizer, then cut at EOS/FIM sentinels exactly like ``fim-coder eval``).
    ``hf``: a ``fim-coder eval`` ``eval_samples.jsonl``; ``field`` picks
    ``base_prediction`` or ``finetuned_prediction``.
    """
    if kind == "hf":
        return {i: r[f"{field}_prediction"] for i, r in enumerate(read_jsonl(path))}

    from transformers import AutoTokenizer

    from fim_coder.evaluation.inference import clean_completion, cut_at_stop_ids
    from fim_coder.tokenizer import decode_preserving_whitespace

    tok = AutoTokenizer.from_pretrained(cfg.model.name)
    stop = {tok.eos_token_id, tok.pad_token_id} - {None}
    out = {}
    for rec in read_jsonl(path):
        ids, _ = cut_at_stop_ids(rec["tokens"], stop)
        text = decode_preserving_whitespace(tok, ids, skip_special_tokens=False)
        out[rec["index"]] = clean_completion(text, cfg.model.fim_tokens, tok.eos_token)
    return out


def _rows(prompts: list[dict], preds: dict, prefix: str) -> list[dict]:
    from fim_coder.evaluation.metrics import score as score_one

    rows = []
    for p in prompts:
        row = {"span_type": p["span_type"]}
        scores = score_one(preds[p["index"]], p["ground_truth"])
        row |= {f"{prefix}_{k}": v for k, v in scores.items()}
        rows.append(row)
    return rows


def score(
    prompts: list[dict],
    preds: dict,
    name: str,
    *,
    ref: dict | None = None,
    ref_name: str | None = None,
    limit: int = 0,
) -> dict:
    """Metrics (with bootstrap CIs) for one format, optionally paired against a reference."""
    from fim_coder.evaluation.metrics import aggregate_scores

    prompts = [p for p in prompts if p["index"] in preds]
    if limit:
        prompts = prompts[:limit]
    rows = _rows(prompts, preds, "base")
    agg = aggregate_scores(rows)
    result = {
        "format": name,
        "num_samples": len(prompts),
        "metrics": {k: agg[k] for k in ("overall", "by_group", "by_span_type", "ci")},
    }
    if ref is not None:
        paired = [
            a | {"finetuned_" + k[5:]: v for k, v in b.items() if k.startswith("base_")}
            for a, b in zip(_rows(prompts, ref, "base"), rows, strict=True)
        ]
        pagg = aggregate_scores(paired)
        result["vs_reference"] = {
            "reference": ref_name,
            "identical_predictions": sum(ref[p["index"]] == preds[p["index"]] for p in prompts),
            "delta": pagg["overall"]["delta"],
            "delta_ci95": pagg["overall"]["ci95"]["delta"],
        }
    return result


# --- summary -------------------------------------------------------------------------------


def read_gguf_tokenizer(path: Path, llama_cpp_dir: Path, fim_texts: list[str]) -> dict:
    """Tokenizer facts read from the GGUF itself (via llama.cpp's gguf-py)."""
    gguf_py = str(Path(llama_cpp_dir) / "gguf-py")
    if gguf_py not in sys.path:
        sys.path.insert(0, gguf_py)
    from gguf import GGUFReader

    reader = GGUFReader(str(path))

    def field(key: str) -> Any:
        f = reader.fields.get(key)
        return None if f is None else f.contents()

    tokens = field("tokenizer.ggml.tokens")
    types = field("tokenizer.ggml.token_type")
    fim = {}
    for text in fim_texts:
        idx = tokens.index(text) if text in tokens else None
        fim[text] = {"id": idx, "type": types[idx] if idx is not None else None}
    return {
        "fim": fim,
        "add_bos_token": field("tokenizer.ggml.add_bos_token"),
        "bos_token_id": field("tokenizer.ggml.bos_token_id"),
        "eos_token_id": field("tokenizer.ggml.eos_token_id"),
        "pre_tokenizer": field("tokenizer.ggml.pre"),
    }


def _git_commit(repo_dir: Path) -> str | None:
    try:
        return subprocess.run(
            ["git", "-C", str(repo_dir), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def summarize(
    cfg: HarnessConfig,
    work_dir: Path,
    ggufs: list[tuple[str, Path, str]],
    *,
    adapter: Path,
    adapter_step: int,
    adapter_hf_repo: str,
    hf_repo: str,
    llama_cpp_dir: Path,
    llama_cpp_build: str,
    reference_eval: Path,
    reference_score: str = "score-merged-bf16.json",
    server_slots: int = 16,
    server_ctx: int = 73728,
    read_tokenizer=read_gguf_tokenizer,
) -> dict:
    """Assemble the GGUF eval summary from the artifacts written by the other commands.

    ``ggufs`` is ``[(format, local_path, uploaded_name), ...]`` in report order.
    """
    from transformers import AutoTokenizer

    from fim_coder.evaluation.metrics import CI_SEED, N_BOOT

    work_dir = Path(work_dir)
    ev, model = cfg.evaluation, cfg.model
    t = model.fim_tokens
    fim_texts = [t.begin, t.hole, t.end]
    ref_score = json.loads((work_dir / reference_score).read_text(encoding="utf-8"))
    test_path = Path(cfg.datagen.output_dir) / cfg.repo.name / "test.jsonl"
    total = len(read_jsonl(test_path))
    n = ref_score["num_samples"]

    hf_tok = AutoTokenizer.from_pretrained(model.name)
    infos = {fmt: read_tokenizer(path, llama_cpp_dir, fim_texts) for fmt, path, _ in ggufs}
    first = next(iter(infos.values()))
    shared = ("add_bos_token", "bos_token_id", "eos_token_id", "pre_tokenizer")
    for fmt, info in infos.items():
        if any(info[k] != first[k] for k in shared) or info["fim"] != first["fim"]:
            raise ValueError(f"{fmt} tokenizer metadata differs from the other GGUFs")
    fim_ok = all(
        info["fim"][text]["id"] == hf_tok.convert_tokens_to_ids(text)
        and info["fim"][text]["type"] == CONTROL_TOKEN_TYPE
        for info in infos.values()
        for text in fim_texts
    )
    ref_eval = json.loads(Path(reference_eval).read_text(encoding="utf-8"))
    ref_ft = ref_eval["metrics"]["overall"]["finetuned"]
    q = cfg.quantization
    ref_base = "4-bit" if q.load_in_4bit else q.compute_dtype

    formats: dict[str, dict] = {
        ref_score["format"]: {
            "file": None,
            "uploaded": False,
            "num_samples": n,
            "metrics": ref_score["metrics"],
            "vs_reference": ref_score.get("vs_reference"),
        }
    }
    tokchecks = {}
    for fmt, path, upload_name in ggufs:
        s = json.loads((work_dir / f"score-{fmt}.json").read_text(encoding="utf-8"))
        stops = collections.Counter(
            r["stop_type"] for r in read_jsonl(work_dir / f"preds-{fmt}.jsonl")
        )
        tc = json.loads((work_dir / f"tokcheck-{fmt}.json").read_text(encoding="utf-8"))
        tokchecks[fmt] = f"{tc['identical']}/{tc['prompts']}"
        formats[fmt] = {
            "file": upload_name,
            "size_bytes": Path(path).stat().st_size,
            "sha256": file_sha256(path),
            "stop_types": dict(stops),
            "num_samples": s["num_samples"],
            "metrics": s["metrics"],
            "vs_reference": s.get("vs_reference"),
        }

    held_out = f"{test_path.as_posix()} " + (
        "(full held-out set)" if n == total else f"(first {n} of {total})"
    )
    return {
        "repo": cfg.repo.name,
        "base_model": model.name,
        "adapter": {
            "path": str(adapter),
            "step": adapter_step,
            "hf_repo": adapter_hf_repo,
            "adapter_model_sha256": file_sha256(Path(adapter) / "adapter_model.safetensors"),
        },
        "merge": (
            f"fim-coder export: unquantized base in {q.compute_dtype} + "
            "PeftModel.merge_and_unload(), saved as safetensors (not uploaded)"
        ),
        "llama_cpp": {
            "commit": _git_commit(llama_cpp_dir),
            "build": llama_cpp_build,
            "conversion": "convert_hf_to_gguf.py --outtype f16 -> llama-quantize",
        },
        "hf_repo": hf_repo,
        "eval": {
            "dataset": held_out,
            "num_samples": n,
            "full_held_out": n == total,
            "prompting": (
                "fim_coder eval prompt formatting, prompts budgeted to max_length - "
                f"max_new_tokens = {model.max_length - ev.max_new_tokens} tokens"
            ),
            "decoding": (
                f"greedy, max_new_tokens {ev.max_new_tokens}, stop at EOS; completions cleaned at "
                "FIM sentinels/EOS (fim_coder.evaluation.inference.clean_completion)"
            ),
            "engines": {
                ref_score["format"]: (
                    f"HF transformers {version('transformers')} (fim-coder eval, batch "
                    f"{ev.batch_size}, no adapter attached)"
                ),
                "gguf": (
                    f"llama-server ({server_slots} parallel slots, "
                    f"{server_ctx // server_slots} ctx/slot), prompts sent as text "
                    "and tokenized by the GGUF tokenizer"
                ),
            },
            "ci": f"95% paired percentile bootstrap over samples ({N_BOOT} resamples, seed {CI_SEED})",
            "note": NOTE,
        },
        "tokenizer_checks": {
            "fim_tokens": {text: first["fim"][text]["id"] for text in fim_texts},
            "fim_tokens_present_as_control_tokens_with_hf_ids": fim_ok,
            "add_bos_token": first["add_bos_token"],
            "bos_token_id": first["bos_token_id"],
            "eos_token_id": first["eos_token_id"],
            "pre_tokenizer": first["pre_tokenizer"],
            "llama_cpp_tokenization_identical_to_hf": tokchecks,
        },
        "reference_adapter_eval": {
            "source": f"{Path(reference_eval).as_posix()} (adapter on {ref_base} base)",
            "exact_match": ref_ft["exact_match"],
            "edit_similarity": ref_ft["edit_similarity"],
        },
        "formats": formats,
    }


# --- CLI -----------------------------------------------------------------------------------


def _parse_gguf(spec: str) -> tuple[str, Path, str]:
    fmt, _, rest = spec.partition("=")
    path, _, upload_name = rest.partition(":")
    if not fmt or not path:
        raise argparse.ArgumentTypeError("expected FORMAT=LOCAL_PATH[:UPLOADED_NAME]")
    return fmt, Path(path), upload_name or Path(path).name


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m fim_coder.evaluation.gguf_eval")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("prepare", help="write held-out prompts + HF token ids")
    p.add_argument("--config", required=True)
    p.add_argument("--out", required=True)

    p = sub.add_parser("reference-config", help="config for the merged-model fim-coder eval")
    p.add_argument("--config", required=True)
    p.add_argument("--merged", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--out", required=True)

    p = sub.add_parser("tokcheck", help="compare llama-server tokenization with HF ids")
    p.add_argument("--prompts", required=True)
    p.add_argument("--server", required=True)
    p.add_argument("--out", required=True)

    p = sub.add_parser("generate", help="greedy completions from llama-server (resumable)")
    p.add_argument("--prompts", required=True)
    p.add_argument("--server", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--max-new-tokens", type=int, default=256)
    p.add_argument("--limit", type=int, default=0)

    p = sub.add_parser("score", help="score one format, optionally paired with a reference")
    p.add_argument("--config", required=True)
    p.add_argument("--prompts", required=True)
    p.add_argument("--kind", choices=["gguf", "hf"], required=True)
    p.add_argument("--preds", required=True)
    p.add_argument("--field", choices=["base", "finetuned"], default="base")
    p.add_argument("--name", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--ref-kind", choices=["gguf", "hf"])
    p.add_argument("--ref-preds")
    p.add_argument("--ref-field", choices=["base", "finetuned"], default="base")
    p.add_argument("--ref-name")

    p = sub.add_parser("summarize", help="assemble gguf_eval_summary.json")
    p.add_argument("--config", required=True)
    p.add_argument("--work-dir", required=True)
    p.add_argument("--gguf", action="append", type=_parse_gguf, required=True)
    p.add_argument("--adapter", required=True)
    p.add_argument("--adapter-step", type=int, required=True)
    p.add_argument("--adapter-hf-repo", required=True)
    p.add_argument("--hf-repo", required=True)
    p.add_argument("--llama-cpp-dir", default=os.environ.get("LLAMA_CPP_DIR"))
    p.add_argument("--llama-cpp-build", default="")
    p.add_argument("--reference-eval", default=None)
    p.add_argument("--reference-score", default="score-merged-bf16.json")
    p.add_argument("--server-slots", type=int, default=16, help="llama-server -np")
    p.add_argument("--server-ctx", type=int, default=73728, help="llama-server -c (total)")
    p.add_argument("--out", required=True)

    args = ap.parse_args(argv)
    if args.cmd == "prepare":
        n = prepare(load_config(args.config), Path(args.out))
        print(f"wrote {n} prompts to {args.out}")
    elif args.cmd == "reference-config":
        import yaml

        raw = reference_config(load_config(args.config), Path(args.merged), Path(args.output_dir))
        Path(args.out).write_text(
            yaml.safe_dump(raw, allow_unicode=True, sort_keys=False), encoding="utf-8"
        )
        print(f"wrote {args.out}; run: fim-coder eval --config {args.out}")
    elif args.cmd == "tokcheck":
        res = tokcheck(read_jsonl(Path(args.prompts)), args.server)
        _write_json(Path(args.out), res)
        print(f"{res['identical']}/{res['prompts']} prompts tokenize identically")
    elif args.cmd == "generate":
        prompts = read_jsonl(Path(args.prompts))
        if args.limit:
            prompts = prompts[: args.limit]
        generate(
            prompts,
            args.server,
            Path(args.out),
            workers=args.workers,
            max_new_tokens=args.max_new_tokens,
            log=lambda m: print(m, flush=True),
        )
    elif args.cmd == "score":
        cfg = load_config(args.config)
        prompts = read_jsonl(Path(args.prompts))
        preds = load_predictions(cfg, args.kind, Path(args.preds), args.field)
        ref = None
        if args.ref_preds:
            ref = load_predictions(cfg, args.ref_kind, Path(args.ref_preds), args.ref_field)
        res = score(prompts, preds, args.name, ref=ref, ref_name=args.ref_name, limit=args.limit)
        _write_json(Path(args.out), res)
        o = res["metrics"]["overall"]["base"]
        print(
            f"{args.name}: n={res['num_samples']} EM={o['exact_match']:.4f} "
            f"EditSim={o['edit_similarity']:.4f}"
        )
    elif args.cmd == "summarize":
        if not args.llama_cpp_dir:
            ap.error("--llama-cpp-dir (or LLAMA_CPP_DIR) is required")
        cfg = load_config(args.config)
        reference_eval = args.reference_eval or str(
            Path(cfg.evaluation.output_dir) / cfg.repo.name / "eval_summary.json"
        )
        res = summarize(
            cfg,
            Path(args.work_dir),
            args.gguf,
            adapter=Path(args.adapter),
            adapter_step=args.adapter_step,
            adapter_hf_repo=args.adapter_hf_repo,
            hf_repo=args.hf_repo,
            llama_cpp_dir=Path(args.llama_cpp_dir),
            llama_cpp_build=args.llama_cpp_build,
            reference_eval=Path(reference_eval),
            reference_score=args.reference_score,
            server_slots=args.server_slots,
            server_ctx=args.server_ctx,
        )
        _write_json(Path(args.out), res)
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
