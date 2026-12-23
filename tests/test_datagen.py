import json
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

from fim_coder.cli import main
from fim_coder.config import HarnessConfig, RepoConfig
from fim_coder.datagen import run as run_datagen
from fim_coder.datagen.fim import budget_fim_example, budget_fim_prompt, format_fim
from fim_coder.datagen.ndjson import load_ndjson
from fim_coder.datagen.pipeline import carve_val_split, generate, split_files
from fim_coder.datagen.python_ast import extract_nodes, extract_repo
from fim_coder.datagen.repo import resolve_repo
from fim_coder.datagen.rust_ast import ensure_binary, run_rust_extractor

FIM_TOKENS = {
    "deepseek": {"begin": "<｜fim▁begin｜>", "hole": "<｜fim▁hole｜>", "end": "<｜fim▁end｜>"},
    "qwen": {"begin": "<|fim_prefix|>", "hole": "<|fim_suffix|>", "end": "<|fim_middle|>"},
}

PY_MODULE = '''"""Module {i}."""

import os
from collections import OrderedDict

LIMIT_{i} = {i} * 10


def helper_{i}(value, scale=2):
    """Scale a value and clamp it to the module limit."""
    result = value * scale
    if result > LIMIT_{i}:
        result = LIMIT_{i}
    return result


class Store{i}:
    """A tiny ordered key-value store."""

    def __init__(self):
        self.items = OrderedDict()
        self.path = os.path.join("data", "store_{i}")

    def put(self, key, value):
        self.items[key] = helper_{i}(value)
        return len(self.items)

    def get(self, key, default=None):
        return self.items.get(key, default)
'''

RS_MODULE = """use std::collections::HashMap;

pub const LIMIT_{i}: usize = {i};

pub struct Cache{i} {{
    entries: HashMap<String, usize>,
}}

impl Cache{i} {{
    pub fn new() -> Self {{
        Self {{ entries: HashMap::new() }}
    }}

    pub fn insert(&mut self, key: &str, value: usize) -> Option<usize> {{
        self.entries.insert(key.to_string(), value.min(LIMIT_{i}))
    }}
}}

pub fn total_{i}(cache: &Cache{i}) -> usize {{
    cache.entries.values().sum()
}}
"""


def make_python_repo(root: Path, n: int = 12) -> Path:
    for i in range(n):
        path = root / f"pkg/mod_{i:02}.py"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(PY_MODULE.format(i=i), encoding="utf-8")
    return root


def make_rust_repo(root: Path, n: int = 12) -> Path:
    for i in range(n):
        path = root / f"crates/c{i:02}/src/lib.rs"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(RS_MODULE.format(i=i), encoding="utf-8")
    return root


def make_cfg(
    repo: Path, out: Path, language="python", style="deepseek", **datagen
) -> HarnessConfig:
    return HarnessConfig.model_validate(
        {
            "repo": {"name": "toy", "local_path": str(repo), "language": language},
            "model": {"name": "some/model", "fim_style": style, "fim_tokens": FIM_TOKENS[style]},
            "datagen": {"output_dir": str(out), "train_split": 0.75, **datagen},
        }
    )


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


@pytest.fixture
def py_dataset(tmp_path):
    repo = make_python_repo(tmp_path / "repo")
    cfg = make_cfg(repo, tmp_path / "data")
    manifest_path = run_datagen(cfg)
    out = manifest_path.parent
    return {
        "repo": repo,
        "out": out,
        "manifest": json.loads(manifest_path.read_text(encoding="utf-8")),
        "train": read_jsonl(out / "train.jsonl"),
        "test": read_jsonl(out / "test.jsonl"),
        "code": {r["path"]: r["code"] for r in load_ndjson(out / "ast.ndjson")},
    }


# --- Python AST extractor -------------------------------------------------------


def test_python_extract_nodes_kinds_and_lines():
    code = PY_MODULE.format(i=1)
    nodes = {(n["kind"], n["name"]): (n["start_line"], n["end_line"]) for n in extract_nodes(code)}
    assert nodes[("import", "os")] == (3, 3)
    assert nodes[("import", "collections")] == (4, 4)
    assert nodes[("assign", "LIMIT_1")] == (6, 6)
    assert nodes[("function", "helper_1")] == (9, 14)
    assert nodes[("class", "Store1")] == (17, 29)
    assert nodes[("method", "__init__")] == (20, 22)
    assert nodes[("method", "get")] == (28, 29)


def test_python_decorators_are_part_of_the_span():
    nodes = extract_nodes("@property\n@other\ndef f():\n    return 1\n")
    assert nodes == [{"kind": "function", "name": "f", "start_line": 1, "end_line": 4}]


def test_python_extractor_excludes_and_skips_bad_files(tmp_path):
    make_python_repo(tmp_path, n=3)
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests/test_x.py").write_text("def test_x():\n    pass\n", encoding="utf-8")
    (tmp_path / "pkg/broken.py").write_text("def broken(:\n", encoding="utf-8")
    (tmp_path / "pkg/latin1.py").write_bytes(b"x = '\xe9'\n")
    (tmp_path / ".venv/lib").mkdir(parents=True)
    (tmp_path / ".venv/lib/site.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / "pkg/__pycache__").mkdir()
    (tmp_path / "pkg/__pycache__/c.py").write_text("x = 1\n", encoding="utf-8")

    records, skipped = extract_repo(tmp_path, ["**/tests/**"])
    paths = [r["path"] for r in records]
    assert paths == ["pkg/mod_00.py", "pkg/mod_01.py", "pkg/mod_02.py"]
    assert skipped == 2
    assert set(records[0]) == {"path", "code", "nodes"}


# --- Rust AST extractor (subprocess) ---------------------------------------------


def _need_rust():
    try:
        ensure_binary()
    except RuntimeError as exc:
        pytest.skip(str(exc))


def test_rust_extractor_ndjson_and_excludes(tmp_path):
    _need_rust()
    repo = make_rust_repo(tmp_path / "repo", n=3)
    (repo / "crates/c00/tests").mkdir()
    (repo / "crates/c00/tests/it.rs").write_text("fn it() {}\n", encoding="utf-8")
    (repo / "crates/c01/src/bad.rs").write_text("fn bad( {\n", encoding="utf-8")

    out = tmp_path / "ast.ndjson"
    summary = run_rust_extractor(repo, out, ["**/tests/**"])
    records = load_ndjson(out)

    assert [r["path"] for r in records] == [f"crates/c{i:02}/src/lib.rs" for i in range(3)]
    assert "parsed 3 files, skipped 1" in summary
    kinds = {(n["kind"], n["name"]) for n in records[0]["nodes"]}
    assert {
        ("use", "std::collections::HashMap"),
        ("struct", "Cache0"),
        ("impl", "Cache0"),
        ("function", "new"),
        ("function", "total_0"),
        ("const", "LIMIT_0"),
    } <= kinds
    assert records[0]["code"] == RS_MODULE.format(i=0)


def test_rust_end_to_end_datagen(tmp_path):
    _need_rust()
    repo = make_rust_repo(tmp_path / "repo")
    manifest = json.loads(run_datagen(make_cfg(repo, tmp_path / "data", "rust")).read_text())
    types = set(manifest["span_type_counts"]["train"])
    assert {"ast:function", "random:single_line", "random:multi_line"} <= types
    assert manifest["language"] == "rust"


# --- Dataset invariants -----------------------------------------------------------


def test_prefix_middle_suffix_is_exact_substring(py_dataset):
    for sample in py_dataset["train"] + py_dataset["test"]:
        code = py_dataset["code"][sample["path"]]
        assert sample["prefix"] + sample["middle"] + sample["suffix"] in code
        assert len(sample["middle"]) >= 10


def test_multi_line_spans_start_on_non_blank_line(py_dataset):
    multi = [s for s in py_dataset["train"] if s["span_type"] == "random:multi_line"]
    assert multi
    for s in multi:
        assert "\n" in s["middle"]
        assert s["middle"].split("\n", 1)[0].strip()


def test_ast_random_ratio_is_balanced(py_dataset):
    m = py_dataset["manifest"]
    assert abs(m["ast_ratio_actual"] - 0.5) <= 0.02
    assert abs(m["random_ratio_actual"] - 0.5) <= 0.02
    types = {s["span_type"] for s in py_dataset["train"]}
    assert {"random:single_line", "random:multi_line"} <= types
    assert any(t.startswith("ast:") for t in types)
    assert {"ast:function", "ast:method", "ast:class"} & types


def test_ratio_follows_config(tmp_path):
    repo = make_python_repo(tmp_path / "repo")
    cfg = make_cfg(repo, tmp_path / "data", ast_ratio=0.75, random_ratio=0.25)
    manifest = json.loads(run_datagen(cfg).read_text())
    assert abs(manifest["ast_ratio_actual"] - 0.75) <= 0.03


def test_zero_file_leakage(py_dataset):
    train_paths = {s["path"] for s in py_dataset["train"]}
    test_paths = {s["path"] for s in py_dataset["test"]}
    assert train_paths and test_paths
    assert train_paths.isdisjoint(test_paths)


def test_split_has_test_file_and_is_disjoint():
    records = [{"path": f"f{i}.py", "code": "", "nodes": []} for i in range(5)]
    train, test = split_files(records, seed=1, train_split=0.99)
    assert len(test) == 1 and len(train) == 4
    assert {r["path"] for r in train}.isdisjoint(r["path"] for r in test)
    assert split_files(records[:1], seed=1, train_split=0.5) == (records[:1], [])


def test_manifest_fields(py_dataset):
    m = py_dataset["manifest"]
    assert m["repo"] == "toy" and m["language"] == "python" and m["seed"] == 42
    assert m["train_files"] + m["test_files"] == 12
    assert m["train_samples"] == len(py_dataset["train"])
    assert m["test_samples"] == len(py_dataset["test"])
    assert set(m["span_type_counts"]) == {"train", "test"}
    assert (py_dataset["out"] / "ast.ndjson").is_file()


def test_same_seed_is_byte_identical(tmp_path):
    repo = make_python_repo(tmp_path / "repo")
    a = run_datagen(make_cfg(repo, tmp_path / "a")).parent
    b = run_datagen(make_cfg(repo, tmp_path / "b")).parent
    for name in ("train.jsonl", "test.jsonl", "manifest.json"):
        assert (a / name).read_bytes() == (b / name).read_bytes()


def test_different_seed_changes_output(tmp_path):
    repo = make_python_repo(tmp_path / "repo")
    a = run_datagen(make_cfg(repo, tmp_path / "a", seed=1)).parent
    b = run_datagen(make_cfg(repo, tmp_path / "b", seed=2)).parent
    assert (a / "train.jsonl").read_bytes() != (b / "train.jsonl").read_bytes()


def test_window_respects_chunk_size_and_span_ratio(tmp_path):
    repo = make_python_repo(tmp_path / "repo")
    cfg = make_cfg(repo, tmp_path / "data", chunk_sizes=[300], max_span_ratio=2)
    out = run_datagen(cfg).parent
    samples = read_jsonl(out / "train.jsonl")
    assert samples
    for s in samples:
        assert len(s["prefix"]) + len(s["middle"]) + len(s["suffix"]) <= 300
        assert len(s["middle"]) * 2 <= 300


# --- FIM formatting ---------------------------------------------------------------


@pytest.mark.parametrize("style", ["deepseek", "qwen"])
def test_fim_formatting(tmp_path, style):
    repo = make_python_repo(tmp_path / "repo", n=4)
    cfg = make_cfg(repo, tmp_path / "data", style=style)
    tok = cfg.model.fim_tokens
    assert format_fim("P", "M", "S", tok) == f"{tok.begin}P{tok.hole}S{tok.end}M"

    out = run_datagen(cfg).parent
    for s in read_jsonl(out / "train.jsonl"):
        assert s["text"] == f"{tok.begin}{s['prefix']}{tok.hole}{s['suffix']}{tok.end}{s['middle']}"
        assert list(s) == ["path", "span_type", "prefix", "suffix", "middle", "text"]


def test_generate_handles_empty_input(tmp_path):
    cfg = make_cfg(tmp_path, tmp_path / "data")
    manifest = generate([], cfg, tmp_path / "out")
    assert manifest["train_samples"] == manifest["test_samples"] == 0


def test_datagen_val_split_is_three_way_disjoint(tmp_path):
    repo = make_python_repo(tmp_path / "repo", n=12)
    cfg = make_cfg(repo, tmp_path / "data", train_split=0.75, val_split=0.25)
    manifest_path = run_datagen(cfg)
    out = manifest_path.parent
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    train_paths = {s["path"] for s in read_jsonl(out / "train.jsonl")}
    val_paths = {s["path"] for s in read_jsonl(out / "val.jsonl")}
    test_paths = {s["path"] for s in read_jsonl(out / "test.jsonl")}
    assert train_paths and val_paths and test_paths
    assert train_paths.isdisjoint(val_paths)
    assert train_paths.isdisjoint(test_paths)
    assert val_paths.isdisjoint(test_paths)
    assert manifest["train_files"] + manifest["val_files"] + manifest["test_files"] == 12
    assert set(manifest["span_type_counts"]) == {"train", "val", "test"}


def test_carve_val_split_leaves_test_untouched(py_dataset):
    out = py_dataset["out"]
    test_before = (out / "test.jsonl").read_bytes()
    orig_train_count = len(py_dataset["train"])

    summary = carve_val_split(out, n_files=2, seed=42)

    assert (out / "test.jsonl").read_bytes() == test_before
    assert summary["val_files"] == 2
    assert summary["train_samples"] + summary["val_samples"] == orig_train_count

    train_paths = {s["path"] for s in read_jsonl(out / "train.jsonl")}
    val_paths = {s["path"] for s in read_jsonl(out / "val.jsonl")}
    test_paths = {s["path"] for s in read_jsonl(out / "test.jsonl")}
    assert len(val_paths) == 2
    assert train_paths.isdisjoint(val_paths)
    assert val_paths.isdisjoint(test_paths)
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["val_files"] == 2
    assert manifest["val_samples"] == summary["val_samples"]
    assert set(manifest["span_type_counts"]) == {"train", "val", "test"}


class _CharTokenizer:
    """Minimal char-level tokenizer with 1-token BOS/EOS and FIM special tokens."""

    eos_token = "<eos>"

    def __init__(self, specials: list[str], *, add_bos: bool = True):
        self.add_bos = add_bos
        self.specials = list(dict.fromkeys([*specials, self.eos_token]))
        self._tok2id = {t: 1000 + i for i, t in enumerate(self.specials)}
        self._id2tok = {v: k for k, v in self._tok2id.items()}

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        ids = [999] if (add_special_tokens and self.add_bos) else []
        i = 0
        while i < len(text):
            matched = next((s for s in self.specials if text.startswith(s, i)), None)
            if matched is not None:
                ids.append(self._tok2id[matched])
                i += len(matched)
            else:
                ids.append(ord(text[i]))
                i += 1
        return ids

    def decode(
        self, ids, skip_special_tokens: bool = False, clean_up_tokenization_spaces: bool = False
    ) -> str:
        out = []
        for i in ids:
            if i == 999:
                continue
            if i in self._id2tok:
                if not skip_special_tokens:
                    out.append(self._id2tok[i])
            else:
                out.append(chr(i))
        return "".join(out)


def test_budget_fim_prompt_trims_outer_context_with_3_to_1_ratio():
    from fim_coder.config import FIMTokensConfig

    tokens = FIMTokensConfig(**FIM_TOKENS["deepseek"])
    tok = _CharTokenizer([tokens.begin, tokens.hole, tokens.end])
    # overhead = 1 (BOS) + 3 (FIM) = 4; max_prompt_tokens = 24 -> ctx_budget = 20 (15 prefix, 5 suffix)
    prefix = "0123456789ABCDEFGHIJKLMNOPQRST"  # 30 chars
    suffix = "abcdefghij0123456789"  # 20 chars

    prompt = budget_fim_prompt(prefix, suffix, tok, tokens, max_prompt_tokens=24)
    assert prompt == f"{tokens.begin}FGHIJKLMNOPQRST{tokens.hole}abcde{tokens.end}"
    assert len(tok.encode(prompt, add_special_tokens=True)) == 24


def test_budget_fim_prompt_redistributes_unused_share():
    from fim_coder.config import FIMTokensConfig

    tokens = FIMTokensConfig(**FIM_TOKENS["deepseek"])
    tok = _CharTokenizer([tokens.begin, tokens.hole, tokens.end])
    # ctx_budget = 20; suffix only needs 2 -> prefix gets 18 from the right end
    prefix = "0123456789ABCDEFGHIJKLMNOPQRST"
    suffix = "ab"
    prompt = budget_fim_prompt(prefix, suffix, tok, tokens, max_prompt_tokens=24)
    assert prompt == f"{tokens.begin}{prefix[-18:]}{tokens.hole}ab{tokens.end}"
    assert len(tok.encode(prompt, add_special_tokens=True)) == 24


def test_budget_fim_example_fits_middle_plus_eos_and_drops_oversized():
    from fim_coder.config import FIMTokensConfig

    tokens = FIMTokensConfig(**FIM_TOKENS["deepseek"])
    tok = _CharTokenizer([tokens.begin, tokens.hole, tokens.end])

    pair = budget_fim_example("A" * 50, "MID", "B" * 50, tok, tokens, max_length=20)
    assert pair is not None
    prompt, completion = pair
    assert completion == "MID<eos>"
    assert len(tok.encode(prompt + completion, add_special_tokens=True)) == 20
    # Drop when middle + eos + overhead (4 + 16 + 1 = 21) exceeds max_length (20)
    assert budget_fim_example("p", "X" * 16, "s", tok, tokens, max_length=20) is None


# --- CLI ----------------------------------------------------------------------------


def test_cli_datagen_end_to_end(tmp_path, capsys):
    repo = make_python_repo(tmp_path / "repo")
    config = tmp_path / "toy.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "repo": {"name": "toy", "local_path": str(repo), "language": "python"},
                "model": {"name": "m", "fim_style": "qwen", "fim_tokens": FIM_TOKENS["qwen"]},
                "datagen": {"output_dir": str(tmp_path / "data")},
            }
        ),
        encoding="utf-8",
    )
    assert main(["datagen", "--config", str(config)]) == 0
    out = tmp_path / "data" / "toy"
    for name in ("ast.ndjson", "train.jsonl", "test.jsonl", "manifest.json"):
        assert (out / name).is_file()
    assert "ast/random" in capsys.readouterr().out


def test_cli_datagen_missing_local_path_fails(tmp_path, capsys):
    config = tmp_path / "bad.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "repo": {"name": "x", "local_path": str(tmp_path / "nope"), "language": "python"},
                "model": {"name": "m", "fim_style": "qwen", "fim_tokens": FIM_TOKENS["qwen"]},
                "datagen": {"output_dir": str(tmp_path / "data")},
            }
        ),
        encoding="utf-8",
    )
    assert main(["datagen", "--config", str(config)]) == 1
    assert "does not exist" in capsys.readouterr().err


def test_resolve_repo_clones_url_and_reuses_checkout(tmp_path):
    if not shutil.which("git"):
        pytest.skip("git not installed")
    src = make_python_repo(tmp_path / "upstream", n=2)
    git = ["git", "-C", str(src), "-c", "user.name=t", "-c", "user.email=t@example.com"]
    subprocess.run([*git, "init", "-q", "-b", "trunk"], check=True)
    subprocess.run([*git, "add", "."], check=True)
    subprocess.run([*git, "commit", "-q", "-m", "init"], check=True)

    repo_cfg = RepoConfig(name="up", url=src.as_uri(), language="python", branch="trunk")
    dest = resolve_repo(repo_cfg, tmp_path / "work")
    assert dest == tmp_path / "work" / "repo"
    assert (dest / "pkg/mod_00.py").is_file()
    assert resolve_repo(repo_cfg, tmp_path / "work") == dest


def test_resolve_repo_pins_commit(tmp_path):
    if not shutil.which("git"):
        pytest.skip("git not installed")
    src = make_python_repo(tmp_path / "upstream", n=1)
    git = ["git", "-C", str(src), "-c", "user.name=t", "-c", "user.email=t@example.com"]
    subprocess.run([*git, "init", "-q", "-b", "trunk"], check=True)
    subprocess.run([*git, "add", "."], check=True)
    subprocess.run([*git, "commit", "-q", "-m", "first"], check=True)
    first = subprocess.check_output(["git", "-C", str(src), "rev-parse", "HEAD"], text=True).strip()
    (src / "pkg/mod_00.py").write_text("VALUE = 2\n", encoding="utf-8")
    subprocess.run([*git, "add", "."], check=True)
    subprocess.run([*git, "commit", "-q", "-m", "second"], check=True)

    repo_cfg = RepoConfig(
        name="up", url=src.as_uri(), language="python", branch="trunk", commit=first
    )
    dest = resolve_repo(repo_cfg, tmp_path / "work")
    head = subprocess.check_output(["git", "-C", str(dest), "rev-parse", "HEAD"], text=True).strip()
    assert head == first
    assert "VALUE = 2" not in (dest / "pkg/mod_00.py").read_text(encoding="utf-8")
    assert resolve_repo(repo_cfg, tmp_path / "work") == dest
