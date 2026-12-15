import os
import subprocess
import sys
from pathlib import Path

import pytest

from fim_coder import export
from fim_coder.config import HarnessConfig
from fim_coder.export import gguf
from fim_coder.export.ollama import render_modelfile, write_modelfile

TOKENS = {
    "deepseek": {"begin": "<｜fim▁begin｜>", "hole": "<｜fim▁hole｜>", "end": "<｜fim▁end｜>"},
    "qwen": {"begin": "<|fim_prefix|>", "hole": "<|fim_suffix|>", "end": "<|fim_middle|>"},
}


def make_cfg(tmp_path: Path, style="deepseek", quantization="q5_k_m", **serving) -> HarnessConfig:
    return HarnessConfig.model_validate(
        {
            "repo": {"name": "toy", "local_path": str(tmp_path), "language": "rust"},
            "model": {
                "name": "some/model",
                "fim_style": style,
                "fim_tokens": TOKENS[style],
                "max_length": 2048,
            },
            "training": {"runs_dir": str(tmp_path / "runs")},
            "export": {
                "quantization": quantization,
                "ollama_model_name": "toy-fim",
                "output_dir": str(tmp_path / "exports"),
            },
            "serving": serving,
        }
    )


# --- Modelfile ------------------------------------------------------------------------


@pytest.mark.parametrize("style", ["deepseek", "qwen"])
def test_render_modelfile(tmp_path, style):
    t = TOKENS[style]
    text = render_modelfile("toy-fim-q5_k_m.gguf", make_cfg(tmp_path, style))
    lines = text.splitlines()
    assert lines[0] == "FROM ./toy-fim-q5_k_m.gguf"
    template = (
        f"{{{{ if .Suffix }}}}{t['begin']}{{{{ .Prompt }}}}{t['hole']}{{{{ .Suffix }}}}"
        f"{t['end']}{{{{ else }}}}{{{{ .Prompt }}}}{{{{ end }}}}"
    )
    assert f'TEMPLATE """{template}"""' in lines
    assert "PARAMETER temperature 0.2" in lines
    assert "PARAMETER num_ctx 2048" in lines
    assert "PARAMETER num_predict 128" in lines
    assert [line for line in lines if line.startswith("PARAMETER stop")] == [
        f'PARAMETER stop "{t["begin"]}"',
        f'PARAMETER stop "{t["hole"]}"',
        f'PARAMETER stop "{t["end"]}"',
    ]
    assert text.endswith("\n")


def test_write_modelfile_next_to_gguf(tmp_path):
    gguf_path = tmp_path / "out" / "toy-fim-q5_k_m.gguf"
    gguf_path.parent.mkdir()
    path = write_modelfile(gguf_path, make_cfg(tmp_path))
    assert path == gguf_path.parent / "Modelfile"
    assert path.read_text(encoding="utf-8").startswith("FROM ./toy-fim-q5_k_m.gguf\n")


# --- llama.cpp discovery and GGUF conversion ----------------------------------------------


def fake_llama_cpp(root: Path, quantize_rel="build/bin/llama-quantize") -> Path:
    (root / "convert_hf_to_gguf.py").parent.mkdir(parents=True, exist_ok=True)
    (root / "convert_hf_to_gguf.py").write_text("# fake\n", encoding="utf-8")
    quantize = root / quantize_rel
    quantize.parent.mkdir(parents=True, exist_ok=True)
    quantize.write_text("#!/bin/sh\n", encoding="utf-8")
    quantize.chmod(0o755)
    return root


@pytest.fixture
def recorded_runs(monkeypatch):
    calls = []

    def fake_run(cmd, check):
        assert check is True
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(gguf.subprocess, "run", fake_run)
    return calls


def test_convert_to_gguf_invocations(tmp_path, monkeypatch, recorded_runs):
    root = fake_llama_cpp(tmp_path / "llama.cpp")
    monkeypatch.setenv("LLAMA_CPP_DIR", str(root))
    merged, out = tmp_path / "merged", tmp_path / "out"

    (result,) = gguf.convert_to_gguf(merged, out, "toy-fim", "q4_k_m")

    f16 = out / "toy-fim-f16.gguf"
    assert result == out / "toy-fim-q4_k_m.gguf"
    assert recorded_runs == [
        [
            sys.executable,
            str(root / "convert_hf_to_gguf.py"),
            str(merged),
            "--outfile",
            str(f16),
            "--outtype",
            "f16",
        ],
        [str(root / "build/bin/llama-quantize"), str(f16), str(result), "Q4_K_M"],
    ]
    assert out.is_dir()


def test_convert_once_quantize_each(tmp_path, monkeypatch, recorded_runs):
    root = fake_llama_cpp(tmp_path / "llama.cpp")
    monkeypatch.setenv("LLAMA_CPP_DIR", str(root))
    out = tmp_path / "out"
    f16 = out / "toy-fim-f16.gguf"

    result = gguf.convert_to_gguf(tmp_path / "merged", out, "toy-fim", ["q4_k_m", "q8_0"])

    assert result == [out / "toy-fim-q4_k_m.gguf", out / "toy-fim-q8_0.gguf"]
    assert [cmd[1].endswith("convert_hf_to_gguf.py") for cmd in recorded_runs] == [
        True,
        False,
        False,
    ]
    assert recorded_runs[1:] == [
        [str(root / "build/bin/llama-quantize"), str(f16), str(result[0]), "Q4_K_M"],
        [str(root / "build/bin/llama-quantize"), str(f16), str(result[1]), "Q8_0"],
    ]


def test_convert_requires_a_quantization(tmp_path, monkeypatch, recorded_runs):
    monkeypatch.setenv("LLAMA_CPP_DIR", str(fake_llama_cpp(tmp_path / "lc")))
    with pytest.raises(ValueError, match="at least one"):
        gguf.convert_to_gguf(tmp_path / "m", tmp_path / "o", "x", [])
    assert recorded_runs == []


@pytest.mark.parametrize("quant", ["q5_k_m", "q8_0"])
def test_quantization_type_is_uppercased(tmp_path, monkeypatch, recorded_runs, quant):
    monkeypatch.setenv("LLAMA_CPP_DIR", str(fake_llama_cpp(tmp_path / "lc", "llama-quantize")))
    gguf.convert_to_gguf(tmp_path / "m", tmp_path / "o", "x", quant)
    assert recorded_runs[-1][-1] == quant.upper()


def test_llama_cpp_found_on_path(tmp_path, monkeypatch):
    bin_dir = fake_llama_cpp(tmp_path / "bin", "llama-quantize")
    (bin_dir / "convert_hf_to_gguf.py").chmod(0o755)
    monkeypatch.delenv("LLAMA_CPP_DIR", raising=False)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    assert gguf.find_llama_cpp() == (bin_dir / "convert_hf_to_gguf.py", bin_dir / "llama-quantize")


def test_missing_llama_cpp_raises_with_setup_hint(tmp_path, monkeypatch):
    monkeypatch.setenv("LLAMA_CPP_DIR", str(tmp_path / "empty"))
    with pytest.raises(RuntimeError, match="LLAMA_CPP_DIR") as exc:
        gguf.convert_to_gguf(tmp_path, tmp_path / "o", "x", "q4_k_m")
    assert "convert_hf_to_gguf.py" in str(exc.value) and "llama-quantize" in str(exc.value)

    monkeypatch.delenv("LLAMA_CPP_DIR")
    monkeypatch.setenv("PATH", str(tmp_path / "nothing-here"))
    with pytest.raises(RuntimeError, match="missing"):
        gguf.find_llama_cpp()


# --- export.run with mocked merge / conversion -----------------------------------------------


@pytest.fixture
def mocked_export(monkeypatch):
    calls = {}

    def fake_merge(cfg, adapter_path, merged_dir):
        calls["merge"] = (adapter_path, merged_dir)
        merged_dir.mkdir(parents=True)
        return merged_dir

    def fake_convert(merged_dir, out_dir, model_name, quantizations):
        calls["convert"] = (merged_dir, out_dir, model_name, list(quantizations))
        paths = [out_dir / f"{model_name}-{q}.gguf" for q in quantizations]
        for path in paths:
            path.write_bytes(b"GGUF")
        return paths

    monkeypatch.setattr(export, "merge_adapter", fake_merge)
    monkeypatch.setattr(export, "convert_to_gguf", fake_convert)
    monkeypatch.setattr(export, "find_llama_cpp", lambda: (Path("c"), Path("q")))
    return calls


def test_export_run_writes_modelfile(tmp_path, mocked_export, capsys):
    adapter = tmp_path / "runs/toy/20260101-000000/adapter"
    adapter.mkdir(parents=True)
    cfg = make_cfg(tmp_path)

    export_dir = export.run(cfg)

    assert export_dir == tmp_path / "exports/toy"
    assert mocked_export["merge"] == (adapter, export_dir / "merged")
    assert mocked_export["convert"] == (export_dir / "merged", export_dir, "toy-fim", ["q5_k_m"])
    for name in ("Modelfile", "Modelfile.q5_k_m"):
        text = (export_dir / name).read_text(encoding="utf-8")
        assert text.startswith("FROM ./toy-fim-q5_k_m.gguf\n")
    out = capsys.readouterr().out
    assert f"ollama create toy-fim:q5_k_m -f {export_dir / 'Modelfile.q5_k_m'}" in out


def test_export_run_multiple_quantizations(tmp_path, mocked_export, capsys):
    (tmp_path / "runs/toy/20260101-000000/adapter").mkdir(parents=True)
    export_dir = export.run(make_cfg(tmp_path, quantization=["q4_k_m", "q8_0"]))

    assert mocked_export["convert"][3] == ["q4_k_m", "q8_0"]

    def first(name: str) -> str:
        return (export_dir / name).read_text(encoding="utf-8").splitlines()[0]

    assert first("Modelfile") == "FROM ./toy-fim-q4_k_m.gguf"  # primary = first listed
    assert first("Modelfile.q4_k_m") == "FROM ./toy-fim-q4_k_m.gguf"
    assert first("Modelfile.q8_0") == "FROM ./toy-fim-q8_0.gguf"
    out = capsys.readouterr().out
    assert f"ollama create toy-fim:q4_k_m -f {export_dir / 'Modelfile.q4_k_m'}" in out
    assert f"ollama create toy-fim:q8_0 -f {export_dir / 'Modelfile.q8_0'}" in out


def test_export_fails_fast_without_sentencepiece(tmp_path, mocked_export, monkeypatch):
    (tmp_path / "runs/toy/r/adapter").mkdir(parents=True)
    real_find_spec = export.importlib.util.find_spec
    monkeypatch.setattr(
        export.importlib.util,
        "find_spec",
        lambda name, *a: None if name == "sentencepiece" else real_find_spec(name, *a),
    )
    with pytest.raises(RuntimeError, match="sentencepiece"):
        export.run(make_cfg(tmp_path))
    assert "merge" not in mocked_export


def test_sentencepiece_is_installed():
    # declared in pyproject because llama.cpp's converter imports it even for BPE vocabs
    assert export.importlib.util.find_spec("sentencepiece") is not None


def test_export_run_uses_explicit_adapter_path(tmp_path, mocked_export):
    adapter = tmp_path / "my-adapter"
    adapter.mkdir()
    export.run(make_cfg(tmp_path, adapter_path=str(adapter)))
    assert mocked_export["merge"][0] == adapter


def test_export_run_without_adapter(tmp_path, mocked_export):
    with pytest.raises(FileNotFoundError, match="fim-coder train"):
        export.run(make_cfg(tmp_path))
    assert "merge" not in mocked_export


def test_export_fails_fast_without_llama_cpp(tmp_path, mocked_export, monkeypatch):
    (tmp_path / "runs/toy/r/adapter").mkdir(parents=True)

    def missing():
        raise RuntimeError("missing llama-quantize")

    monkeypatch.setattr(export, "find_llama_cpp", missing)
    with pytest.raises(RuntimeError, match="llama-quantize"):
        export.run(make_cfg(tmp_path))
    assert "merge" not in mocked_export  # never started the slow merge


# --- real tiny-model merge (CPU, offline) -----------------------------------------------------

MERGE_CHECK = """
import sys, torch
from pathlib import Path
from peft import PeftModel
from transformers import AutoModelForCausalLM
from fim_coder.config import load_config
from fim_coder.export.merge import merge_adapter

cfg = load_config(sys.argv[1])
adapter, merged_dir = Path(sys.argv[2]), Path(sys.argv[3])
merge_adapter(cfg, adapter, merged_dir)

ids = torch.tensor([[1, 5, 9, 12, 7]])
base = AutoModelForCausalLM.from_pretrained(cfg.model.name)
with torch.no_grad():
    plain = base(ids).logits
    expected = PeftModel.from_pretrained(base, str(adapter)).eval()(ids).logits
    merged = AutoModelForCausalLM.from_pretrained(merged_dir)(ids).logits
assert not torch.allclose(plain, expected, atol=1e-4), "adapter had no effect"
assert torch.allclose(merged, expected, atol=1e-4), (merged - expected).abs().max()
print("merged logits match adapter model")
"""


def test_tiny_merge_matches_adapter_cpu_smoke(tmp_path, tiny_model_dir, cpu_env):
    import yaml
    from conftest import build_tiny_adapter

    adapter = build_tiny_adapter(tiny_model_dir, tmp_path / "adapter")
    raw = make_cfg(tmp_path, "qwen").model_dump(mode="json")
    raw["model"]["name"] = str(tiny_model_dir)
    raw["model"]["max_length"] = 128
    raw["quantization"].update(load_in_4bit=False, compute_dtype="float32")
    config_path = tmp_path / "tiny.yaml"
    config_path.write_text(yaml.safe_dump(raw, allow_unicode=True), encoding="utf-8")
    merged_dir = tmp_path / "merged"

    proc = subprocess.run(
        [sys.executable, "-c", MERGE_CHECK, str(config_path), str(adapter), str(merged_dir)],
        env=cpu_env,
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "merged logits match adapter model" in proc.stdout
    assert list(merged_dir.glob("*.safetensors"))
    assert (merged_dir / "tokenizer.json").is_file()
    assert not (merged_dir / "adapter_config.json").exists()
