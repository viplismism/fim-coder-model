import json
import subprocess
import sys

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

from fim_coder import serving
from fim_coder.config import HarnessConfig
from fim_coder.serving.app import create_app
from fim_coder.serving.engine import CompletionEngine, Generation

QWEN = {"begin": "<|fim_prefix|>", "hole": "<|fim_suffix|>", "end": "<|fim_middle|>"}


def make_cfg(tmp_path, **serving_cfg) -> HarnessConfig:
    return HarnessConfig.model_validate(
        {
            "repo": {"name": "toy", "local_path": str(tmp_path), "language": "python"},
            "model": {"name": "some/model", "fim_style": "qwen", "fim_tokens": QWEN},
            "training": {"runs_dir": str(tmp_path / "runs")},
            "export": {"ollama_model_name": "toy-fim"},
            "serving": {"host": "127.0.0.1", "port": 8123, **serving_cfg},
        }
    )


class _FakeTokenizer:
    eos_token = "<eos>"

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        return [ord(c) for c in text]

    def decode(self, ids, **kwargs) -> str:
        return "".join(chr(i) for i in ids)


class FakeEngine(CompletionEngine):
    """Real ``complete()`` logic over canned raw generations (no model)."""

    def __init__(self, cfg, outputs):
        super().__init__(cfg)
        self.outputs = outputs
        self.seen = []

    def load(self):
        self.model, self.tokenizer, self.eos_token = "model", _FakeTokenizer(), "<eos>"

    def _generate(self, text, *, max_tokens, temperature):
        self.seen.append({"text": text, "max_tokens": max_tokens, "temperature": temperature})
        raw = self.outputs[text]
        hit_eos = raw.endswith("<EOS-ID>")
        raw = raw.removesuffix("<EOS-ID>")
        return Generation(
            text=raw, prompt_tokens=len(text) // 4, completion_tokens=len(raw), hit_eos=hit_eos
        )


FIM_PROMPT = f"{QWEN['begin']}def add(a, b):\n{QWEN['hole']}\n\nprint(add(1, 2))\n{QWEN['end']}"


@pytest.fixture
def client_and_engine(tmp_path):
    cfg = make_cfg(tmp_path)
    engine = FakeEngine(
        cfg,
        {
            FIM_PROMPT: "    return a + b\n<EOS-ID>",
            "import os\n": "import sys\nimport json\nimport re",
            "x = [": "1, 2, 3]\ny = 4<|fim_prefix|>junk",
        },
    )
    return TestClient(create_app(cfg, engine)), engine


def test_health(client_and_engine):
    client, _ = client_and_engine
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok", "repo": "toy", "model": "some/model"}


def test_models_lists_export_name(client_and_engine):
    client, _ = client_and_engine
    assert client.get("/v1/models").json() == {
        "object": "list",
        "data": [{"id": "toy-fim", "object": "model", "owned_by": "toy"}],
    }


def test_fim_completion_openai_schema(client_and_engine):
    client, engine = client_and_engine
    resp = client.post(
        "/v1/completions",
        json={"prompt": "def add(a, b):\n", "suffix": "\n\nprint(add(1, 2))\n", "max_tokens": 32},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["id"].startswith("cmpl-") and len(body["id"]) > 5
    assert body["object"] == "text_completion"
    assert isinstance(body["created"], int)
    assert body["model"] == "toy-fim"
    assert body["choices"] == [{"text": "    return a + b\n", "index": 0, "finish_reason": "stop"}]
    usage = body["usage"]
    assert usage["total_tokens"] == usage["prompt_tokens"] + usage["completion_tokens"]
    assert usage["completion_tokens"] > 0
    assert engine.seen[-1] == {"text": FIM_PROMPT, "max_tokens": 32, "temperature": 0.0}


def test_prompt_only_completion_and_stop_strings(client_and_engine):
    client, engine = client_and_engine
    resp = client.post("/v1/completions", json={"prompt": "import os\n", "model": "custom"})
    body = resp.json()
    assert engine.seen[-1]["text"] == "import os\n"  # no FIM wrapping without a suffix
    assert body["model"] == "custom"
    assert body["choices"][0]["text"] == "import sys\nimport json\nimport re"
    assert body["choices"][0]["finish_reason"] == "length"

    for stop in ["\nimport json", ["\nimport re", "\nimport json"]]:
        body = client.post("/v1/completions", json={"prompt": "import os\n", "stop": stop}).json()
        assert body["choices"][0]["text"] == "import sys"
        assert body["choices"][0]["finish_reason"] == "stop"


def test_fim_sentinel_in_output_is_cut(client_and_engine):
    client, _ = client_and_engine
    body = client.post("/v1/completions", json={"prompt": "x = ["}).json()
    assert body["choices"][0] == {"text": "1, 2, 3]\ny = 4", "index": 0, "finish_reason": "stop"}


def test_request_validation(client_and_engine):
    client, _ = client_and_engine
    assert client.post("/v1/completions", json={"suffix": "x"}).status_code == 422
    assert client.post("/v1/completions", json={"prompt": "x", "max_tokens": 0}).status_code == 422
    resp = client.post("/v1/completions", json={"prompt": "import os\n", "temperature": 0.7})
    assert resp.status_code == 200


def test_fim_completion_trims_long_context_with_budgeted_formatter(tmp_path):
    cfg = make_cfg(tmp_path)
    cfg = cfg.model_copy(update={"model": cfg.model.model_copy(update={"max_length": 72})})
    # max_tokens=10 -> max_prompt_tokens=62; FIM tokens in char-level fake take 42 chars -> 20 ctx chars (15 prefix, 5 suffix)
    prefix = "0123456789ABCDEFGHIJKLMNOPQRST"
    suffix = "abcdefghij0123456789"
    expected_prompt = f"{QWEN['begin']}FGHIJKLMNOPQRST{QWEN['hole']}abcde{QWEN['end']}"
    engine = FakeEngine(cfg, {expected_prompt: "ok<EOS-ID>"})
    client = TestClient(create_app(cfg, engine))
    resp = client.post(
        "/v1/completions",
        json={"prompt": prefix, "suffix": suffix, "max_tokens": 10},
    )
    assert resp.status_code == 200
    assert resp.json()["choices"][0]["text"] == "ok"
    assert engine.seen[-1]["text"] == expected_prompt


def test_serving_run_wires_uvicorn(tmp_path, monkeypatch):
    import uvicorn

    loaded, ran = [], {}
    monkeypatch.setattr(CompletionEngine, "load", lambda self: loaded.append(self))
    monkeypatch.setattr(
        uvicorn, "run", lambda app, host, port: ran.update(app=app, host=host, port=port)
    )
    serving.run(make_cfg(tmp_path))
    assert len(loaded) == 1  # model loaded before the server starts
    assert ran["host"] == "127.0.0.1" and ran["port"] == 8123
    assert TestClient(ran["app"]).get("/health").json()["repo"] == "toy"


# --- real tiny-model engine over HTTP (CPU, offline) ----------------------------------------

SERVE_CHECK = """
import json, sys
from fastapi.testclient import TestClient
from fim_coder.config import load_config
from fim_coder.serving.app import create_app
client = TestClient(create_app(load_config(sys.argv[1])))
out = []
for body in ({"prompt": "def f0(x):\\n", "suffix": "\\n", "max_tokens": 6},
             {"prompt": "def f1(x):", "max_tokens": 4, "stop": ["\\n"]}):
    resp = client.post("/v1/completions", json=body)
    assert resp.status_code == 200, resp.text
    out.append(resp.json())
print(json.dumps(out))
"""


def test_tiny_model_engine_cpu_smoke(tmp_path, tiny_model_dir, cpu_env):
    import yaml
    from conftest import build_tiny_adapter

    build_tiny_adapter(tiny_model_dir, tmp_path / "runs/toy/20260101-000000/adapter")
    raw = make_cfg(tmp_path).model_dump(mode="json")
    raw["model"]["name"] = str(tiny_model_dir)
    raw["model"]["max_length"] = 128
    raw["quantization"].update(load_in_4bit=False, compute_dtype="float32")
    config_path = tmp_path / "tiny.yaml"
    config_path.write_text(yaml.safe_dump(raw, allow_unicode=True), encoding="utf-8")

    proc = subprocess.run(
        [sys.executable, "-c", SERVE_CHECK, str(config_path)],
        cwd=tmp_path,
        env=cpu_env,
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    fim, plain = json.loads(proc.stdout.strip().splitlines()[-1])
    for body in (fim, plain):
        assert body["object"] == "text_completion"
        assert isinstance(body["choices"][0]["text"], str)
        assert body["choices"][0]["finish_reason"] in {"stop", "length"}
        assert body["usage"]["prompt_tokens"] > 0
    assert fim["usage"]["completion_tokens"] <= 6
    assert "\n" not in plain["choices"][0]["text"]
