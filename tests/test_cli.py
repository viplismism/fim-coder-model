import importlib
import inspect
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from fim_coder.cli import STAGES, main

REPO_ROOT = Path(__file__).resolve().parent.parent
RETH_CONFIG = str(REPO_ROOT / "configs" / "reth.yaml")


def test_validate_exits_zero(capsys):
    assert main(["validate", "--config", RETH_CONFIG]) == 0
    assert "reth" in capsys.readouterr().out


def test_missing_config_fails_cleanly(tmp_path, capsys):
    code = main(["validate", "--config", str(tmp_path / "missing.yaml")])
    assert code != 0
    assert "not found" in capsys.readouterr().err


def test_invalid_config_fails_cleanly(tmp_path, capsys):
    bad = tmp_path / "bad.yaml"
    bad.write_text("repo: {name: x, language: rust}\nmodel: {}\n", encoding="utf-8")
    assert main(["validate", "--config", str(bad)]) != 0
    assert "invalid config" in capsys.readouterr().err


def test_all_stages_implemented():
    for module_name in STAGES.values():
        module = importlib.import_module(module_name)
        assert "NotImplementedError" not in inspect.getsource(module), module_name


def test_no_subcommand_errors():
    with pytest.raises(SystemExit) as exc:
        main([])
    assert exc.value.code != 0


def test_non_mapping_config_fails_cleanly(tmp_path, capsys):
    bad = tmp_path / "list.yaml"
    bad.write_text("- just\n- a list\n", encoding="utf-8")
    assert main(["validate", "--config", str(bad)]) != 0
    assert "YAML mapping" in capsys.readouterr().err


def test_malformed_yaml_fails_cleanly(tmp_path, capsys):
    bad = tmp_path / "broken.yaml"
    bad.write_text("repo: {name: x, language: rust\nmodel: [unclosed\n", encoding="utf-8")
    assert main(["validate", "--config", str(bad)]) == 1
    assert "invalid config" in capsys.readouterr().err


def test_train_without_data_fails_cleanly(tmp_path, capsys):
    raw = yaml.safe_load(Path(RETH_CONFIG).read_text(encoding="utf-8"))
    raw["datagen"]["output_dir"] = str(tmp_path / "no-data")
    cfg = tmp_path / "nodata.yaml"
    cfg.write_text(yaml.safe_dump(raw, allow_unicode=True), encoding="utf-8")
    assert main(["train", "--config", str(cfg)]) == 1
    assert "fim-coder datagen" in capsys.readouterr().err


def test_validate_and_datagen_do_not_import_ml_stack():
    code = (
        "import sys; from fim_coder.cli import STAGES, main; "
        f"rc = main(['validate', '--config', {RETH_CONFIG!r}]); "
        "import fim_coder.datagen, fim_coder.tokenizer; "
        "heavy = {'torch', 'transformers', 'trl', 'peft', 'datasets', 'fastapi'} "
        "& set(sys.modules); "
        "sys.exit(rc or (3 if heavy else 0))"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, check=False)
    assert proc.returncode == 0, proc.stderr


def test_eval_without_test_data_fails_cleanly(tmp_path, capsys):
    raw = yaml.safe_load(Path(RETH_CONFIG).read_text(encoding="utf-8"))
    raw["datagen"]["output_dir"] = str(tmp_path / "no-data")
    cfg = tmp_path / "nodata.yaml"
    cfg.write_text(yaml.safe_dump(raw, allow_unicode=True), encoding="utf-8")
    assert main(["eval", "--config", str(cfg)]) == 1
    assert "fim-coder datagen" in capsys.readouterr().err


def test_report_without_eval_fails_cleanly(tmp_path, capsys):
    raw = yaml.safe_load(Path(RETH_CONFIG).read_text(encoding="utf-8"))
    raw["evaluation"]["output_dir"] = str(tmp_path / "no-results")
    cfg = tmp_path / "noeval.yaml"
    cfg.write_text(yaml.safe_dump(raw, allow_unicode=True), encoding="utf-8")
    assert main(["report", "--config", str(cfg)]) == 1
    assert "fim-coder eval" in capsys.readouterr().err
