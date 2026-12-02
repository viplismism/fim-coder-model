from pathlib import Path

import pytest

from fim_coder.cli import STAGES, main

STUB_STAGES = sorted(set(STAGES) - {"datagen"})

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


@pytest.mark.parametrize("stage", STUB_STAGES)
def test_stub_stages_exit_nonzero_with_message(stage, capsys):
    code = main([stage, "--config", RETH_CONFIG])
    assert code != 0
    assert "not implemented" in capsys.readouterr().err


def test_no_subcommand_errors():
    with pytest.raises(SystemExit) as exc:
        main([])
    assert exc.value.code != 0


def test_non_mapping_config_fails_cleanly(tmp_path, capsys):
    bad = tmp_path / "list.yaml"
    bad.write_text("- just\n- a list\n", encoding="utf-8")
    assert main(["validate", "--config", str(bad)]) != 0
    assert "YAML mapping" in capsys.readouterr().err
