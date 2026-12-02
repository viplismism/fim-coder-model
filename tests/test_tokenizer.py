import pytest

from fim_coder.config import FIMTokensConfig
from fim_coder.tokenizer import (
    assert_tokenizer_preserves_code_whitespace,
    build_whitespace_probes,
    decode_preserving_whitespace,
)

DEEPSEEK = FIMTokensConfig(begin="<｜fim▁begin｜>", hole="<｜fim▁hole｜>", end="<｜fim▁end｜>")
QWEN = FIMTokensConfig(begin="<|fim_prefix|>", hole="<|fim_suffix|>", end="<|fim_middle|>")


class CharTokenizer:
    """Lossless fake: one id per character."""

    def __init__(self):
        self.decode_kwargs = []

    def encode(self, text, add_special_tokens=True):
        assert add_special_tokens is False
        return [ord(c) for c in text]

    def decode(self, ids, **kwargs):
        self.decode_kwargs.append(kwargs)
        return "".join(chr(i) for i in ids)


class StripsLeadingSpaces(CharTokenizer):
    def decode(self, ids, **kwargs):
        return "\n".join(line.lstrip(" ") for line in super().decode(ids, **kwargs).split("\n"))


class CollapsesNewlines(CharTokenizer):
    def decode(self, ids, **kwargs):
        text = super().decode(ids, **kwargs)
        while "\n\n" in text:
            text = text.replace("\n\n", "\n")
        return text


def test_decode_disables_cleanup():
    tok = CharTokenizer()
    assert decode_preserving_whitespace(tok, [ord("a"), ord(" ")]) == "a "
    assert decode_preserving_whitespace(tok, [], skip_special_tokens=False) == ""
    assert tok.decode_kwargs == [
        {"skip_special_tokens": True, "clean_up_tokenization_spaces": False},
        {"skip_special_tokens": False, "clean_up_tokenization_spaces": False},
    ]


def test_guard_decodes_with_special_tokens_kept():
    tok = CharTokenizer()
    assert_tokenizer_preserves_code_whitespace(tok, DEEPSEEK)
    assert tok.decode_kwargs
    assert all(kw["skip_special_tokens"] is False for kw in tok.decode_kwargs)
    assert all(kw["clean_up_tokenization_spaces"] is False for kw in tok.decode_kwargs)


@pytest.mark.parametrize("tokens", [DEEPSEEK, QWEN], ids=["deepseek", "qwen"])
def test_fim_probe_built_from_config_tokens(tokens):
    probes = build_whitespace_probes(tokens)
    fim = probes[-1]
    assert fim.startswith(tokens.begin)
    assert fim.index(tokens.begin) < fim.index(tokens.hole) < fim.index(tokens.end)
    assert_tokenizer_preserves_code_whitespace(CharTokenizer(), tokens)


def test_probes_cover_indented_rust_and_python():
    probes = build_whitespace_probes()
    assert any("fn " in p and "\n    " in p for p in probes)
    assert any("def " in p and "\n    " in p for p in probes)
    assert all(p.endswith("\n") for p in probes)
    assert len(build_whitespace_probes(QWEN)) == len(probes) + 1


@pytest.mark.parametrize("bad", [StripsLeadingSpaces, CollapsesNewlines])
def test_guard_rejects_whitespace_mutation(bad):
    with pytest.raises(RuntimeError, match="round-trip"):
        assert_tokenizer_preserves_code_whitespace(bad(), DEEPSEEK)


def test_guard_accepts_custom_probes():
    assert_tokenizer_preserves_code_whitespace(StripsLeadingSpaces(), probes=["no_indent\n"])
    with pytest.raises(RuntimeError, match="'    x'"):
        assert_tokenizer_preserves_code_whitespace(StripsLeadingSpaces(), probes=["    x"])
