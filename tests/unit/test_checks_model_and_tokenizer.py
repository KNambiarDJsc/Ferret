import torch
import torch.nn as nn

from ferret.checks.base import CheckContext
from ferret.checks.environment import check_environment
from ferret.checks.model import check_trainable_parameters
from ferret.checks.optimizer import check_optimizer_coverage
from ferret.checks.tokenizer import (
    check_chat_template,
    check_special_tokens,
    check_tokenizer_model_mismatch,
)
from ferret.config import FerretConfig


class TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.lora_a = nn.Linear(4, 4)
        self.base = nn.Linear(4, 4)
        self.base.weight.requires_grad_(False)
        self.base.bias.requires_grad_(False)

    def forward(self, x):
        return self.lora_a(self.base(x))

    def get_input_embeddings(self):
        raise AttributeError("no embeddings on this toy model")


def test_check_trainable_parameters_no_model_is_unsupported():
    ctx = CheckContext(config=FerretConfig.default())
    findings = check_trainable_parameters(ctx)
    assert all(f.status == "unsupported" for f in findings)


def test_check_trainable_parameters_all_frozen_fails():
    model = TinyModel()
    for p in model.parameters():
        p.requires_grad_(False)
    ctx = CheckContext(config=FerretConfig.default(), model=model)
    findings = check_trainable_parameters(ctx)
    assert any(f.code == "NO_GRADIENT" and f.status == "failed" for f in findings)


def test_check_trainable_parameters_matches_expected_pattern():
    model = TinyModel()
    config = FerretConfig.default()
    config.training.expected_trainable_patterns = ["lora"]
    ctx = CheckContext(config=config, model=model)
    findings = check_trainable_parameters(ctx)
    assert any(f.status == "passed" for f in findings)
    assert not any(f.status == "failed" for f in findings)


def test_check_trainable_parameters_no_match_fails_adapter_not_attached():
    model = TinyModel()
    config = FerretConfig.default()
    config.training.expected_trainable_patterns = ["adapter"]  # doesn't match "lora_a"
    ctx = CheckContext(config=config, model=model)
    findings = check_trainable_parameters(ctx)
    assert any(f.code == "ADAPTER_NOT_ATTACHED" and f.status == "failed" for f in findings)


def test_check_trainable_parameters_wrongly_trainable_frozen_pattern():
    model = TinyModel()
    config = FerretConfig.default()
    config.training.expected_frozen_patterns = ["lora"]
    ctx = CheckContext(config=config, model=model)
    findings = check_trainable_parameters(ctx)
    assert any(
        f.code == "UNEXPECTED_TRAINABLE_PARAMETER" and f.status == "failed" for f in findings
    )


def test_check_optimizer_coverage_no_model_or_optimizer_unsupported():
    ctx = CheckContext(config=FerretConfig.default())
    findings = check_optimizer_coverage(ctx)
    assert all(f.status == "unsupported" for f in findings)


def test_check_optimizer_coverage_passes_when_fully_covered():
    model = TinyModel()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    ctx = CheckContext(config=FerretConfig.default(), model=model, extra={"optimizer": optimizer})
    findings = check_optimizer_coverage(ctx)
    assert all(f.status == "passed" for f in findings)


def test_check_optimizer_coverage_detects_uncovered_parameter():
    model = TinyModel()
    optimizer = torch.optim.SGD(model.lora_a.parameters(), lr=0.1)  # base intentionally omitted
    for p in model.base.parameters():
        p.requires_grad_(True)  # base is trainable but not registered
    ctx = CheckContext(config=FerretConfig.default(), model=model, extra={"optimizer": optimizer})
    findings = check_optimizer_coverage(ctx)
    assert any(f.status == "failed" for f in findings)


class FakeTokenizer:
    special_tokens_map = {}
    pad_token = None
    eos_token_id = None
    vocab_size = None
    chat_template = None


def test_check_special_tokens_no_tokenizer_unsupported():
    ctx = CheckContext(config=FerretConfig.default())
    findings = check_special_tokens(ctx)
    assert all(f.status == "unsupported" for f in findings)


def test_check_special_tokens_missing_pad_and_eos_warn():
    ctx = CheckContext(config=FerretConfig.default(), tokenizer=FakeTokenizer())
    findings = check_special_tokens(ctx)
    assert len(findings) == 2
    assert all(f.status == "warned" for f in findings)


def test_check_chat_template_missing_for_messages_format_warns():
    config = FerretConfig.default()
    config.dataset.format = "messages"
    ctx = CheckContext(config=config, tokenizer=FakeTokenizer())
    findings = check_chat_template(ctx)
    assert any(f.status == "warned" for f in findings)


def test_check_chat_template_skipped_for_non_messages_format():
    config = FerretConfig.default()
    config.dataset.format = "text"
    ctx = CheckContext(config=config, tokenizer=FakeTokenizer())
    findings = check_chat_template(ctx)
    assert findings == []


def test_check_tokenizer_model_mismatch_unsupported_without_both():
    ctx = CheckContext(config=FerretConfig.default())
    findings = check_tokenizer_model_mismatch(ctx)
    assert all(f.status == "unsupported" for f in findings)


def test_check_tokenizer_model_mismatch_detects_oversized_vocab():
    class Tok:
        vocab_size = 100

    class Model(nn.Module):
        def get_input_embeddings(self):
            return nn.Embedding(50, 8)

    ctx = CheckContext(config=FerretConfig.default(), tokenizer=Tok(), model=Model())
    findings = check_tokenizer_model_mismatch(ctx)
    assert any(f.status == "failed" for f in findings)


def test_check_environment_reports_torch_available():
    findings = check_environment(CheckContext(config=FerretConfig.default()))
    assert any(f.status == "passed" for f in findings)
