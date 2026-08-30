import json

from typer.testing import CliRunner

from ferret.cli import app

runner = CliRunner()


def test_help_lists_all_commands():
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    for cmd in [
        "demo",
        "check",
        "smoke",
        "monitor",
        "inspect-checkpoint",
        "compare",
        "differential",
        "diagnose",
        "reproduce",
        "manifest",
        "catalog",
    ]:
        assert cmd in result.output


def test_demo_exits_blocking():
    result = runner.invoke(app, ["demo"])
    assert result.exit_code == 2
    assert "ZERO_EFFECTIVE_SUPERVISION" in result.output


def test_catalog_list():
    result = runner.invoke(app, ["catalog", "list"])
    assert result.exit_code == 0
    assert "ZERO_EFFECTIVE_SUPERVISION" in result.output


def test_catalog_search():
    result = runner.invoke(app, ["catalog", "search", "gradient"])
    assert result.exit_code == 0
    assert "NO_GRADIENT" in result.output


def test_catalog_search_no_match():
    result = runner.invoke(app, ["catalog", "search", "nonexistent-xyz-query"])
    assert result.exit_code == 0
    assert "No catalog entries match" in result.output


def test_check_missing_config_exits_invalid_input():
    result = runner.invoke(app, ["check", "/does/not/exist.yaml"])
    assert result.exit_code == 3


def test_reproduce_missing_bundle_exits_invalid_input():
    result = runner.invoke(app, ["reproduce", "/does/not/exist"])
    assert result.exit_code == 3


def test_manifest_generates_json(tmp_path):
    import torch
    from safetensors.torch import save_file

    save_file({"w": torch.randn(2, 2)}, str(tmp_path / "model.safetensors"))
    result = runner.invoke(app, ["manifest", str(tmp_path)])
    assert result.exit_code == 0
    manifest_path = tmp_path / "ferret-manifest.json"
    assert manifest_path.exists()
    data = json.loads(manifest_path.read_text())
    assert data["tensor_count"] == 1


def test_inspect_checkpoint_missing_dir_blocks():
    result = runner.invoke(app, ["inspect-checkpoint", "/does/not/exist"])
    assert result.exit_code == 2


def test_check_json_format_produces_valid_json(tmp_path):
    dataset = tmp_path / "data.jsonl"
    dataset.write_text(json.dumps({"input_ids": [1, 2, 3], "labels": [1, 2, 3]}) + "\n")
    config = tmp_path / "ferret.yaml"
    config.write_text(
        f"project: test\ndataset:\n  path: {dataset.as_posix()}\n  format: input_ids\n"
    )
    result = runner.invoke(app, ["check", str(config), "--format", "json"])
    payload = json.loads(result.output)
    assert "check_results" in payload
    assert result.exit_code in (0, 1, 2)


def test_differential_runs_builtin_fixtures():
    result = runner.invoke(
        app, ["differential", "--candidate", "fused_loss", "--reference", "torch"]
    )
    assert result.exit_code in (0, 1, 2)


def test_differential_unknown_candidate_is_unsupported():
    result = runner.invoke(app, ["differential", "--candidate", "nope"])
    assert result.exit_code == 4


def test_check_detects_adapter_not_attached_when_model_loads(tmp_path, monkeypatch):
    """`ferret check` must be able to catch ADAPTER_NOT_ATTACHED, not just dataset/supervision
    bugs -- this exercises the tokenizer/model loading path (_load_tokenizer_and_model) end
    to end via CliRunner, using duck-typed fakes so it works without `transformers`/`peft`
    installed. See docs/development-log.md."""
    import torch.nn as nn

    from ferret.integrations import transformers as tf_integration

    class FakeTokenizer:
        vocab_size = 32
        special_tokens_map = {"pad_token": "<pad>"}
        pad_token = "<pad>"
        eos_token_id = 1
        chat_template = None

    class FakePeftModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.q_proj = nn.Linear(4, 4)
            from types import SimpleNamespace

            self.peft_config = {"default": SimpleNamespace(target_modules={"query"})}

    monkeypatch.setattr(tf_integration, "load_tokenizer", lambda path: FakeTokenizer())
    monkeypatch.setattr(
        tf_integration, "load_model", lambda path, task="causal-lm": FakePeftModel()
    )

    # Must be real local directories: `check` refuses to load a non-local path (one that looks
    # like a Hugging Face Hub id) while --offline (the default) is in effect, regardless of
    # whether the loader itself is faked -- see test_check_refuses_remote_model_path_by_default.
    (tmp_path / "fake-model").mkdir()
    (tmp_path / "fake-tokenizer").mkdir()

    dataset = tmp_path / "data.jsonl"
    dataset.write_text(json.dumps({"input_ids": [1, 2, 3], "labels": [1, 2, 3]}) + "\n")
    config = tmp_path / "ferret.yaml"
    config.write_text(
        f"project: test\n"
        f"model:\n  path: {(tmp_path / 'fake-model').as_posix()}\n"
        f"tokenizer:\n  path: {(tmp_path / 'fake-tokenizer').as_posix()}\n"
        f"dataset:\n  path: {dataset.as_posix()}\n  format: input_ids\n"
    )

    result = runner.invoke(app, ["check", str(config), "--format", "json"])
    payload = json.loads(result.output)
    codes = {f["code"] for cr in payload["check_results"] for f in cr["findings"]}
    assert "ADAPTER_NOT_ATTACHED" in codes
    assert result.exit_code == 2


def test_check_refuses_remote_model_path_by_default(tmp_path, monkeypatch):
    """Regression test: offline-by-default (docs/privacy.md) must hold even when
    model.path/tokenizer.path look like Hugging Face Hub ids rather than local paths --
    loading them must not silently attempt network access. See docs/development-log.md."""
    from ferret.integrations import transformers as tf_integration

    def _boom(*args, **kwargs):
        raise AssertionError("must not attempt to load a non-local path while offline")

    monkeypatch.setattr(tf_integration, "load_tokenizer", _boom)
    monkeypatch.setattr(tf_integration, "load_model", _boom)

    dataset = tmp_path / "data.jsonl"
    dataset.write_text(json.dumps({"input_ids": [1, 2, 3], "labels": [1, 2, 3]}) + "\n")
    config = tmp_path / "ferret.yaml"
    config.write_text(
        f"project: test\n"
        f"model:\n  path: gpt2\n"  # a Hub id, not a local path
        f"tokenizer:\n  path: gpt2\n"
        f"dataset:\n  path: {dataset.as_posix()}\n  format: input_ids\n"
    )

    result = runner.invoke(app, ["check", str(config), "--format", "json"])
    payload = json.loads(result.output)
    codes = {f["code"] for cr in payload["check_results"] for f in cr["findings"]}
    messages = " ".join(f["message"] for cr in payload["check_results"] for f in cr["findings"])
    assert "UNSUPPORTED_OPERATION" in codes
    assert "network" in messages.lower()
