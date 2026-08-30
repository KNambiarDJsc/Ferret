from pathlib import Path

import pytest

from ferret.config import FerretConfig, load_config
from ferret.errors import ConfigurationError

REPO_ROOT = Path(__file__).parent.parent.parent


def test_default_config_is_valid():
    config = FerretConfig.default()
    assert config.checks.block_on == ["critical", "error"]
    assert config.training.ignored_label_id == -100


def test_load_missing_file_raises_configuration_error(tmp_path):
    with pytest.raises(ConfigurationError) as exc_info:
        load_config(tmp_path / "nope.yaml")
    assert exc_info.value.field_path == "<file>"


def test_load_invalid_yaml_raises_configuration_error(tmp_path):
    p = tmp_path / "bad.yaml"
    p.write_text("project: [unterminated")
    with pytest.raises(ConfigurationError):
        load_config(p)


def test_load_non_mapping_yaml_raises(tmp_path):
    p = tmp_path / "list.yaml"
    p.write_text("- 1\n- 2\n")
    with pytest.raises(ConfigurationError):
        load_config(p)


def test_load_invalid_field_raises_with_field_path(tmp_path):
    p = tmp_path / "bad_field.yaml"
    p.write_text("dataset:\n  format: not_a_real_format\n")
    with pytest.raises(ConfigurationError) as exc_info:
        load_config(p)
    assert "dataset.format" in exc_info.value.field_path


def test_load_valid_config(tmp_path):
    p = tmp_path / "good.yaml"
    p.write_text("project: my-project\ndataset:\n  path: ./data.jsonl\n")
    config = load_config(p)
    assert config.project == "my-project"
    assert config.dataset.path == "./data.jsonl"


def test_unquoted_yaml_off_is_coerced_to_string(tmp_path):
    """Regression test: `provider: off` (unquoted) is natural to write, but YAML 1.1 parses
    the bareword `off` as the boolean False, not the string "off". This must not surface as a
    confusing validation error -- see docs/development-log.md."""
    p = tmp_path / "explain_off.yaml"
    p.write_text("explain:\n  provider: off\n")
    config = load_config(p)
    assert config.explain.provider == "off"


def test_ferret_yaml_example_loads_successfully():
    config = load_config(REPO_ROOT / "ferret.yaml.example")
    assert config.explain.provider == "off"
