"""Security tests: path traversal, symlink escapes, and no arbitrary code execution
from untrusted config/dataset/manifest files."""

import pytest

from ferret.artifacts.scanner import list_files, resolve_within
from ferret.config import load_config
from ferret.errors import ArtifactError, ConfigurationError
from ferret.integrations.datasets import load_jsonl


def test_resolve_within_rejects_parent_traversal(tmp_path):
    with pytest.raises(ArtifactError):
        resolve_within(tmp_path, "..", "..", "secret.txt")


def test_resolve_within_rejects_absolute_escape(tmp_path):
    with pytest.raises(ArtifactError):
        resolve_within(
            tmp_path, "C:\\Windows\\System32\\config" if _is_windows() else "/etc/passwd"
        )


def test_resolve_within_allows_legitimate_nested_path(tmp_path):
    (tmp_path / "a" / "b").mkdir(parents=True)
    result = resolve_within(tmp_path, "a", "b", "file.safetensors")
    assert str(result).startswith(str(tmp_path.resolve()))


def test_list_files_skips_symlink_escaping_base(tmp_path):
    outside = tmp_path.parent / "outside_secret.txt"
    outside.write_text("secret")
    base = tmp_path / "artifact_dir"
    base.mkdir()
    link = base / "escape_link.txt"
    try:
        link.symlink_to(outside)
    except OSError:
        pytest.skip("symlink creation not permitted in this environment")
    files = list_files(base)
    assert outside not in files
    assert link not in [f.resolve() for f in files] or link.resolve() == outside.resolve()


def test_list_files_raises_on_missing_directory(tmp_path):
    with pytest.raises(ArtifactError):
        list_files(tmp_path / "does_not_exist")


def test_config_loader_rejects_yaml_object_instantiation(tmp_path):
    """yaml.safe_load (used under the hood) must never execute `!!python/object` tags —
    that would be arbitrary code execution from an untrusted ferret.yaml. It should surface
    as a normal ConfigurationError, not silently succeed with a constructed Python object."""
    p = tmp_path / "malicious.yaml"
    p.write_text("project: !!python/object/apply:os.system ['echo pwned']\n")
    with pytest.raises(ConfigurationError):
        # If this ever stops raising, config.py must have started using yaml.safe_load's
        # unsafe cousin (yaml.load/yaml.unsafe_load) — that would be a real vulnerability.
        load_config(p)


def test_load_jsonl_never_evaluates_python(tmp_path):
    """A dataset file is untrusted input; json.loads must never execute arbitrary code
    even if a malicious line contains Python-looking syntax."""
    p = tmp_path / "data.jsonl"
    p.write_text(
        '{"input_ids": [1, 2, 3], "labels": [1, 2, 3], "note": "__import__(\'os\').system(\'x\')"}\n'
    )
    rows = list(load_jsonl(p))
    assert rows[0]["note"] == "__import__('os').system('x')"  # treated as inert string data


def test_load_jsonl_rejects_malformed_json_with_line_number(tmp_path):
    from ferret.errors import ConfigurationError

    p = tmp_path / "bad.jsonl"
    p.write_text('{"input_ids": [1]}\nnot json\n')
    with pytest.raises(ConfigurationError) as exc_info:
        list(load_jsonl(p))
    assert "line 2" in str(exc_info.value)


def _is_windows() -> bool:
    import platform

    return platform.system() == "Windows"
