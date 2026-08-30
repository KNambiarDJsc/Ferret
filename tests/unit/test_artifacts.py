import json

import pytest
import torch
from safetensors.torch import save_file

from ferret.artifacts.adapters import inspect_adapter
from ferret.artifacts.checkpoint import inspect_checkpoint
from ferret.artifacts.manifests import build_manifest, read_manifest, write_manifest
from ferret.artifacts.safetensors import read_header
from ferret.artifacts.scanner import resolve_within
from ferret.artifacts.shards import validate_index
from ferret.errors import ArtifactError


@pytest.fixture
def checkpoint_dir(tmp_path):
    save_file({"w": torch.randn(4, 4)}, str(tmp_path / "model.safetensors"))
    (tmp_path / "config.json").write_text(json.dumps({"architectures": ["Tiny"]}))
    return tmp_path


def test_read_header(checkpoint_dir):
    header = read_header(checkpoint_dir / "model.safetensors")
    assert "w" in header.tensors
    assert header.total_parameters == 16


def test_read_header_missing_file_raises(tmp_path):
    with pytest.raises(ArtifactError):
        read_header(tmp_path / "nope.safetensors")


def test_inspect_checkpoint_passes_for_valid_dir(checkpoint_dir):
    findings = inspect_checkpoint(checkpoint_dir)
    assert not any(f.status == "failed" for f in findings)


def test_inspect_checkpoint_fails_for_missing_dir(tmp_path):
    findings = inspect_checkpoint(tmp_path / "does_not_exist")
    assert any(f.status == "failed" for f in findings)


def test_inspect_checkpoint_warns_missing_config(tmp_path):
    save_file({"w": torch.randn(2, 2)}, str(tmp_path / "model.safetensors"))
    findings = inspect_checkpoint(tmp_path)
    assert any(f.status == "warned" and "config.json" in f.message for f in findings)


def test_missing_shard_detected(tmp_path):
    save_file({"a": torch.randn(2, 2)}, str(tmp_path / "model-00001-of-00002.safetensors"))
    index = {
        "weight_map": {
            "a": "model-00001-of-00002.safetensors",
            "b": "model-00002-of-00002.safetensors",
        }
    }
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps(index))
    report = validate_index(tmp_path / "model.safetensors.index.json")
    assert "model-00002-of-00002.safetensors" in report.missing_shards


def test_duplicate_key_detected(tmp_path):
    # Both physical shard files contain tensor "a" — a corrupted/duplicated save.
    save_file(
        {"a": torch.randn(2, 2), "b": torch.randn(2, 2)}, str(tmp_path / "shard1.safetensors")
    )
    save_file(
        {"a": torch.randn(2, 2), "c": torch.randn(2, 2)}, str(tmp_path / "shard2.safetensors")
    )
    index = {"weight_map": {"b": "shard1.safetensors", "c": "shard2.safetensors"}}
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps(index))
    report = validate_index(tmp_path / "model.safetensors.index.json")
    assert not report.missing_shards
    assert "a" in report.duplicate_keys


def test_resolve_within_blocks_traversal(tmp_path):
    with pytest.raises(ArtifactError):
        resolve_within(tmp_path, "..", "etc", "passwd")


def test_resolve_within_allows_nested_path(tmp_path):
    (tmp_path / "sub").mkdir()
    result = resolve_within(tmp_path, "sub", "file.txt")
    assert result == (tmp_path / "sub" / "file.txt").resolve()


def test_manifest_roundtrip(checkpoint_dir):
    m = build_manifest(checkpoint_dir)
    out = write_manifest(m, checkpoint_dir / "ferret-manifest.json")
    loaded = read_manifest(out)
    assert loaded.sha256 == m.sha256
    assert loaded.kind == "checkpoint"


def test_inspect_adapter_missing_config(tmp_path):
    findings = inspect_adapter(tmp_path)
    assert any(f.status == "failed" for f in findings)


def test_inspect_adapter_rank_mismatch(tmp_path):
    cfg = {"r": 8, "base_model_name_or_path": "base"}
    (tmp_path / "adapter_config.json").write_text(json.dumps(cfg))
    save_file(
        {"lora_A.weight": torch.randn(4, 4), "lora_B.weight": torch.randn(4, 4)},
        str(tmp_path / "adapter_model.safetensors"),
    )
    findings = inspect_adapter(tmp_path)
    assert any(f.status == "warned" for f in findings)
