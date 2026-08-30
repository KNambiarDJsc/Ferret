from ferret.checks.base import Batch, CheckContext
from ferret.checks.supervision import check_input_label_shape, check_zero_supervision
from ferret.config import FerretConfig


def _ctx(batches):
    return CheckContext(config=FerretConfig.default(), batches=batches)


def test_zero_supervision_fails_when_all_labels_ignored():
    batches = [Batch(input_ids=list(range(8)), labels=[-100] * 8) for _ in range(3)]
    findings = check_zero_supervision(_ctx(batches))
    assert any(f.code == "ZERO_EFFECTIVE_SUPERVISION" and f.status == "failed" for f in findings)


def test_zero_supervision_passes_with_healthy_ratio():
    labels = [-100] * 2 + [5] * 6
    batches = [Batch(input_ids=list(range(8)), labels=labels) for _ in range(5)]
    findings = check_zero_supervision(_ctx(batches))
    assert all(f.status != "failed" for f in findings)
    assert any(f.status == "passed" for f in findings)


def test_suspicious_ratio_warns():
    batches = [Batch(input_ids=list(range(100)), labels=[-100] * 100) for _ in range(9)]
    labels = [-100] * 99 + [1]
    batches.append(Batch(input_ids=list(range(100)), labels=labels))
    findings = check_zero_supervision(_ctx(batches))
    assert any(f.code == "SUSPICIOUS_SUPERVISION_RATIO" and f.status == "warned" for f in findings)


def test_no_batches_is_unsupported_not_failed():
    findings = check_zero_supervision(_ctx([]))
    assert all(f.status != "failed" for f in findings)
    assert any(f.status == "unsupported" for f in findings)


def test_input_label_shape_mismatch_detected():
    batches = [Batch(input_ids=list(range(8)), labels=list(range(5)))]
    findings = check_input_label_shape(_ctx(batches))
    assert any(f.code == "INPUT_LABEL_SHAPE_MISMATCH" and f.status == "failed" for f in findings)


def test_input_label_shape_match_passes():
    batches = [Batch(input_ids=list(range(8)), labels=list(range(8)))]
    findings = check_input_label_shape(_ctx(batches))
    assert all(f.status == "passed" for f in findings)
