from ferret.checks.base import Batch, CheckContext
from ferret.checks.dataset import check_dataset_schema, check_sequence_length
from ferret.config import FerretConfig


def test_dataset_schema_unsupported_with_no_batches():
    ctx = CheckContext(config=FerretConfig.default(), batches=[])
    findings = check_dataset_schema(ctx)
    assert all(f.status == "unsupported" for f in findings)


def test_dataset_schema_fails_on_empty_input_ids():
    batches = [Batch(input_ids=[1, 2, 3]), Batch(input_ids=[])]
    ctx = CheckContext(config=FerretConfig.default(), batches=batches)
    findings = check_dataset_schema(ctx)
    assert any(
        f.status == "failed" and f.observations["empty_example_indices"] == [1] for f in findings
    )


def test_dataset_schema_passes_when_all_nonempty():
    batches = [Batch(input_ids=[1, 2, 3]), Batch(input_ids=[4])]
    ctx = CheckContext(config=FerretConfig.default(), batches=batches)
    findings = check_dataset_schema(ctx)
    assert all(f.status == "passed" for f in findings)


def test_sequence_length_uses_truncation_risk_code_not_supervision_ratio():
    """Regression test: this check must not reuse SUSPICIOUS_SUPERVISION_RATIO for a
    sequence-length finding -- that would corrupt anything filtering/aggregating by code
    (SARIF rules, the regression catalog). See docs/development-log.md."""
    config = FerretConfig.default()
    config.training.max_seq_length = 4
    batches = [Batch(input_ids=list(range(10)))]
    ctx = CheckContext(config=config, batches=batches)
    findings = check_sequence_length(ctx)
    assert len(findings) == 1
    assert findings[0].code == "TRUNCATION_RISK"
    assert findings[0].status == "warned"


def test_sequence_length_passes_when_under_limit():
    config = FerretConfig.default()
    config.training.max_seq_length = 100
    batches = [Batch(input_ids=list(range(10)))]
    ctx = CheckContext(config=config, batches=batches)
    findings = check_sequence_length(ctx)
    assert findings[0].code == "TRUNCATION_RISK"
    assert findings[0].status == "passed"
