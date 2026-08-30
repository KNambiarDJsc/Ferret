from hypothesis import given
from hypothesis import strategies as st

from ferret.checks.base import Batch, CheckContext
from ferret.checks.supervision import check_input_label_shape, check_zero_supervision
from ferret.config import FerretConfig

label_lists = st.lists(st.integers(min_value=-100, max_value=1000), min_size=1, max_size=64)


@given(st.lists(label_lists, min_size=1, max_size=8))
def test_zero_supervision_never_raises(label_sets):
    batches = [Batch(input_ids=list(range(len(labels))), labels=labels) for labels in label_sets]
    ctx = CheckContext(config=FerretConfig.default(), batches=batches)
    findings = check_zero_supervision(ctx)  # must not raise
    assert findings


@given(label_lists)
def test_zero_supervision_fails_iff_every_token_is_ignored(labels):
    ignored_id = -100
    batches = [Batch(input_ids=list(range(len(labels))), labels=labels)]
    ctx = CheckContext(config=FerretConfig.default(), batches=batches)
    findings = check_zero_supervision(ctx)
    all_ignored = all(t == ignored_id for t in labels)
    failed = any(f.status == "failed" for f in findings)
    assert failed == all_ignored


@given(
    st.lists(st.integers(min_value=0, max_value=100), min_size=1, max_size=20),
    st.lists(st.integers(min_value=0, max_value=100), min_size=1, max_size=20),
)
def test_input_label_shape_mismatch_iff_lengths_differ(input_ids, labels):
    batches = [Batch(input_ids=input_ids, labels=labels)]
    ctx = CheckContext(config=FerretConfig.default(), batches=batches)
    findings = check_input_label_shape(ctx)
    mismatch = len(input_ids) != len(labels)
    failed = any(f.status == "failed" for f in findings)
    assert failed == mismatch
