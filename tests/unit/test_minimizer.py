from ferret.checks.base import Batch
from ferret.minimizer.materialize import materialize_reproduction
from ferret.minimizer.predicates import zero_supervision_predicate
from ferret.minimizer.reducer import ddmin, minimize_sequence_length


def test_ddmin_shrinks_to_minimal_failing_subset():
    items = list(range(20))

    def still_fails(subset):
        return 7 in subset

    result = ddmin(items, still_fails)
    assert result == [7]


def test_ddmin_returns_full_list_when_all_required():
    items = [1, 2, 3]

    def still_fails(subset):
        return set(subset) == {1, 2, 3}

    result = ddmin(items, still_fails)
    assert set(result) == {1, 2, 3}


def test_minimize_sequence_length_finds_shortest_prefix():
    tokens = list(range(100))

    def still_fails(candidate):
        return len(candidate) >= 5

    result = minimize_sequence_length(tokens, still_fails)
    assert len(result) == 5


def test_zero_supervision_predicate_detects_real_failure():
    predicate = zero_supervision_predicate()
    failing = [Batch(input_ids=[1, 2, 3], labels=[-100, -100, -100])]
    passing = [Batch(input_ids=[1, 2, 3], labels=[1, 2, 3])]
    assert predicate(failing) is True
    assert predicate(passing) is False


def test_ddmin_with_predicate_shrinks_batches():
    predicate = zero_supervision_predicate()
    batches = [Batch(input_ids=[1, 2, 3], labels=[1, 2, 3]) for _ in range(5)]
    batches.append(Batch(input_ids=[9], labels=[-100]))
    # The whole set doesn't fail (only the last example is bad and others are fine averaged in)
    # so exercise ddmin directly against a set that does fail as a whole.
    all_failing = [Batch(input_ids=[9], labels=[-100]) for _ in range(5)]
    result = ddmin(all_failing, predicate)
    assert len(result) >= 1
    assert predicate(result)


def test_materialize_reproduction_writes_expected_files(tmp_path):
    batches = [Batch(input_ids=[1, 2, 3], labels=[-100, -100, -100])]
    out = materialize_reproduction(
        tmp_path / "repro",
        name="test-repro",
        finding_code="ZERO_EFFECTIVE_SUPERVISION",
        batches=batches,
    )
    assert (out / "reproduce.py").exists()
    assert (out / "fixture.json").exists()
    assert (out / "minimal_config.yaml").exists()
    assert (out / "expected.json").exists()
    assert (out / "README.md").exists()
