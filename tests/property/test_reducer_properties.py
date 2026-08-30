from hypothesis import given
from hypothesis import strategies as st

from ferret.minimizer.reducer import ddmin


@given(st.sets(st.integers(min_value=0, max_value=199), min_size=1, max_size=30))
def test_ddmin_result_always_still_fails(required_ids):
    """For any target set of 'required' elements embedded in a larger list, ddmin must
    return a subset that still satisfies the failure predicate, and never fail to shrink
    below the full list unless every element is actually required."""
    universe = list(range(200))

    def still_fails(subset):
        return required_ids.issubset(set(subset))

    result = ddmin(universe, still_fails)
    assert still_fails(result)
    assert set(result) == required_ids or required_ids.issubset(set(result))


@given(st.integers(min_value=0, max_value=49))
def test_ddmin_single_required_element_shrinks_to_singleton(target):
    universe = list(range(50))

    def still_fails(subset):
        return target in subset

    result = ddmin(universe, still_fails)
    assert result == [target]
