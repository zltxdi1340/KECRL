import pytest
from experiments.audit_mars_worlds_v37 import verify_empty


def test_certified_zero():
    m = {}
    verify_empty(m, [dict(records=[dict(d=dict(kind="walk"), events=[{}])])], 1)
    assert m == dict(tech_try=0, invalid=0)


@pytest.mark.parametrize(
    "metrics,kind,n",
    [
        ({}, "tech_try", 1),
        ({}, "walk", 2),
        ({"invalid": 0}, "walk", 1),
        ({"tech_try": 0}, "walk", 1),
    ],
)
def test_inconsistent_or_incomplete(metrics, kind, n):
    with pytest.raises(AssertionError):
        verify_empty(metrics, [dict(records=[dict(d=dict(kind=kind), events=[{}])])], n)
