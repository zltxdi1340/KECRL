import pytest
from experiments.transfer_advice_v40 import advice


def test_absent_repeat_and_nonidentical_outcomes():
    cells = [[0, 0] for _ in range(16)]
    order = [3, 2, 1, 0]
    cells[7] = [0, 1]
    assert advice(cells, "coal", order, True) == 0
    assert advice(cells, "coal", order, False) == 4
    cells[6] = [1, 4]
    assert advice(cells, "coal", order, True) == 0
    cells[5] = [0, 2]
    assert advice(cells, "coal", order, True) == 2
    assert advice(cells, "iron", order, True) == 0
    with pytest.raises(AssertionError):
        advice(cells[:-1], "coal", order, True)
