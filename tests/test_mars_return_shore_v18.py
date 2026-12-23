from experiments.mars_return_v18 import Life
from experiments.shore_mars_return_v18 import ready


def test_shore_requires_survival_gate_and_usable_exit():
    a = Life(1, "multi")
    dry = dict(
        here="grass",
        near=dict(right="sand", left="water", down="occupied", up="edge"),
        dead=False,
    )
    a.explorer.walk["sand"] = True
    assert not ready(a, dry)
    a.gate = 42
    assert not ready(a, dict(dry, dead=True))
    assert not ready(a, dict(dry, here="water"))
    assert ready(a, dry)
    a.explorer.walk["sand"] = False
    assert not ready(a, dry)
