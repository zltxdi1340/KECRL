from copy import deepcopy
import pytest
from experiments.audit_mars_timing_v22 import fork, compare, ledger, H


def test_fork_checks_both_prefix_and_outcome():
    g = dict(t=1, k=1, h=0, scale=8, x=[1.0], spi="a", now=True)
    traces = {
        "spaced": {"gates": [g]},
        "pooled": {"gates": [g]},
        "context": {"gates": [dict(g, now=False)]},
        "off": {"gates": []},
    }
    live = dict(values=[8, 2], terminal=False, busy=False)
    death = dict(values=[0, 3], terminal=True, busy=False)
    streams = {"spaced": [live, live, death], "off": [live] * (H + 2)}
    streams["pooled"] = streams["spaced"]
    streams["context"] = streams["off"]
    result = fork(traces, streams)
    assert result["context"]["utility"] == 1 and result["pooled"]["utility"] == -1
    for index in [0, 1, H + 1]:
        bad = deepcopy(streams)
        bad["context"] = list(streams["context"])
        bad["context"][index] = death
        with pytest.raises(AssertionError):
            fork(traces, bad)
    with pytest.raises(AssertionError):
        compare(live, [live], g)


def test_missing_or_duplicate_replay_fails(tmp_path):
    log = tmp_path / "replay.log"
    for n in [0, 1, 2]:
        log.write_text("MATCH 1 2 trial 4 abc 0.1\n" * n)
        with pytest.raises(AssertionError):
            ledger(log, "MATCH")
