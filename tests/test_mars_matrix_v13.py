"""Synthetic protocol checks. No native simulator is started."""

import pytest

pytest.importorskip("mars")
from experiments.mars_matrix_v13 import (
    ROOTS,
    HIST,
    ARMS,
    ACTIONS,
    KEY,
    UNIT,
    WOODS,
    SCOPE,
    identities,
    state,
    goal,
    graphs,
    catalog,
    KnowledgeEvidence,
    menu,
    select,
    reduction,
    script_spec,
    SCRIPT,
)


def fixture(a, s):
    target = goal(a).key
    return dict(
        row=dict(
            before_state=state(s),
            after_state={target: not bool(set(s) & {"table", "furnace", "wood"})},
            public_observation=dict(executed=True, action=a),
            environment_scope=dict(scope=SCOPE),
            intervention_metadata=dict(target=target, window=1),
            evidence_validity="valid",
        )
    )


def test_split():
    for r in ROOTS:
        p, e = identities(r)
        for a in ACTIONS:
            seen = {frozenset(s) for h in HIST for s in p["history"][h][a]}
            other = {frozenset(s) for s in p["ref"][a] + e[a]}
            assert len(other) == 32 and not seen & other and min(map(len, other)) == 2


def test_mirror():
    p, _ = identities(0)
    ids = {v: v for v in ("table", "furnace")}
    forecasts = {
        m: {"furnace": dict(q=5 / 6, delta=0.75)}
        for m in ("independent", "adaptive", "pooled")
    }
    for h in ("alpha", "beta"):
        rows = {a: [fixture(a, s) for s in p["history"][h][a]] for a in ACTIONS}
        gs = graphs(rows)
        ref = KnowledgeEvidence(**rows[ACTIONS[0]][0]["row"])
        assert script_spec(ref, "table").program_spec["program"] == SCRIPT
        opts, _ = menu(gs, p["ref"], None, catalog(ref, ACTIONS[0]), WOODS)
        assert sorted(v[WOODS[0]]["m"] for v in opts.values()) == [0, 3]
        assert sorted(v[WOODS[0]]["bits"] for v in opts.values()) == pytest.approx(
            [0.362051, UNIT], abs=1e-6
        )
        chosen = {
            arm: select(arm, opts, "table", ids, forecasts, 1)["target"] for arm in ARMS
        }
        assert (
            chosen["main"] == chosen["rule"] == ("furnace" if h == "alpha" else "table")
        )
        assert chosen["coverage"] == chosen["count"] == chosen["reuse"] == "table"
        assert chosen["progress"] == "furnace" and chosen["no_info"] is None


def test_gain_and_ties():
    g = graphs({a: [fixture(a, [])] for a in ACTIONS})[ACTIONS[0]].graph
    assert reduction(g, KEY["table"], [["table"]]) == pytest.approx(2 / 9)
    assert reduction(g, KEY["table"], [["tree"]]) == pytest.approx(0)
    for arm in ARMS:
        assert select(arm, {}, None, {}, {}, 3)["target"] is None
    z = dict(bits=UNIT, rule=UNIT, gain=0.0)
    o = {"x": {"a": z, "b": z}, "y": {"a": z}}
    f = {"independent": {"x": dict(q=0.5, delta=0.1)}}

    def choose(arm):
        return select(arm, o, "y", dict(x="x", y="y"), f, 77)

    assert choose("coverage")["tie"] and choose("coverage")["target"] == "y"
    assert choose("brier")["target"] is None
    o["x"] = {str(i): z for i in range(7)}
    assert "x" not in choose("main")["bids"]
