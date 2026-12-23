from hashlib import sha256
from statistics import mean
import pytest

from experiments import icml_claims_v1 as claims


def terminal(ids, wins, steps=1):
    return [dict(scene_id=x, success=i < wins, steps=steps) for i, x in enumerate(ids)]


def test_interaction_is_paired_and_not_full_minus_static():
    panel = list("abcdefgh")
    rows = [dict(root=r, arm=a, terminal=terminal(panel, 1 + i + (r % 2 if i == 3 else 0)))
            for r in claims.A_ROOTS for i, a in enumerate(claims.A_ARMS)]
    result = claims.interaction(rows[::-1], panel)
    assert result["synergy"] and result["interaction"]["mean"] == 1/16
    assert result["rates"]["Full"] == 4.5/8
    for row in rows:
        if row["arm"] == "Full":
            row["terminal"] = terminal(panel, 4)
    result = claims.interaction(rows, panel)
    assert not result["synergy"] and result["interaction"]["ci95"] is None
    with pytest.raises(ValueError):
        claims.interaction(rows[1:], panel)
    rows[0]["terminal"].reverse()
    with pytest.raises(ValueError):
        claims.interaction(rows, panel)


def test_role_and_strict_threshold():
    for groups in (dict(dev=[1], final=[1]), dict(q=[2], final=[3, 3]), dict(dev=[4])):
        with pytest.raises(ValueError):
            claims.check_roles(groups, [4])
    assert not claims.passes({"lower975": -1/24}, -claims.DELTA)
    assert not claims.passes(claims.interval([1]*48), 0)


def unit(root, arm, wins, fallback=False):
    plan = claims.b_roster(root)
    blocks = {}
    trained = list(claims.SLOTS)
    weights = {s: sha256(f"{root}/{s}".encode()).hexdigest() for s in trained}
    for slot in claims.SLOTS:
        s, q = "support/" + slot, "qualify/" + slot
        blocks[s] = [dict(scene_id=x, usable=True, steps=3) for x in plan[s]]
        blocks[q] = [dict(scene_id=x, status="success", handoff_observed=True, preset_heading=i%4, steps=4,
                          before=weights[slot], after=weights[slot])
                     for i, x in enumerate(plan[q])]
    if arm == "D":
        blocks["reuse"] = blocks.pop("qualify/wood_refill")
        if fallback:
            blocks["fallback"] = [dict(t, scene_id=x) for t, x in zip(blocks["reuse"], plan["fallback"])]
            blocks["reuse"][0]["status"] = "contract_violation"
        else:
            trained.remove("wood_refill")
            del weights["wood_refill"]
        for t in blocks["reuse"]:
            t.update(before=weights["wood_open"], after=weights["wood_open"])
    for key in ("before", "after"):
        blocks[key] = [dict(scene_id=x, steps=5) for x in plan["retention"]]
    steps = 7 + (root % 2) if arm == "D" else 10
    final = terminal(plan["terminal"], wins, steps)
    for t in final:
        t["reuse_weight"] = weights["wood_open"] if arm == "D" and not fallback else None
    return dict(root=root, arm=arm, terminal=final, probe=50, weights=weights,
                knowledge="a"*64, support_digest="e"*64,
                blocks=blocks, trained=trained, registered=sorted(trained), updates=48*len(trained),
                extended=arm == "D" and not fallback, wall_ms=9000,
                physical=50+72*3+288*4+16*5+24*steps+192*int(fallback))


def test_physical_fallback_and_failed_registration():
    r = unit(claims.B_ROOTS[0], "D", 0, True)
    r["blocks"]["fallback"][1]["status"] = "unresolved"
    r["registered"].remove("wood_refill")
    out = claims.replay(r)
    assert out["fallback_attempt"] and not out["extended"] and out["updates"] == 288
    assert out["costs"] == dict(probe=50, sampling=216, qualification=960, reuse=192,
                                fallback=192, retention=80, terminal=192)
    assert out["rate"] == 0
    r["physical"] -= 192
    with pytest.raises(ValueError):
        claims.replay(r)


@pytest.mark.parametrize("bad", ["missing", "double", "cross", "bool", "update", "heading", "unqualified", "thaw", "wrong_call", "no_digest"])
def test_corrupt_receipt(bad):
    row = unit(claims.B_ROOTS[0], "D", 23)
    blocks = row["blocks"]
    if bad == "missing":
        del blocks["reuse"]
    if bad == "double":
        blocks["fallback"] = blocks["reuse"]
    if bad == "cross":
        row["terminal"][0]["scene_id"] = blocks["reuse"][0]["scene_id"]
    if bad == "bool":
        row["terminal"][0]["success"] = 1
    if bad == "update":
        row["updates"] = 288
    if bad == "heading":
        blocks["reuse"][0]["preset_heading"] = True
    if bad == "thaw":
        blocks["reuse"][0]["after"] = "e"*64
    if bad == "wrong_call":
        row["terminal"][0]["reuse_weight"] = row["weights"]["forge_stone"]
    if bad == "no_digest":
        row["knowledge"] = ""
    if bad == "unqualified":
        blocks["qualify/wood_open"][0]["status"] = "unresolved"
    with pytest.raises(ValueError):
        claims.replay(row)


def test_two_gates_and_paired_costs():
    rows = [unit(r, a, 20 + (r%3-1 if a == "D" else 0)) for r in claims.B_ROOTS for a in "CD"]
    result = claims.reuse(rows)
    assert result["noninferior"] and result["saves_steps"]
    assert result["total_steps_C_D"] == 2880
    assert result["arms"]["D"]["reuse_calls"] == 48*24
    assert result["arms"]["D"]["extended"] == 48
    assert result["arms"]["C"]["updates"] - result["arms"]["D"]["updates"] == 48**2
    for row in rows:
        if row["arm"] == "D":
            for t in row["terminal"]:
                t["steps"] += 4
                row["physical"] += 4
    expensive = claims.reuse(rows)
    assert expensive["noninferior"] and not expensive["saves_steps"]
    for row in rows:
        if row["arm"] == "D":
            for t in row["terminal"]:
                t["steps"] -= 4
                row["physical"] -= 4
            row["terminal"][0]["success"] = False
            row["terminal"][1]["success"] = False
    bad = claims.reuse(rows)
    assert not bad["noninferior"] and not bad["saves_steps"] and bad["steps_C_D"]["lower975"] > 0
    with pytest.raises(ValueError):
        claims.reuse(rows + rows[:1])
    rows[0]["blocks"]["support/wood_open"][0]["usable"] = False
    with pytest.raises(ValueError):
        claims.reuse(rows)


def test_scipy_reference():
    stats = pytest.importorskip("scipy.stats")
    for n in (40, 48):
        x = [i % 5 - 1 for i in range(n)]
        ci = stats.ttest_1samp(x, 0).confidence_interval()
        assert claims.interval(x)["ci95"] == pytest.approx(tuple(ci))
        assert claims.interval(x)["mean"] == mean(x)


def test_missing_old_module_takes_cold_path():
    row = unit(claims.B_ROOTS[0], "C", 0)
    row["arm"] = "D"
    row["blocks"]["qualify/wood_open"][0]["status"] = "failure"
    for t in row["blocks"]["qualify/wood_open"][1:5]:
        t["status"] = "failure"
    row["registered"].remove("wood_open")
    out = claims.replay(row)
    assert not out["extended"] and not out["fallback_attempt"]
    assert out["updates"] == 288 and "reuse" not in out["costs"]


def test_scipy_replay_from_raw_rows():
    stats = pytest.importorskip("scipy.stats")
    rows = [unit(r, a, 20 + (r % 3 - 1 if a == "D" else 0), fallback=a == "D" and r % 6 == 0)
            for r in claims.B_ROOTS for a in "CD"]
    out = claims.reuse(rows)
    c, d = rows[::2], rows[1::2]
    wins = [sum(t["success"] for t in u["terminal"]) / 24 for u in rows]
    ci = stats.ttest_rel(wins[1::2], wins[::2], alternative="greater").confidence_interval(.975)
    costs = [sum(t["steps"] for group in [*u["blocks"].values(), u["terminal"]] for t in group)
             + u["probe"] for u in rows]
    step_ci = stats.ttest_rel(costs[::2], costs[1::2]).confidence_interval()
    assert out["success_D_C"]["lower975"] == pytest.approx(ci.low)
    assert out["noninferior"] == (ci.low > -1/24)
    assert out["total_ci95"] == pytest.approx([len(c)*v for v in step_ci])
    assert out["saves_steps"] == (ci.low > -1/24 and step_ci.low > 0)
    assert out["updates_C_D"] == sum(a["updates"] - b["updates"] for a, b in zip(c, d))
