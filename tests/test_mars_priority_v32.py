from experiments.audit_mars_priority_v32 import PICK, SWORD, summarize, opportunity


def test_no_opportunity_is_not_evidence_for_selection():
    rows = [
        dict(
            chosen=PICK,
            shadow=SWORD,
            allowed=bool(n),
            alternate=bool(n),
            size=2,
            count=n,
            pair=False,
        )
        for n in (0, 2)
    ]
    s = summarize(rows)
    assert s["mixed"] == s["lift"] == 0
    assert s["allowed"] == s["expected"] == 1


def test_weight_by_same_menu_and_condition_on_need():
    rows = [
        dict(
            chosen=PICK,
            shadow=SWORD,
            allowed=True,
            alternate=False,
            size=4,
            count=1,
            pair=False,
        ),
        dict(
            chosen=SWORD,
            shadow=PICK,
            allowed=True,
            alternate=True,
            size=2,
            count=2,
            pair=True,
            need=["coal"],
            full=0,
            recent=-1,
        ),
    ]
    s = summarize(rows)
    assert s["lift"] == 0.75 and s["gain"] == 1 and s["mixed"] == 1
    assert s["need_sword"] == s["need_full_0"] == s["need_recent_-1"] == 1
    assert s["other"] == 0


def test_score_order_and_feasibility_are_separate(monkeypatch):
    monkeypatch.setattr(
        "experiments.audit_mars_priority_v32.feasible", lambda p, k: True
    )
    row = dict(
        d=dict(tech=PICK),
        menu=dict(
            technology=[
                [PICK, 0, 1, 0, 0.5, 0, 1, 0, 0.4],
                [SWORD, 0, 1, 0, 0.4, 0, 1, 0, 0.5],
            ],
            shadow=SWORD,
        ),
    )
    need = {"stone"}
    r = opportunity(row, None, need)
    need.clear()
    assert r["need"] == ["stone"] and r["pair"] and (r["full"], r["recent"]) == (1, -1)


def test_different_mining_feedback_does_not_directly_rescore_manufacture():
    from copy import deepcopy
    from experiments.mars_cold_v32 import Learner
    from src.skills.mars_cold_v32 import RESOURCES, TOOLS

    skill = Learner(11, "persistent").native
    skill.begin(0)
    obs = dict(
        inventory={**dict.fromkeys((*RESOURCES, *TOOLS), 0), "wood": 1},
        near=dict(up="stone", left="table", right="grass", down="path"),
        facing="up",
        dead=False,
        sleeping=False,
        pos=[0, 0],
    )

    def ranks():
        return {k: s for k, _, s, _ in skill.menu(obs) if k in (PICK, SWORD)}

    start = ranks()
    assert len(start) == 2
    skill.observe(1, dict(kind="probe"), obs, "do", deepcopy(obs))
    assert len(skill.responses.rows) == 1 and ranks() == start
    skill.observe(
        2,
        dict(kind="tech_try", tech=PICK, actions=["make_wood_pickaxe"]),
        obs,
        "make_wood_pickaxe",
        deepcopy(obs),
    )
    skill.begin(1)
    assert ranks()[PICK][-1] < ranks()[SWORD][-1]
