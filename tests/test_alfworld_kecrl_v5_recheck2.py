"""Regression gates for full public trajectories and closure accounting."""
from collections import Counter

import torch

from experiments.alfworld_kecrl_planner_v1 import TaskGoal
from experiments.alfworld_kecrl_v4_control import InstanceDetector, atom, request
from experiments.alfworld_kecrl_v5 import KnowledgeRules, planning_options
from experiments.alfworld_kecrl_v5_baselines import CausalHRL, PublicHistory, ReplayAgent, public_action_batch
from experiments.alfworld_kecrl_v5_env import public_commands
from src.environments.alfworld_kecrl_adapter_v1 import PublicObservation, Truth


def scene():
    detector=InstanceDetector()
    detector.instances={"cabinet 1":"openable_container","countertop 1":"fixed_surface"}
    world=((atom("At","cabinet 1"),Truth.TRUE),(atom("At","countertop 1"),Truth.FALSE),
           (atom("Open","cabinet 1"),Truth.FALSE),(atom("Holding","apple 1"),Truth.TRUE))
    return detector,PublicObservation("Your task is to: put an apple in cabinet.",0,world)


def test_public_history_encodes_loop_on_exact_state_and_resets_each_episode():
    detector,obs=scene()
    options=public_commands(obs,detector)
    goal=TaskGoal.parse(obs.text)
    current=PublicHistory()
    empty=public_action_batch(obs,goal,options,history=current)
    chosen="go to countertop 1"
    current.record(goal,obs,chosen,options[chosen],obs)
    later=public_action_batch(obs,goal,options,history=current)
    index=sorted(options).index(chosen)
    assert later[index,255]>0 and later[index,225]<empty[index,225]
    assert torch.equal(empty,public_action_batch(obs,goal,options,history=PublicHistory()))
    actor=ReplayAgent(1)
    with torch.no_grad():
        original=actor.logits(later)
        penalized=actor.distribution_logits(later)
    assert penalized[index]<original[index]


def test_causal_negative_control_uses_same_empirical_protocol():
    detector,_=scene()
    req=request("move","cabinet 1",obj="apple 1",detector=detector)
    causal=CausalHRL()
    exact=KnowledgeRules(True)
    for n,contrast in enumerate([True]*2+[False]*8):
        causal.pair("closed_container",True,contrast,n)
        exact.pair("closed_container",True,contrast,n)
    assert causal.effects["closed_container"][False]==8
    assert not causal.released("closed_container")
    assert "closed_container" not in exact.withdrawn
    assert req is not None


def test_novel_exploration_tie_break_is_shared():
    detector,obs=scene()
    goal=TaskGoal("pear","sidetable")
    # Two alternative unexplored paths, both physically possible.
    extra=(atom("At","shelf 1"),Truth.FALSE)
    obs=PublicObservation(obs.text,obs.turn,(*obs.facts,extra))
    options=public_commands(obs,detector)
    models={r.key:object() for r in options.values()}
    visits=Counter({"countertop 1":1,"cabinet 1":2})
    rules=(CausalHRL(),KnowledgeRules(True))
    assert [planning_options(goal,obs,obs,detector,r,options,models,set(),visits)[0][1].command
            for r in rules]==["go to shelf 1","go to shelf 1"]


def test_formal_snapshot_roundtrip_reuses_frozen_weights(tmp_path):
    import json
    from experiments.alfworld_kecrl_v5 import make_method
    from experiments.alfworld_kecrl_v5_baselines import SharedPolicy
    from experiments.alfworld_kecrl_v5_snapshots import SnapshotStore
    store=SnapshotStore(tmp_path)
    detector,obs=scene()
    req=request("go","countertop 1",detector=detector)
    options=public_commands(obs,detector)
    goal=TaskGoal.parse(obs.text)
    features=public_action_batch(obs,goal,options,history=PublicHistory())
    for name in ("Full","Causal HRL","MTSGI","STRIPS-RL","Unverified-Rule-Update","ER-CRL","Modular-Router"):
        rules,actor=make_method(name,2026121101)
        if name=="Modular-Router":
            actor.end_task(True)
        state=store.save(rules,actor,{req.key:SharedPolicy()})
        restored,control,models=store.restore((2026121101,name,"default","trivalent",0.,0.),json.loads(json.dumps(state)))
        assert restored.eligible(req,obs)==rules.eligible(req,obs)
        assert tuple(models)==(req.key,)
        if control is not None:
            assert torch.equal(control.logits(features),actor.logits(features))


def test_terminal_roster_rejects_training_floor_without_opening_payload():
    import pytest
    from experiments.alfworld_kecrl_v5_execution import require_roster
    from experiments.alfworld_kecrl_v5_seals import DEFAULT_ORDER
    rows={slot:[dict(game=f"task-{601+i}/{slot}-{i}/game.tw-pddl",sha256="a"*64,floor=601+i,
                    episode_id=f"{slot}-{i}") for i in range(5)] for slot in DEFAULT_ORDER}
    require_roster(rows,{22,25})
    with pytest.raises(PermissionError,match="independent"):
        require_roster(rows,{601})
