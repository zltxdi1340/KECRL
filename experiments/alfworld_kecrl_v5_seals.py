"""Hash-checked v5 cost and paired-snapshot seals. No environment imports."""

from hashlib import sha256
import json
from pathlib import Path
import re

STAGE1 = "alfworld-v5-stage1-costs-v1"
STAGE2 = "alfworld-v5-stage2-paired-v1"
CHANNELS = ("probe", "training", "qualification", "reuse")
GRADIENTS = ("target_gradient_updates", "spt_source_gradient_updates", "spt_source_optimizer_updates")
DEFAULT_ORDER = ("P0", "L0", "W0", "H0", "C0", "D0", "W1", "P1", "C1", "L1", "H1", "D1")
SLOTS = frozenset(DEFAULT_ORDER)
ACQUISITION_SLOT = dict(countertop="P0", sidetable="P1", microwave="H0", fridge="C0")


def payload(body):
    return (json.dumps(body,sort_keys=True,indent=2,allow_nan=False,ensure_ascii=False)+"\n").encode()


def digest(body):
    return sha256(payload(body)).hexdigest()


def sha(text):
    return isinstance(text,str) and re.fullmatch("[a-f0-9]{64}",text) is not None


def counter(value):
    return type(value) is int and value>=0


def costs(rows):
    if set(rows)!=set(CHANNELS) or any(not counter(v) for v in rows.values()):
        raise ValueError("invalid disjoint interaction counts")
    return {**rows,"total":sum(rows.values())}


def partition(billed, physical):
    if costs({k:billed[k] for k in CHANNELS})!=billed or costs({k:physical[k] for k in CHANNELS})!=physical:
        raise ValueError("channel/total mismatch")
    if any(billed[k]<physical[k] for k in CHANNELS) or billed["total"]>48000:
        raise ValueError("illegal protocol charge")


def verify_module_hashes(weights):
    if not isinstance(weights,dict) or any(not isinstance(key,str) or not sha(val) for key,val in weights.items()):
        raise ValueError("invalid qualified module catalogue")


def stage1_body(cell):
    physical=costs(cell["native"]["steps"])
    billed=costs(cell["steps"])
    partition(billed,physical)
    if cell["native"]["resets"]["final_test"] or billed["total"]>40800 or physical["total"]!=cell["native"]["total"]:
        raise ValueError("invalid Stage 1 role or reserved balance")
    out=dict(schema=STAGE1,key=list(cell["key"]),protocol=billed,physical=physical,
             cross_slot_qualified_module_reuses=cell["cross_slot_qualified_module_reuses"],
             module_sha256=cell["qualified_module_sha256"],
             knowledge_guard_transitions={
                 scope:dict(slot_id=ACQUISITION_SLOT[scope],first_confirmed_floor=next((
                     event["floor"] for event in events if event["status"]=="confirmed"),None),
                     posterior_fallbacks=sum(event["status_before"]=="confirmed" and event["status"]!="confirmed"
                                             for event in events),final_guard_open=events[-1]["gate_open"])
                 for scope,events in cell.get("knowledge_history",{}).items() if scope in ACQUISITION_SLOT and events})
    for label in GRADIENTS:
        out[label]=cell[label]
    validate_stage1(out)
    return out


def validate_stage1(body):
    if body["schema"]!=STAGE1 or len(body["key"])!=6:
        raise ValueError("wrong Stage 1 seal")
    partition(body["protocol"],body["physical"])
    if body["protocol"]["total"]>40800:
        raise ValueError("terminal reserve exceeded")
    if any(not counter(body[k]) for k in (*GRADIENTS,"cross_slot_qualified_module_reuses")):
        raise ValueError("invalid gradient/module count")
    verify_module_hashes(body["module_sha256"])
    for scope,event in body["knowledge_guard_transitions"].items():
        if (event["slot_id"]!=ACQUISITION_SLOT.get(scope) or not counter(event["posterior_fallbacks"])
                or type(event["final_guard_open"]) is not bool
                or event["first_confirmed_floor"] is not None and not counter(event["first_confirmed_floor"])):
            raise ValueError("unbound acquisition timeline")
    return body


def index_outcomes(rows):
    found={}
    for row in rows:
        key=row["slot_id"],row["episode_id"]
        if (key in found or key[0] not in SLOTS or not isinstance(key[1],str) or not key[1]
                or type(row["success"]) is not bool or not counter(row["steps"])):
            raise ValueError("duplicate/invalid slot episode outcome")
        found[key]=row["success"],row["steps"]
    return found


def stage2_body(seal, online, terminal, before_hashes, after_hashes):
    validate_stage1(seal)
    verify_module_hashes(before_hashes)
    verify_module_hashes(after_hashes)
    if not before_hashes==after_hashes==seal["module_sha256"]:
        raise ValueError("frozen Module weight SHA changed")
    first,last=index_outcomes(online),index_outcomes(terminal)
    if not first or first.keys()!=last.keys() or {slot for slot,_ in first}!=SLOTS:
        raise ValueError("paired snapshots must contain the same nonempty episode roster across all slots")
    pairs=[]
    for (slot,episode_id), (a,x) in sorted(first.items()):
        b,y=last[slot,episode_id]
        pairs.append(dict(slot_id=slot,episode_id=episode_id,online_success=a,terminal_success=b,
                          online_steps=x,terminal_steps=y))
    evaluation_steps=sum(row["online_steps"]+row["terminal_steps"] for row in pairs)
    if evaluation_steps>7200 or evaluation_steps+seal["protocol"]["total"]>48000:
        raise ValueError("terminal reserve exceeded")
    return dict(schema=STAGE2,key=seal["key"],stage1_sha256=digest(seal),pairs=pairs,
                module_sha256_before=before_hashes,module_sha256_after=after_hashes,
                module_weights_unchanged=True,
                scoring_physical_steps=evaluation_steps)


def validate_stage2(seal, body):
    p=body["pairs"]
    rebuilt=stage2_body(seal,[dict(slot_id=r["slot_id"],episode_id=r["episode_id"],success=r["online_success"],
                                   steps=r["online_steps"]) for r in p],
                             [dict(slot_id=r["slot_id"],episode_id=r["episode_id"],success=r["terminal_success"],
                                   steps=r["terminal_steps"]) for r in p],
                             body["module_sha256_before"],body["module_sha256_after"])
    if rebuilt!=body:
        raise ValueError("Stage 2 pair/Stage 1 seal mismatch")
    return body


def write_seal(path, body):
    path=Path(path)
    with path.open("xb") as handle:
        handle.write(payload(body))
    path.chmod(0o444)
    return digest(body)


def read_seal(path, expected_sha):
    raw=Path(path).read_bytes()
    if not sha(expected_sha) or sha256(raw).hexdigest()!=expected_sha:
        raise ValueError("seal SHA mismatch")
    value=json.loads(raw)
    if payload(value)!=raw:
        raise ValueError("noncanonical seal")
    return value
