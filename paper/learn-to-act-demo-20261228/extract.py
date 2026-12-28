"""Export a small read-only selection of released trajectories. Standard library only."""
import csv
import gzip
import hashlib
import io
import json
import math
from pathlib import Path

DIR = Path(__file__).resolve().parent
ROOT = DIR.parents[1]
M = "results/icml-v30-20261225/formal"
C = "results/crafter-knowledge-formal-v2-native-20261203"
A = "results/icml-alf-v6-20261219"
L = "paper/icml-2027-acquisition-20261226"
PINS = {
    f"{M}/online.json": "c0fdc5f3779b60b49fe066ceb6df53030127102330d0853befe7e973cd69c8d5",
    f"{C}/knowledge-stage-artifact-inventory-v2.json": "d4b70c5a2cea76255844d02ad79337bd320d963415eaea949cefccd170ce0c13",
    f"{A}/score/2026122101/score.json": "8a36d98e855708ec99f697484baf7d2e647677b2e8557dbf554bf043457a936f",
    f"{L}/example.csv": "73b0f1481ed36ee6b833bd741d32d03ccf89433a35a87300e8161d7fb264fd1d",
    f"{L}/acquisition.csv": "5ea61a6de020eebfdb72415f0dc0360657ec176ee52df9df05ab7a1489a4ce8d",
    f"{L}/native_cells.csv": "544054e31547254b55d9d7053507eca6cce4a2433844fbd3c446b3427aeb75bc",
}


def require(test, msg):
    if not test:
        raise ValueError(msg)


def read(path):
    buf = (ROOT / path).read_bytes()
    require(hashlib.sha256(buf).hexdigest() == PINS[path], path)
    if path.endswith(".csv"):
        return list(csv.DictReader(io.StringIO(buf.decode())))
    return json.loads(gzip.decompress(buf) if path.endswith(".gz") else buf)


def mars():
    path = f"{M}/online/0-v30.gz"
    PINS[path] = read(f"{M}/online.json")["files"][path]
    life = read(path)[0]
    memory, output = {}, []
    delta = {"up": (0, -1), "down": (0, 1), "right": (1, 0), "left": (-1, 0)}

    def snapshot(obs):
        x, y = obs["pos"]
        memory[x, y] = obs["here"]
        for name, (dx, dy) in delta.items():
            memory[x + dx, y + dy] = obs["near"][name]
        local = [[a, b, z] for (a, b), z in memory.items() if abs(x-a) <= 5 and abs(y-b) <= 3]
        return dict(pos=[x, y], facing=obs["facing"], tiles=local, hp=obs["inventory"]["health"])

    t, last = 0, snapshot(life["initial"])
    for r in life["records"]:
        d, start, before = r["d"], t + 1, last
        for event in r["events"]:
            t += 1
            last = snapshot(event["after"])
        if start < 137:
            continue
        if start > 177:
            break
        menu = r.get("menu", {}).get("hard", [])
        if menu:
            picked = [a for a in menu if a[:3] == [d.get(k) for k in ("kind", "direction", "family")]]
            require(picked and max(a[-1] for a in menu) == picked[0][-1] == d["score"], start)
        if d["kind"] == "practice":
            val = d["q"] * (.6*d["gain"] + .4*d["capacity"]) - .045*d["cost"] + d["embedded"]
            require(math.isclose(d["score"], val, abs_tol=1e-9), start)
        if d["kind"] == "reuse":
            v = next(a for a in d["values"] if a["direction"] == d["direction"])
            require(math.isclose(d["score"], .32*v["need"]/len(d["actions"])), start)
        output.append(dict(start=start, end=t, before=before, after=last, d=d, menu=menu,
                           actual=[e["action"] for e in r["events"]], result=r["result"]))
    by_step = {r["start"]: r for r in output}
    require([by_step[k]["result"]["success"] for k in (155,157,159,161,164,167)] ==
            [False,False,True,True,True,True], "water")
    require([r["end"] for r in output if r["result"].get("registered")] == [166], "registration")
    return output


def crafter():
    first = read(f"{C}/knowledge-stage-artifact-inventory-v2.json")["root_artifact_inventory"][0]
    require(int(first["root_seed"]) == 2026120301, "root")
    def get(name):
        path = f"{C}/run/knowledge/2026120301/{name}"
        PINS[path] = first["files"][name]["sha256"]
        return read(path)
    events = get("confirmation-events.json")
    probes = get("confirmation-probe-archive.json")["payloads"].values()
    out = []
    for lane, key, target in [("wrong_wood2","item","wood"), ("verify_wood1","item","wood"),
                              ("verify_wood1","object","table")]:
        rows = [e for e in events if e["lane"] == lane and e["query"]["predicate"].get(key) == target]
        require(len(rows) == 13, lane)
        e = rows[0]
        aid = e["result"]["attempt_id"]
        def state(s):
            inv = s["inventory"]
            return [inv["wood"], inv["stone"], inv["wood_pickaxe"], s["nearby"]["table"]]
        pairs = [(state(p["before_state"]), state(p["after_state"]), p["intervention_metadata"]["outcome"])
                 for p in probes if p["intervention_metadata"]["attempt_id"] == aid]
        require(len(pairs) == 2 and pairs[0] == pairs[1], aid)
        before, after, verdict = pairs[0]
        out.append(dict(before=before, after=after, outcome=verdict, attempt=aid.split(":")[-1],
                        predicate=e["query"]["predicate"], steps=e["result"]["actual_steps"]))
    require([r["after"][2] for r in out] == [1,0,0], "wood probe")
    return out


def alf():
    arms = read(f"{A}/score/2026122101/score.json")["data"]["arms"]
    ret = []
    for i, t in enumerate(arms["Full"]["trials"]):
        trials = {name: group["trials"][i] for name,group in arms.items()}
        require(all(x["game"] == t["game"] for x in trials.values()), i)
        require({name for name,x in trials.items() if x["success"]} ==
                ({"Full"} if i < 4 else {"Full","S-only"}), i)
        data = {k:dict(ok=v["success"], commands=[d["chosen"] for d in v["decisions"]])
                for k,v in trials.items()}
        for run in data.values():
            require(any(a.startswith("take ") for a in run["commands"]), i)
            require(run["commands"][-1].startswith("move ") if run["ok"] else len(run["commands"])==60, i)
        ret.append(dict(id=t["game"].split("/")[-3].split("-")[-1], arms=data))
    return ret


def wood():
    frames = [[449,449],[1305,1305],[1306,1306],[1309,1314],[1325,1330],[1465,1390],[1738,1396]]
    events = {(r["branch"],int(r["step"])):r for r in read(f"{L}/example.csv")}
    ret = []
    for left,right in frames:
        rs = []
        for arm, step in zip(("full","other"), (left,right)):
            r = events["prefix" if step == 449 else arm,step]
            rs.append({k:r[k] for k in ("step","life","action","source","facing","score","probe_score",
                                        "wood","pick","stone","wood_after","pick_after","stone_after")})
        ret.append(rs)
    require([ret[-1][i]["life"] for i in (0,1)] == ["1","0"], "wood")
    return ret


def advice():
    # Same eligibility and tie order as experiments/audit_advice_coverage_v40.py.
    tools = ("none","wood_pickaxe","stone_pickaxe","iron_pickaxe")
    rows = {(int(r["root"]),r["arm"]):r for r in read(f"{L}/acquisition.csv")}
    eligible = {(r["world"], int(r["stream"]), r["arm"], r["mineral"], tools.index(r["tool"])):int(r["n"])
                for r in read(f"{L}/native_cells.csv") if int(r["n"]) >= 2 and r["n"] == r["h"]}
    result, sums = [], [0]*5
    for i in range(48):
        base = rows[i,"mask"]
        world, goal = base["world"],base["goal"]
        rec = dict(world=world, goal=goal, root=i, order=base["tool_order"])
        for k in ("mask","foK","tool0","tool1","tool2","tool3","fixedK","poolK"):
            r = rows[i,k]
            rec[k] = [r["chosen_tools"],r["qualification"]]
        for branch in ("full","no_reuse","memory","wood","other"):
            rec[branch] = []
            for stream in range(12):
                key = next((key for t in base["tool_order"]
                            if (key:=(world,stream,branch,goal,int(t))) in eligible),None)
                rec[branch].append([key[-1],eligible[key]] if key else None)
                if branch != "full":
                    continue
                def outcome(k):
                    q = rec[k][1]
                    return (8+16*(q.index("4") if "4" in q else 4), int("4" in q))
                old, ok = outcome("mask")
                new, passed = outcome("tool"+str(key[-1]) if key else "mask")
                gain = old-new
                for j,v in enumerate([1,bool(key),gain>0,gain,passed-ok]):
                    sums[j]+=v
        result.append(rec)
    require(sums == [576,132,20,528,10], sums)
    return result


def export():
    data = dict(mars=mars(), crafter=crafter(), alf=alf(), wood=wood(), advice=advice(), pins=PINS)
    (DIR/"data.json").write_text(json.dumps(data, ensure_ascii=False, indent=1)+"\n", encoding="utf-8")


if __name__ == "__main__":
    export()
