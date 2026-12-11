"""Independent read-only audit of the versioned Phase 3 journal."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path

from experiments.alfworld_kecrl_v3_workers import split_for
from src.environments.alfworld_kecrl_adapter_v1 import COUNTERS, ROLES


def source_binding():
    paths = [Path("configs/alfworld_kecrl_v1_formal_freeze.json"), *sorted(Path("experiments").glob("alfworld_kecrl_v3_*.py")),
             Path("src/environments/alfworld_kecrl_adapter_v3.py")]
    parent = json.loads(paths[0].read_text())
    result = {str(path): sha256(path.read_bytes()).hexdigest() for path in paths}
    for filename, expected in parent["dependency_sha256"].items():
        if sha256(Path(filename).read_bytes()).hexdigest() != expected:
            raise PermissionError(f"Phase 2 dependency changed: {filename}")
        result[filename] = expected
    return result


def audit(run, protocol):
    from experiments.alfworld_kecrl_v3_engine import CAPS, LIMIT

    split = split_for(protocol)
    schedule = protocol["orders"][run["order"]]
    task_by_id = {task["id"]: task for task in protocol["tasks"]}
    counts, resets, slot_counts = Counter(), Counter(), Counter()
    committed, modules, registered, episodes = {}, {}, {}, {}
    outcomes = defaultdict(dict)
    owners, finished = {}, set()
    position, phase, sealed, native_success, reused = -1, -1, True, 0, 0
    for index, event in enumerate(run["events"]):
        kind = event["event"]
        if kind == "position":
            if not sealed or event["position"] != position + 1:
                raise PermissionError("unsealed or nonconsecutive position")
            position += 1
            if position >= len(schedule) or event["task"] != schedule[position]:
                raise PermissionError("slot order mismatch")
            phase, sealed = -1, False
            continue
        if sealed:
            raise PermissionError("event beyond a sealed position")
        if kind == "reset":
            role, channel, game = event["role"], event["kind"], event["game"]
            if (role, channel) not in {("development", "training"), ("qualification", "qualification"), ("development", "reuse")}:
                raise PermissionError("sealed or invalid role in development journal")
            floor = split.validate(game, role)
            if game in protocol["corpus"]["excluded_smoke_games"]:
                raise PermissionError("excluded case in Phase 3")
            stage = {"training": 0, "qualification": 1, "reuse": 2}[channel]
            if stage < phase:
                raise PermissionError("learning phase reopened")
            phase = stage
            if channel == "training":
                if owners.setdefault(game, position) != position:
                    raise PermissionError("old task reread for training")
                if event["key"].startswith("task:"):
                    task = task_by_id[schedule[position]]
                    if (Path(game).parts[1].rsplit("-", 4)[0] != task["family"]
                            or sha256(game.encode()).digest()[0] % 2 != task["shard"]):
                        raise PermissionError("task game differs from the bound task shard")
            if channel == "qualification" and (event["key"] not in committed or committed[event["key"]]["position"] != position):
                raise PermissionError("qualification opened before candidate commitment")
            episodes[index] = dict(position=position, role=role, channel=channel, floor=floor, key=event["key"], steps=0, done=False)
            resets[role] += 1
        elif kind == "step":
            episode = episodes[event["episode"]]
            if episode["position"] != position or episode["done"]:
                raise PermissionError("step after termination or beyond active slot")
            episode["steps"] += 1
            episode["done"] = event["terminated"] or event["truncated"]
            episode["reward"] = event["reward"]
            channel = episode["channel"]
            counts[channel] += 1
            slot_counts[position, channel] += 1
            if slot_counts[position, channel] > CAPS[channel] or episode["steps"] > 60 or sum(counts.values()) > LIMIT:
                raise PermissionError("native interaction cap exceeded")
            native_success += int(channel == "training" and event["reward"] == 1)
        elif kind == "candidate":
            if phase > 0 or event["spi"] in committed or event["family"] in registered:
                raise PermissionError("candidate reselection")
            committed[event["spi"]] = dict(sha=event["sha256"], position=position, family=event["family"])
            registered[event["family"]] = event["spi"]
        elif kind == "qualification_outcome":
            episode = episodes[event["episode"]]
            if (event["spi"] != episode["key"] or episode["channel"] != "qualification"
                    or episode["position"] != position or episode["floor"] in outcomes[event["spi"]]):
                raise PermissionError("duplicate or unrelated qualification outcome")
            if event["outcome"] in {"success", "failure"} and episode["steps"] == 0:
                raise PermissionError("qualification without a native step")
            outcomes[event["spi"]][episode["floor"]] = event["outcome"]
        elif kind == "module":
            candidate = committed[event["spi"]]
            results = list(outcomes[event["spi"]].values())
            path = Path(event["artifact"]).resolve()
            if (phase != 1 or candidate["position"] != position or candidate["sha"] != event["sha256"]
                    or candidate["family"] != event["family"] or event["module"] in modules
                    or len(results) != 3 or results.count("success") < 2 or set(results) - {"success", "failure"}
                    or not path.is_relative_to(Path("checkpoints/alfworld-kecrl-v1").resolve())
                    or path.stat().st_mode & 0o222 or sha256(path.read_bytes()).hexdigest() != candidate["sha"]):
                raise PermissionError("invalid Module admission or artifact")
            modules[event["module"]] = candidate["sha"]
        elif kind == "score":
            episode = episodes[event["episode"]]
            if (event["episode"] in finished or episode["position"] != position or episode["channel"] != "reuse"
                    or event["module"] not in modules or (event["outcome"] == "success") != (episode.get("reward") == 1)):
                raise PermissionError("score without a compatible logged execution")
            finished.add(event["episode"])
            reused += int(event["capability"])
        elif kind == "snapshot":
            if event["modules"] != modules:
                raise PermissionError("non-append-only library snapshot")
            sealed = True
        else:
            raise PermissionError("unexpected phase 3 journal event")
    expected = dict(steps={kind: counts[kind] for kind in COUNTERS}, resets={role: resets[role] for role in ROLES},
                    total=sum(counts.values()), limit=LIMIT)
    if (not sealed or expected != run["ledger"]
            or any(meta["channel"] == "reuse" and key not in finished for key, meta in episodes.items())):
        raise PermissionError("incomplete journal or ledger mismatch")
    return dict(slots=position + 1, modules=len(modules), reuse_witnesses=reused, native_training_success=native_success,
                ledger=expected, qualification={key: values for key, values in outcomes.items()})


if __name__ == "__main__":
    from experiments.alfworld_kecrl_v3_engine import PARENT

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("journal", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(json.loads(args.journal.read_bytes()), json.loads(PARENT.read_bytes())["protocol"]),
                     indent=2, ensure_ascii=False))
