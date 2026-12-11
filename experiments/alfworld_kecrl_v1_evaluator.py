"""Read-only replay audit for a journal from the trusted native runner."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path

from experiments.alfworld_kecrl_v1_gates import SceneSplit
from src.environments.alfworld_kecrl_adapter_v1 import COUNTERS, ROLES


DRAFT = Path("configs/alfworld_kecrl_v1_protocol_draft.json")
FREEZE = Path("configs/alfworld_kecrl_v1_formal_freeze.json")


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def snapshot_digest(modules):
    return sha256(json.dumps(modules, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def verify_freeze(freeze, expected_sha):
    if digest(freeze) != expected_sha:
        raise PermissionError("freeze digest does not match the independent pin")
    config = json.loads(Path(freeze).read_text())
    for filename, expected in config["dependency_sha256"].items():
        if digest(filename) != expected:
            raise PermissionError(f"frozen dependency differs: {filename}")
    return config


def audit(run, protocol, *, final_manifest=None):
    corpus = protocol["corpus"]
    split = SceneSplit(corpus["floorplans"], {item["family"] for item in protocol["tasks"]})
    counts, resets = Counter(), Counter()
    caps = run["caps"]
    mode = run["mode"]
    if mode not in {"development_smoke", "formal"}:
        raise ValueError("unrecognized execution mode")
    limit = 1200 if mode == "development_smoke" else protocol["budget"]["max_steps_per_run"]
    if run["ledger"]["limit"] != limit or set(caps) != set(COUNTERS):
        raise PermissionError("budget binding differs")
    for key, cap in caps.items():
        if type(cap) is not int or not 0 <= cap <= protocol["budget"]["per_position"][key]:
            raise PermissionError("position cap out of bounds")
    if mode == "formal" and (caps != protocol["budget"]["per_position"] or run["seed"] not in protocol["seeds"]
                             or run["method"] not in protocol["methods"] or run["fp_rate"] not in protocol["noise"]["fp_rates"]):
        raise PermissionError("formal run differs from the locked matrix")
    if mode == "formal" and (not final_manifest or run.get("order") not in protocol["orders"]):
        raise PermissionError("formal audit requires an immutable final scene manifest and order")
    position = -1
    stages = {"training": 0, "probe": 1, "qualification": 2, "reuse": 3}
    phase = -1
    by_position = Counter()
    episodes = {}
    training_owner = {}
    committed, accepted = {}, {}
    qualifications = defaultdict(dict)
    snapshots = {}
    scored = {}
    last = {}
    final = False
    final_steps = 0
    for index, event in enumerate(run["events"]):
        kind = event["event"]
        if not final and position in snapshots and kind not in {"position", "final_seal"}:
            raise PermissionError("position already sealed")
        if kind == "position":
            if final or event["position"] != position + 1:
                raise PermissionError("out-of-order position")
            position += 1
            if mode == "formal" and event["task"] != protocol["orders"][run["order"]][position]:
                raise PermissionError("position task does not match the frozen order")
            phase = -1
        elif kind == "final_seal":
            if mode != "formal" or final or position + 1 != len(protocol["tasks"]) or len(snapshots) != len(protocol["tasks"]):
                raise PermissionError("final scorer opened before all snapshots were sealed")
            final = True
        elif kind == "reset":
            role, channel, game = event["role"], event["kind"], event["game"]
            split.validate(game, role)
            if position < 0 or channel not in ROLES[role] or (role == "final_test") != final:
                raise PermissionError("episode role or timeline violation")
            if mode == "formal" and game in corpus["excluded_smoke_games"]:
                raise PermissionError("development calibration game in formal pool")
            if mode == "formal" and role in {"development", "qualification"}:
                task_id = protocol["orders"][run["order"]][position]
                task = next(item for item in protocol["tasks"] if item["id"] == task_id)
                if Path(game).parts[1].rsplit("-", 4)[0] != task["family"] or sha256(game.encode()).digest()[0] % 2 != task["shard"]:
                    raise PermissionError("development or qualification game is not from the active task")
            if not final:
                if stages[channel] < phase:
                    raise PermissionError("returned to a previous learning phase")
                phase = stages[channel]
            if channel == "training" and training_owner.setdefault(game, position) != position:
                raise PermissionError("old game reset for training or selection")
            if channel == "qualification" and event["key"] not in {item["key"] for item in committed.values() if item["position"] == position}:
                raise PermissionError("qualification opened without a committed candidate")
            episodes[index] = (position, role, channel, game, 0)
            resets[role] += 1
        elif kind == "step":
            episode = event["episode"]
            opened, role, channel, game, steps = episodes[episode]
            if opened != position or episode in scored or ((role == "final_test") != final) or last.get(episode, {}).get("terminated") or last.get(episode, {}).get("truncated"):
                raise PermissionError("cross-position or post-score step")
            if "reward" in event and (type(event["reward"]) is not int or event["reward"] not in (0, 1)
                                      or type(event["terminated"]) is not bool or type(event["truncated"]) is not bool):
                raise PermissionError("invalid public native result")
            last[episode] = event
            counts[channel] += 1
            by_position[position, channel] += 1
            final_steps += int(final)
            episodes[episode] = (opened, role, channel, game, steps + 1)
            cap = caps[channel] - (600 if mode == "formal" and channel == "reuse" else 0)
            if (not final and by_position[position, channel] > cap
                    or steps + 1 > protocol["budget"]["max_episode_steps"] or sum(counts.values()) > limit):
                raise PermissionError("interaction cap exceeded")
        elif kind == "candidate":
            spi = event["spi"]
            if final or phase > 2 or spi in committed or len(event["sha256"]) != 64 or not event["key"]:
                raise PermissionError("candidate reselection or invalid commitment")
            committed[spi] = {**event, "position": position}
        elif kind == "qualification_outcome":
            spi, episode, outcome = event["spi"], event["episode"], event["outcome"]
            opened, role, _, game, steps = episodes[episode]
            if (spi not in committed or committed[spi]["position"] != position or opened != position or role != "qualification"
                    or run["events"][episode]["key"] != committed[spi]["key"] or outcome not in {"success", "failure", "unknown", "violation"}
                    or (outcome in {"success", "failure"} and (steps == 0 or "reward" not in last[episode]))):
                raise PermissionError("qualification outcome is not bound to the committed candidate")
            floor = split.validate(game, role)
            if floor in qualifications[spi]:
                raise PermissionError("repeated qualification floorplan")
            qualifications[spi][floor] = outcome
        elif kind == "module":
            spi, module = event["spi"], event["module"]
            if (final or phase != 2 or module in accepted or spi not in committed
                    or event["sha256"] != committed[spi]["sha256"] or committed[spi]["position"] != position):
                raise PermissionError("invalid Module admission or overwrite")
            outcomes = list(qualifications[spi].values())
            min_valid, min_success = (3, 2) if mode == "formal" else (1, 1)
            if (len(outcomes) != min_valid or set(outcomes) - {"success", "failure"} or outcomes.count("success") < min_success):
                raise PermissionError("Module without a passing independent qualification")
            artifact = event.get("artifact")
            if artifact is not None:
                root = Path("checkpoints/alfworld-kecrl-v1").resolve()
                path = Path(artifact).resolve()
                if not path.is_relative_to(root) or path.stat().st_mode & 0o222 or digest(path) != event["sha256"]:
                    raise PermissionError("Module artifact changed or escaped the allowed store")
            elif mode == "formal":
                raise PermissionError("formal Module missing immutable weights")
            accepted[module] = event["sha256"]
        elif kind == "snapshot":
            if final or position in snapshots or event["modules"] != accepted:
                raise PermissionError("snapshot is not the current append-only Module view")
            snapshots[position] = dict(accepted)
        elif kind == "score":
            episode = event["episode"]
            _, role, channel, game, steps = episodes[episode]
            if (channel != "reuse" or episode in scored or event["outcome"] not in ("success", "failure", "unknown")
                    or (event["outcome"] == "success" and (steps == 0 or last[episode].get("reward") != 1))
                    or (event["outcome"] != "success" and last.get(episode, {}).get("reward") == 1)):
                raise PermissionError("invalid evaluation outcome")
            if final:
                order = protocol["orders"][run["order"]]
                if event["task"] not in order or event["snapshot"] not in {"online", "final"}:
                    raise PermissionError("invalid final snapshot reference")
                requested = order.index(event["task"]) if event["snapshot"] == "online" else len(order) - 1
                if event.get("snapshot_sha256") != snapshot_digest(snapshots[requested]):
                    raise PermissionError("final outcome is not bound to the frozen Module view")
            scored[episode] = (role, game, event["task"], event["snapshot"], event["outcome"])
        else:
            raise ValueError(f"unrecognized audit event: {kind}")
    expected = dict(steps={key: counts[key] for key in COUNTERS}, resets={key: resets[key] for key in ROLES},
                    total=sum(counts.values()), limit=limit)
    if expected != run["ledger"]:
        raise PermissionError("journal and claimed ledger disagree")
    if counts["reuse"] > len(protocol["tasks"]) * protocol["budget"]["per_position"]["reuse"]:
        raise PermissionError("reuse/final reserve exceeded")
    for episode, (_, _, channel, _, _) in episodes.items():
        if channel == "reuse" and episode not in scored:
            raise PermissionError("unreported reuse episode")
    if mode == "formal":
        if not final or run["order"] not in protocol["orders"]:
            raise PermissionError("formal final seal or order missing")
        task_ids = set(protocol["orders"][run["order"]])
        final_games = defaultdict(set)
        for role, game, task, _, _ in scored.values():
            if role == "final_test":
                item = next((item for item in protocol["tasks"] if item["id"] == task), None)
                if item is None or Path(game).parts[1].rsplit("-", 4)[0] != item["family"] or sha256(game.encode()).digest()[0] % 2 != item["shard"]:
                    raise PermissionError("final game does not match the frozen task")
                final_games[task].add(game)
        wanted = {task: set(paths) for task, paths in final_manifest[str(run["seed"])].items()}
        if (set(final_games) != task_ids or any(len(paths) != 5 for paths in final_games.values())
                or dict(final_games) != wanted or final_steps > 7200):
            raise PermissionError("incomplete formal task or paired trial coverage")
    result = summarize(scored.values(), expected, training_owner, accepted)
    result["training_native_successes"] = sum(channel == "training" and last.get(episode, {}).get("reward") == 1
                                              for episode, (_, _, channel, _, _) in episodes.items())
    return result


def summarize(scores, ledger, training_owner, accepted):
    final_rows = defaultdict(dict)
    diagnostic = Counter()
    for role, game, task, snapshot, outcome in scores:
        if role == "final_test":
            key = (task, game)
            if snapshot not in {"online", "final"} or snapshot in final_rows[key]:
                raise ValueError("duplicate or unknown snapshot score")
            final_rows[key][snapshot] = outcome
        else:
            diagnostic[outcome] += 1
    by_task = defaultdict(list)
    for (task, _), row in final_rows.items():
        if set(row) != {"online", "final"}:
            raise ValueError("unpaired retention score")
        by_task[task].append(row)

    def mean(key):
        return (sum(sum(row[key] == "success" for row in rows) / len(rows) for rows in by_task.values()) / len(by_task)
                if by_task else None)

    online, final = mean("online"), mean("final")
    return {"Final Success": final, "Online Retention": online,
            "Forgetting": None if online is None else online - final, "Total Interactions": ledger["total"],
            "components": ledger["steps"], "development_only_outcomes": dict(diagnostic),
            "unknown_final": sum(row["final"] == "unknown" for rows in by_task.values() for row in rows),
            "training_games": len(training_owner), "qualified_module_count": len(accepted)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("journal", type=Path)
    parser.add_argument("--freeze-sha256")
    parser.add_argument("--journal-sha256")
    args = parser.parse_args()
    if args.freeze_sha256:
        frozen = verify_freeze(FREEZE, args.freeze_sha256)
        protocol = frozen["protocol"]
    else:
        protocol = json.loads(DRAFT.read_text())
    runs = json.loads(args.journal.read_text())
    if not args.freeze_sha256 and any(run["mode"] == "formal" for run in runs):
        raise PermissionError("formal scoring requires an independent freeze pin")
    if any(run["mode"] == "formal" for run in runs):
        if frozen["execution_status"] != "authorized" or not args.journal_sha256 or digest(args.journal) != args.journal_sha256:
            raise PermissionError("formal scoring requires authorization and an independently committed journal")
    elif args.journal_sha256 and digest(args.journal) != args.journal_sha256:
        raise PermissionError("journal digest differs")
    manifest = frozen.get("final_manifest") if args.freeze_sha256 else None
    print(json.dumps([dict(method=run["method"], seed=run.get("seed"), order=run.get("order"),
                           fp_rate=run.get("fp_rate"), **audit(run, protocol, final_manifest=manifest)) for run in runs],
                     indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
