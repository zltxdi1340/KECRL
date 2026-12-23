"""Restore the chronological question order lost in sorted-key archival JSON."""

from hashlib import sha256
from pathlib import Path
import json, sys
from experiments.mars_growth_audit_v14 import (
    audit_arm,
    check,
    schedule,
    summarize,
    index,
    ARMS,
    ROOTS,
    ACTIONS,
    base,
    dump,
    np,
)


def restore(waves, order):
    for w in waves:
        for z in w["decisions"]:
            for option in z["options"].values():
                questions = option["questions"]
                assert set(questions) <= set(order)
                option["questions"] = {a: questions[a] for a in order if a in questions}


def main(root, log, phase):
    assert __debug__ and phase in ("precheck", "audit")
    final = phase == "audit"
    for m in ["before", "analysis", "replay", "split", "learn"] + (
        ["precheck", "labels"] if final else []
    ):
        for line in (log / (m + ".sha256")).read_text().splitlines():
            h, path = line.split(maxsplit=1)
            assert sha256(Path(path).read_bytes()).hexdigest() == h

    def read(rel):
        return json.loads((root / rel).read_bytes())

    public, exam = read("public.json"), read("exam.json")
    assert len(exam) == len(public) == ROOTS
    roots = []
    steps = positive = 0
    for r, (p, e) in enumerate(zip(public, exam, strict=True)):
        assert (p, e) == schedule(r)
        for a, s in e.items():
            ids = {index(v) for v in s + p["ref"][a]}
            assert (
                len(ids) == 32
                and not ids & {index(v) for v in p["exposure"][a]}
                and all(len(v) >= 2 for v in s)
            )
        x = read(f"learn/{r}/records.json")
        assert x["r"] == r and set(x["data"]) == set(ARMS)
        answers = {}
        if final:
            y = read(f"labels/{r}/records.json")
            assert y["r"] == r and y["steps"] == 96
            for i, a in enumerate(ACTIONS):
                answers[a] = np.array(
                    [
                        check(v, a, s, base(r) + 100000 + 100 * i + j)
                        for j, (v, s) in enumerate(zip(y["data"][a], e[a], strict=True))
                    ]
                )
                positive += int(answers[a].sum())
        rows = {}
        for arm, waves in x["data"].items():
            restore(waves, p["order"])
            rows[arm] = audit_arm(r, arm, waves, p, e, answers)
        assert x["steps"] == sum(w[-1]["steps"] for w in rows.values())
        steps += x["steps"]
        roots.append(rows)
    dump(
        root / (phase + ".json"),
        dict(
            roots=roots,
            steps=steps,
            positive=positive,
            summary=summarize(roots) if final else {},
        ),
    )
    print(phase, "OK", len(roots), steps, positive)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    main(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3])
