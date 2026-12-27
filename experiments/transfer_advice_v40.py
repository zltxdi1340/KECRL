"""Post hoc cross of natural donor histories with controlled acquisition recipients."""

from concurrent.futures import ProcessPoolExecutor
import gzip
import json
from pathlib import Path
import sys
import time
import numpy as np
from experiments import controlled_acquisition_v39 as x

ID = "advice-v40-20261226"
OUT = Path("results") / ID
V37 = Path("results/mars-worlds-v37-20261226/open")
V39 = x.BASE / "open"
AUDIT = "5d13379c68b463fe6960a52a22cdabd67b951ffcb13a0761e20a535af5df132f"
RECEIPT = "b176263964fa90e87842c1ca9f2d25db88bc7bcc8059fecaa0cdbcbee1522274"
ARMS = ("full", "wood", "other", "no_reuse", "memory")


def bound(path, sha):
    assert x.hash_file(path) == sha
    return json.loads(path.read_bytes())


def inputs():
    r = bound(V37 / "receipt-v2.json", RECEIPT)
    donors = bound(V37 / "audit.json", r["audit"])
    gate = bound(V37 / "gate.json", donors["gate"])
    cfg = bound(V37 / "design.json", gate["design"])
    assert tuple(cfg["arms"]) == ARMS and cfg["n"] == 48 and not cfg["strokes"]
    assert cfg["worlds"] == list(x.env.WORLDS) * 12
    audit = bound(V39 / "audit.json", AUDIT)
    rec = bound(V39 / "report.json", audit["report"])
    assert x.encode(bound(V39 / "design.json", rec["design"])) == x.encode(
        x.design("open")
    )
    assert len(donors["rows"]) == len(rec["rows"]) == 48
    for i, (d, q) in enumerate(zip(donors["rows"], rec["rows"], strict=True)):
        assert d["i"] == q["i"] == i and d["world"] == x.plan("open", i)["world"]
        assert x.plan("open", i) == q["result"]["plan"]
    return donors["rows"], rec["rows"]


def advice(cells, goal, order, repeat):
    assert len(cells) == 16 and sorted(order) == list(range(4))
    assert all(len(c) == 2 and all(type(n) is int and n >= 0 for n in c) for c in cells)
    for t in order:
        misses, hits = cells[4 * x.env.MINERALS.index(goal) + t]
        if (hits >= 2 and not misses) if repeat else (hits >= 1):
            return t + 1
    return 0


def simulate(task):
    i, rec, mode = task
    x.torch.set_num_threads(1)
    x.torch.use_deterministic_algorithms(True)
    spec = rec["plan"]
    sim = x.env.Workbench(spec["world"], spec["seed"] + 49000)
    try:
        versions, source = x.train(sim, spec, "foK")
        assert source == rec["train"]["foK"]
        origin = rec["eval"]["mask"]
        assert x.skill.digest(versions[3]) == origin["template"]
        table = []
        for t in range(5):
            b = {"positive": [] if t == 0 else [t - 1]}
            result = x.assess(sim, spec, versions[3], b, "positive", "mask")
            if t == 0:
                for k in (
                    "checks",
                    "digest",
                    "support",
                    "order",
                    "cost",
                    "qualified",
                    "terminal",
                    "auc",
                ):
                    assert result[k] == origin[k], k
            table.append(result)
        assert len(sim.rows) == 3 * 96 + 5 * 56
        raw = x.encode(sim.rows)
        path = OUT / f"events-{i:02}.gz"
        if mode == "run":
            with path.open("xb") as f:
                f.write(gzip.compress(raw, mtime=0, compresslevel=2))
        assert gzip.decompress(path.read_bytes()) == raw
        return dict(i=i, plan=spec, table=table, events=x.hash_file(path))
    finally:
        sim.close()


def analyze(donors, scenes):
    assert [q["i"] for q in scenes] == list(range(48))
    r = np.random.default_rng(400317)
    # Rows are recipients, columns are donors. Resample the two independently.
    dr = r.integers(0, 12, size=(20000, 4, 12))
    rr = r.integers(0, 4, size=(20000, 4, 4, 3)) * 3 + np.arange(3)
    rr = rr.reshape(20000, 4, 12)

    def summarize(arr):
        avg = np.zeros(20000)
        for w in range(4):
            avg += arr[w][rr[:, w, :, None], dr[:, w, None, :]].mean((1, 2)) / 4
        return {
            "mean": float(arr.mean()),
            "worlds": arr.mean((1, 2)).tolist(),
            "interval": np.quantile(avg, [0.025, 0.975]).tolist(),
        }

    tables = {}
    for arm in ARMS:
        for repeat in (True, False):
            rows = []
            for w in range(4):
                for q in scenes[w::4]:
                    opts = q["table"]
                    for d in donors[w::4]:
                        goal = q["plan"]["goal"]
                        code = advice(
                            d["scores"][arm]["cells"], goal, opts[0]["order"], repeat
                        )
                        rows.append(
                            [
                                code,
                                opts[0]["cost"] - opts[code]["cost"],
                                int(opts[code]["qualified"])
                                - int(opts[0]["qualified"]),
                            ]
                        )
            arr = np.array(rows).reshape(4, 12, 12, 3)
            tables[arm + ("_repeat" if repeat else "_one")] = dict(
                coverage=summarize((arr[:, :, :, 0] > 0).astype(float)),
                saved=summarize(arr[:, :, :, 1]),
                success=summarize(arr[:, :, :, 2]),
                cells=rows,
            )
    return tables


def main(mode):
    if not __debug__ or mode not in ("run", "check", "replay"):
        raise ValueError(mode)
    start = time.monotonic()
    donors, rec = inputs()
    paths = [
        Path(__file__),
        Path("docs") / ID / "protocol.md",
        Path("scripts/advice_v40.sh"),
        Path("tests/test_transfer_advice_v40.py"),
    ]
    cfg = dict(
        donor=RECEIPT,
        recipient=AUDIT,
        workers=8,
        files={str(f): x.hash_file(f) for f in paths},
    )
    if mode == "run":
        OUT.mkdir(exist_ok=False)
    x.record(OUT / "design.json", cfg, mode)
    if mode != "check":
        with ProcessPoolExecutor(8) as pool:
            rows = list(
                pool.map(
                    simulate, [(i, row["result"], mode) for i, row in enumerate(rec)]
                )
            )
    else:
        rows = json.loads((OUT / "report.json").read_text())["rows"]
    for row, old in zip(rows, rec, strict=True):
        i = row["i"]
        path = OUT / f"events-{i:02}.gz"
        assert row["events"] == x.hash_file(path)
        events = json.loads(gzip.decompress(path.read_bytes()))
        assert row["plan"] == old["result"]["plan"] and len(events) == 568
        assert row["table"][0]["digest"] == old["result"]["eval"]["mask"]["digest"]
        assert len(row["table"]) == 5
        for k, entry in enumerate(row["table"]):
            block = events[288 + 56 * k : 288 + 56 * (k + 1)]
            assert (
                entry["digest"] == x.digest(block)
                and entry["order"] == old["result"]["eval"]["mask"]["order"]
            )
            if k:
                assert all(e["tool"] == k - 1 for e in block)
            valid = [
                t
                for t in range(5)
                if all(
                    e["after"][row["plan"]["goal"]] == 1
                    for e in block[12 * t : 12 * t + 4]
                )
            ]
            assert (
                entry["cost"] == 8 + 16 * min(valid or [4])
                and bool(valid) == entry["qualified"]
            )
    summary = analyze(donors, rows)
    assert (donors, rec) == inputs()
    output = dict(rows=rows, stats=summary, design=x.hash_file(OUT / "design.json"))
    x.record(OUT / "report.json", output, mode)
    print(mode, x.hash_file(OUT / "report.json"), "elapsed_s", time.monotonic() - start)


if __name__ == "__main__":
    main(sys.argv[1])
