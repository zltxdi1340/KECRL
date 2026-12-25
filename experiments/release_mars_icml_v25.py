"""Materialize the fixed submission manifest and the final readable receipt."""

from pathlib import Path
import os, sys, platform
from hashlib import sha256
from datetime import datetime, timezone
import numpy as np
from experiments.mars_icml_v25 import (
    ARMS,
    CORE,
    VERSION,
    GROUPS,
    GRID,
    load,
    publish,
    CONFIG,
    arms,
    seeds,
    binding,
)
from experiments.stats_mars_icml_v25 import DRAWS, BOOT, PRIMARY, ALPHA, MINIMUM


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def environment():
    assert os.environ["PYTHONHASHSEED"] == "0"
    assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
    return dict(
        python=sys.version,
        executable=sys.executable,
        numpy=np.__version__,
        platform=platform.platform(),
        device="cpu",
        optimizer=None,
        gradients=0,
        thread_env={
            k: os.environ[k]
            for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
        },
    )


def freeze(root, log):
    assert root.resolve() == Path("/data/zl202621/KECRL/results/mars-icml-v25-20261224")
    assert not (root / "batch").exists() and not (root / "freeze.json").exists()
    assert digest(log / "dev.sha256") == load(root / "development.json")["sha"]
    assert load(root / "smoke" / "summary.json")["gate"] is None
    gate = load(root / "cal" / "gate.json")
    assert gate["binding"] == binding(root, "cal")[1]
    assert gate["rate"] == min(
        GRID, key=lambda p: (abs(gate["grid"][str(p)] - gate["target"]), p)
    )
    assert gate["alive"]["joint"] >= gate["alive"]["bare"]
    assert load(root / "power.json")["n"] == GROUPS["batch"][0]
    physical = set()
    for stage, (n, steps, reps) in GROUPS.items():
        for i in range(n):
            for role, js in [
                (False, range(steps)),
                (True, [100 * r + k for r in range(reps) for k in range(20)]),
            ]:
                for j in js:
                    w = seeds(stage, i, j, role)[0]
                    h = hash((w, 1)) % (2**31 - 1)
                    assert h not in physical
                    physical.add(h)
    spec = dict(
        version=VERSION,
        utc=datetime.now(timezone.utc).isoformat(),
        runtime=environment(),
        world=CONFIG,
        groups={k: list(v) for k, v in GROUPS.items()},
        arms=list(ARMS),
        core=list(CORE),
        primary=list(PRIMARY),
        rate=gate["rate"],
        rate_per=1000,
        source=digest(log / "inputs.sha256"),
        alpha=ALPHA,
        minimum=MINIMUM,
        draws=DRAWS,
        bootstrap=BOOT,
        unique_world_seeds=len(physical),
        root_start=[list(seeds("batch", i, 0)) for i in range(GROUPS["batch"][0])],
        panel_start=[seeds("batch", i, 0, True)[0] for i in range(GROUPS["batch"][0])],
    )
    publish(root / "freeze.json", spec)
    print("FROZEN", len(ARMS), len(physical), digest(root / "freeze.json"))


def finish(root):
    base = root / "batch"
    spec = load(root / "freeze.json")
    assert spec["runtime"] == environment()
    data = load(base / "summary.json")
    assert data["binding"] == digest(root / "freeze.json")
    n, budget, reps = GROUPS["batch"]
    checks = []
    for arm in (*arms("batch"), "panel"):
        for i in range(n):
            for m in ("run", "repeat"):
                record = load(base / f"{i}-{arm}" / (m + ".json"))
                assert record["binding"] == data["binding"]
                assert sum(x[2] for x in record["rows"]) == (
                    20 * reps if arm == "panel" else budget
                )
                checks.append(record)
    ledger = dict(
        real_steps=n * len(ARMS) * budget,
        score_steps=20 * n * reps,
        with_replay=sum(v[2] for x in checks for v in x["rows"]),
        worker_cpu_sec=sum(r["cpu"] for r in checks),
        collection_elapsed_sec=max(r["end"] for r in checks)
        - min(r["start"] for r in checks),
        binding=data["binding"],
        summary=digest(base / "summary.json"),
    )
    assert ledger["with_replay"] == 2 * (ledger["real_steps"] + ledger["score_steps"])
    publish(base / "receipt.json", ledger)
    lines = [
        "# Mars B v25 | ICML",
        "",
        f"{n} paired roots, {budget} steps per arm and root. Lower Brier AUC is better. Positive differences favor joint.",
        "",
        f"Primary gate passed = {data['gate']['passed']}. Frequency-matching tolerance met = {data['diagnostics']['matched']}.",
        "",
        "|Arm|Brier AUC|Difference vs joint [95% CI]|Holm p|Practice steps|Check steps|Module steps|Deaths|Visited|",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for a, r in data["results"].items():
        c = r["costs"]
        d = r["vs_joint"]
        p = f"{data['gate']['holm'][a]:.6f}" if a in PRIMARY else "—"
        lines.append(
            f"|{a}|{r['auc']:.6f}|{d['mean']:.6f} [{d['lo']:.6f}, {d['hi']:.6f}]|{p}|{c['practice']:.2f}|{c['check']:.2f}|{c['reuse']:.2f}|{r['deaths']:.2f}|{r['visited']:.2f}|"
        )
    lines.extend(
        [
            "",
            "Only the three prespecified comparisons have adjusted p-values. Other contrasts are descriptive. The script has privileged access to action programs.",
        ]
    )
    text = "\n".join(lines) + "\n"
    path = base / "report.md"
    if path.exists():
        assert path.read_text() == text
    else:
        with path.open("x") as f:
            f.write(text)
    print("VERIFIED", ledger)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    root = Path(sys.argv[1])
    if sys.argv[2] == "freeze":
        freeze(root, Path(sys.argv[3]))
    elif sys.argv[2] == "finish":
        finish(root)
    else:
        raise ValueError(sys.argv[2])
