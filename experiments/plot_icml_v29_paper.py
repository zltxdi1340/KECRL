"""Regenerate two manuscript figures from the released v29 archive."""

from pathlib import Path
from hashlib import sha256
from html import escape
import gzip, json

ROOT = Path("results/kecrl-icml-final-v29-20261224")
OUT = Path("paper/learn-to-act-20261224/figures")
SHA = "3f6cd6334b0d77df0ba40634d1cc8c47247d7d3768b719e8af8c42781a130067"
NAVY = "#132f42"
TEAL = "#00685e"
AMBER = "#a84422"


def load(name):
    receipt = (ROOT / "receipt.json").read_bytes()
    assert sha256(receipt).hexdigest() == SHA
    data = (ROOT / name).read_bytes()
    assert sha256(data).hexdigest() == json.loads(receipt)["files"][name]
    return json.loads(gzip.decompress(data) if name.endswith("gz") else data)


def label(x, y, s, size=19, color=NAVY, anchor="start", weight=400):
    return f'<text x="{x}" y="{y}" text-anchor="{anchor}" fill="{color}" font-size="{size}" font-weight="{weight}">{escape(s)}</text>'


def save(name, items, h, title):
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 {h}" width="1200" height="{h}" font-family="DejaVu Sans, Noto Sans CJK SC, sans-serif"><title>{escape(title)}</title><rect width="1200" height="{h}" fill="#ffffff"/>\n'
        + "\n".join(items)
        + "</svg>\n"
    )
    path = OUT / (name + ".svg")
    if path.exists():
        assert path.read_text() == svg
    else:
        path.write_text(svg)


def trace(zh):
    ds = load("target/0-cold-full.gz")[0]
    events = [ds["initial"]] + [e["after"] for r in ds["records"] for e in r["events"]]
    visible = {}
    colors = {"water": "#91c7e9", "grass": "#a7d6ac", "sand": "#f5d89e"}
    lines = []
    for t, o in enumerate(events[:60]):
        x, y = o["pos"]
        visible[x, y] = o["here"]
        for d, (u, v) in dict(
            up=(0, -1), down=(0, 1), left=(-1, 0), right=(1, 0)
        ).items():
            visible[x + u, y + v] = o["near"][d]
        if t not in (27, 49, 59):
            continue
        idx = (27, 49, 59).index(t)
        assert (x, y) == [(8, -1), (12, -1), (15, 0)][idx]
        left = 20 + idx * 394
        titles = (
            ["步行受阻", "划水程序通过验证", "走上刚看见的草地"]
            if zh
            else [
                "Walk blocked",
                "Stroke program qualified",
                "Step onto newly seen grass",
            ]
        )
        lines.append(label(left, 40, f"{t}   " + titles[idx], 19, NAVY, weight=700))
        for a in range(7, 18):
            for b in range(-3, 2):
                v = visible.get((a, b))
                px, py = left + (a - 7) * 33, 60 + (b + 3) * 33
                lines.append(
                    f'<rect x="{px}" y="{py}" width="31" height="31" rx="2" fill="{colors.get(v,"#edf1f4" if v is None else "#a8a3ab")}"/>'
                )
        coords = [o["pos"] for o in events[26 : t + 1]]
        points = " ".join(f"{left+(a-7)*33+15},{75+(b+3)*33}" for a, b in coords)
        lines.append(
            f'<polyline points="{points}" fill="none" stroke="{NAVY}" stroke-width="4" stroke-linejoin="round"/>'
        )
        lines.append(
            f'<circle cx="{left+(x-7)*33+15}" cy="{75+(y+3)*33}" r="9" fill="{AMBER}" stroke="white" stroke-width="3"/>'
        )
    for j, (color, en, cn) in enumerate(
        [
            ("#91c7e9", "Water", "水域"),
            ("#a7d6ac", "Grass", "草地"),
            ("#f5d89e", "Sand", "沙地"),
            ("#edf1f4", "Unseen", "未见"),
            ("#a8a3ab", "Other", "其他"),
            (AMBER, "Agent", "智能体"),
        ]
    ):
        x = 40 + 195 * j
        lines.append(
            f'<rect x="{x}" y="254" width="20" height="20" rx="4" fill="{color}"/>'
        )
        lines.append(label(x + 29, 271, cn if zh else en, 18))
    save(
        "trace." + ("zh" if zh else "en"),
        lines,
        300,
        "Local observation history, root 0, first life",
    )


def interval(zh):
    stats = load("summary.json")["tests"]
    specs = [
        ("transfer", "knowledge", "Transfer K · as held", "知识迁移 · 实际持有"),
        ("transfer", "online", "Transfer K · equal prior", "知识迁移 · 统一旧计数"),
        ("transfer", "weak", "Equal prior · weak items", "统一旧计数 · 弱证据题"),
        ("transfer", "skill", "Transfer S · as held", "技能迁移 · 实际持有"),
        ("mechanism", "fixed", "Full vs. joint heuristic", "完整方法与旧联合规则"),
        ("mechanism", "no_use", "Full vs. no deployment", "完整方法与禁止调用"),
        ("competitors", "count_base", "Full vs. count only", "完整方法与基础计数"),
        (
            "mechanism",
            "count_skill",
            "Skills under count probes",
            "计数探针下的技能增益",
        ),
    ]
    f = lambda v: 534 + v * 11000
    lines = [
        label(23, 37, "对比" if zh else "Contrast", 21, weight=700),
        label(
            665,
            37,
            (
                "预测误差面积改善及 95% 区间"
                if zh
                else "Reduction in error area and 95% interval"
            ),
            20,
            anchor="middle",
            weight=700,
        ),
        label(1170, 37, "均值" if zh else "Mean", 20, anchor="end", weight=700),
    ]
    for i in range(-2, 5):
        x = f(i / 100)
        c = NAVY if i == 0 else "#dee5eb"
        lines.append(f'<path d="M{x},60 V444" stroke="{c}" stroke-width="1.5"/>')
        lines.append(label(x, 474, f"{i/100:.2f}", 17, anchor="middle"))
    for i, (group, key, en, cn) in enumerate(specs):
        d = stats[group][key]
        y = 82 + 48 * i
        c = TEAL if d["mean"] > 0 else AMBER
        lines.append(label(22, y + 6, cn if zh else en, 18))
        lo, hi, mu = [f(d[k]) for k in ("lo", "hi", "mean")]
        lines.append(
            f'<path d="M{lo},{y} H{hi} M{lo},{y-6} v12 M{hi},{y-6} v12" stroke="{c}" stroke-width="3"/>'
        )
        lines.append(f'<circle cx="{mu}" cy="{y}" r="6" fill="{c}"/>')
        lines.append(label(1170, y + 6, f"{d['mean']:+.5f}", 18, c, "end", 600))
    save(
        "interval." + ("zh" if zh else "en"),
        lines,
        495,
        "Paired reduction in Brier area by contrast",
    )


if __name__ == "__main__":
    for zh in (False, True):
        trace(zh)
        interval(zh)
