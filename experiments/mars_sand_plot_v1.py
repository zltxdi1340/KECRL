"""Figures for the Mars development report from measured replay losses."""

import json
from pathlib import Path
import sys
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
import numpy as np


def draw(src, dest):
    data = json.loads((src / "summary.json").read_text())["summary"]
    diag = json.loads((src / "handoff" / "returnA-metrics.json").read_text())
    lengths = [1, 8, 16, 32, 64]
    font = FontProperties(
        fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
    )
    navy, gray, teal, rust = "#15334B", "#5E7285", "#00766C", "#B65330"
    plt.rcParams.update(
        {"font.size": 12, "text.color": navy, "xtick.color": navy, "ytick.color": navy}
    )
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(11, 4.35), gridspec_kw={"width_ratios": [1.05, 1.4]}
    )
    for ax in (left, right):
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=5)
        ax.set_axisbelow(True)
    left.set_title(
        "A   练习后，制镐取样能完成多少？",
        fontproperties=font,
        fontsize=15,
        loc="left",
        pad=16,
    )
    left.set_xlim(0, 1.33)
    left.set_xticks([])
    left.set_yticks(
        [0, 1, 2, 3],
        ["资格", "评估 · 对向", "评估 · 直角", "追加回程规则"],
        fontproperties=font,
    )
    for i, (x, n) in enumerate([(192, 192), (160, 160), (0, 352), (512, 512)]):
        left.barh(i, 1, color="#EDF2F4", height=0.54)
        left.barh(i, x / n, color=(teal if i == 3 else gray), height=0.54)
        left.text(1.03, i, f"{x}/{n}", va="center", color=(rust if not x else navy))
    left.invert_yaxis()
    right.set_title(
        "B   相比只用 A，练 B 能否降低总损失？",
        fontproperties=font,
        fontsize=15,
        loc="left",
        pad=16,
    )
    base = np.array([data[f"0.005/{h}/A"]["objective"] for h in lengths])
    original = np.array([data[f"0.005/{h}/plan"]["objective"] for h in lengths])
    fixed = np.array(
        [mean(d["objective"] for d in diag[f"0.005/{h}/plan"]) for h in lengths]
    )
    right.set_xticks(range(5), lengths)
    right.set_xlabel("每条流的案例数", fontproperties=font)
    right.axhline(0, color=navy, linewidth=1)
    right.yaxis.grid(True, color="#E5EAED")
    right.plot(original - base, color=rust, lw=2.6, marker="o", label="原始策略")
    right.plot(
        fixed - base,
        color=teal,
        lw=2.6,
        marker="s",
        linestyle="--",
        label="结果后回程诊断",
    )
    right.set_ylim(-0.125, 0.065)
    right.legend(frameon=False, prop=font, loc="lower left")
    right.text(
        0.03,
        0.37,
        "低于零更好",
        transform=right.transAxes,
        color=teal,
        fontproperties=font,
    )
    fig.subplots_adjust(left=0.115, right=0.98, top=0.81, bottom=0.18, wspace=0.31)
    fig.savefig(dest, dpi=200)


if __name__ == "__main__":
    draw(*map(Path, sys.argv[1:]))
