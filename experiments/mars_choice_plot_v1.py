"""Render measured values only. Input is the independently recomputable summary."""

import json
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
import numpy as np


def draw(summary, dest):
    content = json.loads(Path(summary).read_text())
    navy, jade, slate, sand = "#16334A", "#007569", "#5B7181", "#BD672F"
    font = FontProperties(
        fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
    )
    plt.rcParams.update(
        {
            "font.size": 11,
            "text.color": navy,
            "axes.edgecolor": "#BDD1D6",
            "xtick.color": slate,
            "ytick.color": navy,
        }
    )
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(11.6, 3.9), gridspec_kw={"width_ratios": [1, 1.45]}
    )
    for ax, title in zip(
        [left, right],
        ["A    两条路线的预计误差降幅", "B    预测树苗掉落的实际误差  ·  越低越好"],
    ):
        ax.set_title(title, loc="left", fontproperties=font, fontsize=14, pad=18)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(length=0, pad=7)
        ax.set_axisbelow(True)
        ax.xaxis.grid(True, color="#E7EFF1")
        ax.set_xlim(0, 0.29)
        ax.set_xticks([0, 0.1, 0.2, 0.25], ["0", ".10", ".20", ".25"])
        ax.invert_yaxis()
    for j, (name, color) in enumerate([("查煤", jade), ("查铁", sand)]):
        vals = [content["values"][i][j] for i in (1, 0, 2)]
        ys = np.arange(3) + 0.16 * (2 * j - 1)
        left.barh(ys, vals, color=color, height=0.26, label=name)
        for y, x in zip(ys, vals):
            left.text(
                x + 0.006,
                y,
                f"{x:.3f}".lstrip("0") if x else "0",
                va="center",
                color=color,
            )
    left.set_yticks(
        range(3), ["拿到钻石", "未拿到钻石", "屏蔽历史"], fontproperties=font
    )
    left.legend(
        frameon=False, prop=font, ncol=2, loc="lower right", bbox_to_anchor=(1, -0.04)
    )
    names = ["history", "iron", "coal", "choice", "plan", "rule"]
    labels = [
        "只用历史",
        "固定查铁",
        "固定查煤",
        "按历史选路",
        "两步规划",
        "按历史选路＋公开寻路",
    ]
    for y, key in enumerate(names):
        x = content["core"][key]["brier"]
        color = [slate, slate, slate, jade, jade, navy][y]
        right.barh(y, x, color=color, height=0.55)
        right.text(
            x + 0.005, y, f"{x:.4f}".lstrip("0") if x else "0", color=color, va="center"
        )
    right.set_yticks(range(len(names)), labels, fontproperties=font)
    fig.subplots_adjust(left=0.091, right=0.98, top=0.80, bottom=0.115, wspace=0.58)
    fig.savefig(dest, dpi=210)


if __name__ == "__main__":
    draw(*sys.argv[1:])
