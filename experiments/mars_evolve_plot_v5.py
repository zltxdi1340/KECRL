"""Draw paired counts and root-level changes from the v5 action audit."""

from pathlib import Path
import json
import sys
import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.font_manager import fontManager, FontProperties
import numpy as np


def plot(summary, dest):
    font = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
    fontManager.addfont(font)
    navy, teal, ochre = "#17374F", "#007B71", "#AD4D1D"
    plt.rcParams.update(
        {
            "font.family": FontProperties(fname=font).get_name(),
            "font.size": 12,
            "text.color": navy,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.edgecolor": "#B3C5CA",
            "xtick.color": navy,
            "ytick.color": navy,
            "axes.unicode_minus": False,
        }
    )
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11, 4.6))
    fig.subplots_adjust(left=0.07, right=0.98, top=0.8, bottom=0.2, wspace=0.28)
    for a in (ax, bx):
        a.tick_params(length=0, pad=7)
        a.grid(axis="y", color="#E4EBEC")
        a.set_axisbelow(True)
    s = summary["aggregate"]
    for case, label, color, dy in [
        ("base", "有天然矿点", teal, 6),
        ("no_source", "无天然矿点", ochre, -10),
    ]:
        y = [s[f"{case}/q{k}"]["wins"] / 1.92 for k in (0, 4, 16, 64)]
        ax.plot(range(4), y, color=color, marker="o", lw=3, ms=8, label=label)
        for i, v in enumerate(y):
            ax.text(i, v + dy, f"{v:.1f}", color=color, ha="center", va="center")
    ax.set_xticks(range(4), ["0", "4", "16", "64"])
    ax.set_ylim(-16, 100)
    ax.set_yticks(range(0, 101, 25))
    ax.set_xlim(-0.26, 3.28)
    ax.set_title("终局成功率（%）", loc="left", fontsize=16, color=navy, pad=20)
    ax.legend(
        ncol=2,
        loc="lower left",
        bbox_to_anchor=(-0.04, -0.35),
        frameon=False,
        handlelength=1.5,
    )
    ax.set_xlabel("练习局数", labelpad=7, color=navy)
    for r, z in summary["roots"].items():
        ys = [(z["base/" + a] - z["no_source/" + a]) * 100 / 24 for a in ("q0", "q64")]
        fail = z["checks"] < 16
        bx.plot([0, 1], ys, "o-", color=ochre if fail else teal, lw=2, alpha=0.86)
        if fail:
            bx.text(1.03, ys[-1], "3213", ha="left", va="center", color=ochre)
    bx.set_title(
        "各根对天然矿点的依赖（百分点）", loc="left", fontsize=16, color=navy, pad=20
    )
    bx.set_xlim(-0.25, 1.3)
    bx.set_xticks([0, 1], ["练习前", "练习 64 局后"])
    bx.set_ylim(-4, 87)
    bx.set_yticks(range(0, 81, 20))
    bx.text(
        0.5,
        -0.24,
        "7 根下降，1 根上升（未通过资格）",
        transform=bx.transAxes,
        ha="center",
    )
    with dest.open("xb") as f:
        fig.savefig(f, format="png", dpi=220, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


if __name__ == "__main__":
    plot(json.loads(Path(sys.argv[1]).read_text()), Path(sys.argv[2]))
