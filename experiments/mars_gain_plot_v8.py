"""Plot the paired forecast and realized extra information for each learning stream."""

import json, sys
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import fontManager, FontProperties


def draw(base, dest):
    rows = json.loads((base / "summary.json").read_text())["streams"]
    plans = json.loads((base / "dev/forecasts.json").read_text())
    font = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
    fontManager.addfont(font)
    navy, teal, red = "#16334A", "#007A70", "#AE4825"
    plt.rcParams.update(
        {
            "font.family": FontProperties(fname=font).get_name(),
            "font.size": 12,
            "axes.unicode_minus": False,
            "text.color": navy,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.edgecolor": "#D8E6E7",
            "xtick.color": navy,
            "ytick.color": navy,
        }
    )
    fig, ax = plt.subplots(figsize=(11, 3.5))
    ax.grid(axis="y", color="#DFE9EE")
    ax.axhline(0, color=navy, lw=1)
    keys = sorted(rows)
    for j, k in enumerate(keys):
        actual = rows[k]["means"]["64"] - rows[k]["means"]["16"]
        forecast = plans[k]["history"]["1"]["forecasts"]["16"]["2"]["conditional"][
            "extra_bits"
        ]
        ax.plot([j, j], [forecast, actual], color="#A3B9BF", lw=2)
        ax.scatter(
            j,
            forecast,
            color=navy,
            s=40,
            marker="D",
            zorder=3,
            label="预测增量" if j == 0 else None,
        )
        ax.scatter(
            j,
            actual,
            color=teal if actual >= 0 else red,
            s=52,
            zorder=3,
            label="实测增量" if j == 0 else None,
        )
    ax.set_xticks(range(16), keys, fontsize=10)
    ax.set_xlim(-0.6, 15.6)
    ax.set_ylim(-0.68, 1.0)
    ax.set_yticks([-0.5, -0.25, 0, 0.25, 0.5, 0.75])
    ax.tick_params(length=0, pad=5)
    ax.set_title(
        "从 16 局练到 64 局，每次配对检查新增的信息（bit）",
        loc="left",
        fontsize=15,
        pad=15,
        color=navy,
    )
    ax.scatter([], [], color=red, s=52, label="实测下降")
    ax.legend(
        ncol=3,
        loc="upper right",
        bbox_to_anchor=(1.01, 1.21),
        frameon=False,
        fontsize=10,
        columnspacing=0.7,
        handletextpad=0.15,
    )
    with dest.open("xb") as f:
        fig.savefig(f, format="png", dpi=220, bbox_inches="tight", pad_inches=0.1)
    plt.close(fig)


if __name__ == "__main__":
    draw(*map(Path, sys.argv[1:]))
