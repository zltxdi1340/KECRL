"""Render bilingual SVGs from the published aggregate contrasts without reading trajectories."""

from pathlib import Path
from html import escape

root = Path(__file__).parent / "figures"
root.mkdir(exist_ok=True)
ink = "#173047"
green = "#00796f"
rust = "#b1552d"
muted = "#526777"


def render(cn, fig):
    def tr(a, b):
        return a if cn else b

    height = 530 if fig == "prediction" else 410
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 920 {height}" role="img"><rect width="920" height="{height}" fill="#fafbfd"/><g font-family="Arial, Noto Sans CJK SC, sans-serif">'
    ]

    def text(x, y, s, size=20, color=ink, anchor="start", weight=400):
        parts.append(
            f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-weight="{weight}" font-size="{size}" fill="{color}">{escape(s)}</text>'
        )

    def line(x, y, x2, y2, color="#dbe4e9", width=1, dash="none"):
        parts.append(
            f'<path d="M{x} {y}L{x2} {y2}" stroke="{color}" stroke-width="{width}" stroke-dasharray="{dash}"/>'
        )

    def interval(scale, y, lo, val, hi, color):
        line(scale(lo), y, scale(hi), y, color, 4)
        for z in (lo, hi):
            line(scale(z), y - 7, scale(z), y + 7, color, 2)
        parts.append(
            f'<circle cx="{scale(val)}" cy="{y}" r="7" fill="{color}" stroke="white" stroke-width="1.5"/>'
        )

    if fig == "prediction":
        text(
            24,
            38,
            tr("预测误差面积的改善", "Reduction in prediction error area"),
            26,
            weight=700,
        )
        text(
            24,
            72,
            tr(
                "48 个配对根  ·  对照减 v30  ·  95% 区间",
                "48 paired roots  ·  Control minus v30  ·  95% intervals",
            ),
            19,
            muted,
        )
        data = [
            ("原版 v29", "Earlier v29", 0.003098, 0.0062597, 0.009509),
            ("局部预期误差下降", "Local EER", 0.005862, 0.0091857, 0.012558),
            ("计数与基础动作", "Count + basic", -0.002119, 0.0015733, 0.005430),
            ("计数与原联合决策", "Count + joint", -0.003940, -0.0015176, 0.000943),
            ("仅改探针", "Revised probe only", -0.005207, -0.0014534, 0.002435),
            ("仅改练习", "Revised practice only", 0.001827, 0.0049988, 0.008329),
            (
                "新探针与基础动作",
                "Revised probe + basic",
                -0.004037,
                -0.0010614,
                0.001925,
            ),
        ]

        def px(z):
            return 430 + z * 24000

        for z in (-0.005, 0, 0.005, 0.01):
            line(
                px(z),
                105,
                px(z),
                455,
                muted if z == 0 else rust if z == 0.005 else "#dbe4e9",
                1.6,
                "5 6" if z == 0.005 else "none",
            )
            text(px(z), 482, f"{z:.3f}", 17, muted, "middle")
        for j, (a, b, lo, val, hi) in enumerate(data):
            y = 130 + j * 50
            text(24, y + 6, tr(a, b))
            interval(px, y, lo, val, hi, green if j < 2 else ink)
            text(894, y + 6, f"{val:+.7f}", 19, ink, "end")
        text(
            24,
            515,
            tr(
                "虚线为 0.005 的幅度要求，绿色表示通过全部判据。",
                "Dashed line at 0.005. Teal indicates that all criteria passed.",
            ),
            17,
            muted,
        )
    else:
        text(
            24,
            38,
            tr("同一批智能体的两个方向", "Two contrasts on the same 24 roots"),
            26,
            weight=700,
        )
        for j, (name, unit, ticks, lo, val, hi) in enumerate(
            [
                (
                    tr(
                        "开放调用后新增的矿物对照",
                        "Additional mining contrasts with skill calls",
                    ),
                    tr("项 / 根", "per root"),
                    [-0.5, 0, 0.5, 1],
                    0.292,
                    0.583,
                    0.917,
                ),
                (
                    tr(
                        "保留条件经验后提前登记的步数",
                        "Steps saved by retaining context history",
                    ),
                    tr("步 / 目标", "steps per target"),
                    [-60, -30, 0, 30, 60],
                    -56.90,
                    -5.34,
                    40.21,
                ),
            ]
        ):
            y = 132 + j * 167

            def px(z):
                return 70 + 780 * (z - ticks[0]) / (ticks[-1] - ticks[0])

            color = green if j == 0 else ink
            text(24, y - 47, name, 21, ink, weight=600)
            text(
                895,
                y - 47,
                (
                    f"{val:+.3f}  [{lo:.3f}, {hi:.3f}]"
                    if not j
                    else f"{val:+.2f}  [{lo:.2f}, {hi:.2f}]"
                ),
                20,
                color,
                "end",
            )
            line(70, y, 850, y)
            for z in ticks:
                line(px(z), y - 22, px(z), y + 21, muted if not z else "#dbe4e9", 2)
                text(px(z), y + 46, f"{z:g}", 18, muted, "middle")
            interval(px, y, lo, val, hi, color)
            text(460, y + 74, unit, 17, muted, "middle")
        line(24, 216, 896, 216)
    parts.append("</g></svg>")
    (root / (fig + (".zh" if cn else ".en") + ".svg")).write_text(
        "\n".join(parts) + "\n"
    )


if __name__ == "__main__":
    for cn in (True, False):
        for fig in ("prediction", "feedback"):
            render(cn, fig)
