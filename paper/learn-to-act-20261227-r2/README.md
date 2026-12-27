# Learn to Act, Act to Learn: Connecting What Agents Know with What They Can Do

**学会行动，在行动中求知：连接智能体所知与所能**  
2026 年 12 月 27 日 · 第二次修订 · ICML 内部讨论稿，实验冻结，尚未投稿。

**供导师讨论的问题**　一项技能能让智能体接触原本难以观察的条件。什么样的观察能让它在下一次选择时少走弯路？

## 阅读与汇报

| 用途 | 打开文件 |
|---|---|
| 给老师汇报 | [逐页讲稿与实验矩阵](advisor.zh.md) · [12 页投屏版](talk.html) · [直接看第 10 页](talk.html#10) |
| 一次带走汇报材料 | [离线讨论包](learn-to-act-meeting.zip)，解压后用浏览器打开 talk.html 或 reader.html。两份 HTML 也能单独使用 |
| 对读与修改 | [逐段中英对读](reader.html) · [中文正文](manuscript.zh.md) · [英文正文](manuscript.en.md) · [中文附录](appendix.zh.md) · [英文附录](appendix.en.md) |
| 英文版式与源码 | [双栏校样](main.pdf) · [LaTeX 源包](learn-to-act-tex.zip) · [正文和附录的 TeX](main.tex) |
| 文献与作图 | [29 篇文献](references.md) · [BibTeX](references.bib) · [图的画法与外部论文原图](advisor.zh.md#每张图如何画老师先看哪一处) |
| 核验与复算 | [本轮工作记录](review.zh.md) · [前次证据选择](../learn-to-act-evidence-20261227.md) · [校验清单](COMPLETE.sha256) |

**汇报操作**　左右键或滑动翻页，N 键切换讲稿，Esc 隐藏讲稿。投屏共享时观众也能看到打开的讲稿，可用另一台设备单独开 Markdown。完整汇报约 12 分钟。时间有限时先讲 1、2、3、6、10、12 页。

## 读图顺序

图 4 最适合作为讨论起点。四种装备都能成功时，96 个配对中有 92 个收到建议，没有一个提前达标。只有一种装备可行时，480 个配对中只有 40 个收到建议，其中 20 个提前达标。图 3 解释早期行动如何改变这些建议所依赖的记录，图 1 解释为何同一项技能需要分别评价学习与使用。图 2 展示知识和技能何时共同影响执行。

| 位置 | 读图问题 | 中文图 | 英文图 |
|---|---|---|---|
| 正文图 1 | 同一状态变化给两个库各留下什么？ | [PNG](figures/01-framework.zh.png) · [SVG](figures/01-framework.zh.svg) | [PNG](figures/01-framework.en.png) · [SVG](figures/01-framework.en.svg) |
| 正文图 2 | 错误的规划条件何时挡住已经合格的技能？ | [PNG](figures/02-interaction.zh.png) · [SVG](figures/02-interaction.zh.svg) | [PNG](figures/02-interaction.en.png) · [SVG](figures/02-interaction.en.svg) |
| 正文图 3 | 取木、技术调用和保留工具条件分别改变了什么？ | [PNG](figures/03-access.zh.png) · [SVG](figures/03-access.zh.svg) | [PNG](figures/03-access.en.png) · [SVG](figures/03-access.en.svg) |
| 正文图 4 | 自然记录会在什么情况下帮到下一名学习者？ | [PNG](figures/04-advice.zh.png) · [SVG](figures/04-advice.zh.svg) | [PNG](figures/04-advice.en.png) · [SVG](figures/04-advice.en.svg) |
| 附录图 5 | 移动策略相对各基线和消融的预测收益有多大？ | [PNG](figures/05-movement.zh.png) · [SVG](figures/05-movement.zh.svg) | [PNG](figures/05-movement.en.png) · [SVG](figures/05-movement.en.svg) |
| 附录图 6 | 为何先取到石料的一方没有跨生命复现？ | [PNG](figures/06-trace.zh.png) · [SVG](figures/06-trace.zh.svg) | [PNG](figures/06-trace.en.png) · [SVG](figures/06-trace.en.svg) |
| 附录图 7 | 来源任务改善的是起点，还是练习带来的增量？ | [PNG](figures/07-start.zh.png) · [SVG](figures/07-start.zh.svg) | [PNG](figures/07-start.en.png) · [SVG](figures/07-start.en.svg) |

各实验的配对单位和操作接口单列。v30 的 15 臂结果承担移动策略的竞争比较。v34 至 v40 均为开发诊断，v40 及其覆盖分解属于事后分析。材料记忆、普通联合训练、一次成功记忆和计数探查均保留。当前证据支持按环节说明知识与执行如何相互影响。持续双向增强、整体超过计数和端到端节省交互仍未成立。

## 本地出版

原始段落在 `source/main.{zh,en}.md` 和 `source/appendix.{zh,en}.md`，讲稿在 `source/brief.json`、`source/guide.zh.md`、`source/notes.zh.md`。原图采用本地矢量绘制，数据输入为 [plots.json](source/plots.json)。双语阅读版使用离线 MathML 和内嵌 SVG。LaTeX 源包包含英文正文、附录、参考文献和七幅矢量图，编译时另用 [ICML 官方样式](https://icml.cc/Conferences/2027/AuthorInstructions)。

核验当前交付件只需在本目录执行 `sha256sum -c COMPLETE.sha256`。如需重新排版，先另存一份工作稿，保留本次快照。以下是规范服务器上的出版顺序，默认样式目录为 `tmp/icml-2027-1226`，也可设 `ICML_STYLE_DIR` 指向解压后的模板。图表核验需要规范目录中的上一版匿名汇总与原始报告，解压汇报包后无需运行。

```bash
cd /data/zl202621/KECRL
source scripts/storage_env.sh
paper_dir=paper/learn-to-act-20261227-r2
python -B "$paper_dir/refresh_data.py"
bash "$paper_dir/build_tex.sh"
python -B "$paper_dir/reader.py"
python -B "$paper_dir/brief.py"
python -B "$paper_dir/package.py"
```
