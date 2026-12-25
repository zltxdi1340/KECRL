# Learn to Act, Act to Learn: Skill Development and Evidence Gathering in Autonomous Agents

**学会行动，在行动中求知：自主智能体的技能发展与环境取证**

[中文正文](manuscript.zh.md) · [English manuscript](manuscript.en.md) · [中文附录](appendix.zh.md) · [English appendix](appendix.en.md) · [中英对照阅读器](reader.html) · [实验矩阵](../../docs/icml-experiment-matrix-2026-12-25.md)

这版 ICML 双语工作稿保留河岸问题，分别报告技能带来的取证机会、独立地图上的预测误差和新技术的学习速度。v30 为冻结预测研究，v34 是单独的技术探索诊断。此前以 v29 迁移为中心的[中英稿](../learn-to-act-20261224/README.md)原样保留。

This ICML working draft examines how skills shape access to evidence and whether past experience speeds up learning. The frozen prediction study and the natural crafting diagnostic use separate streams, policies and endpoints. Download the HTML reader for offline parallel reading. The Markdown versions render directly on GitHub.

## 阅读与复算

- [冻结预测结果](../../docs/icml-v30-20261225/results.md) · [移动分叉](../../docs/mars-v30-causal-20261225/results.md) · [自然技术流](../../docs/mars-feedback-v34-20261225/results.md) · [技术流审计](../../docs/mars-feedback-v34-20261225/reproduction.md)
- [参考文献](references.md) · [BibTeX](references.bib) · [前版调研记录](literature.md)。文献沿用 2026-12-24 的调研，未在本轮重新查新。会议排版、匿名化与文献版本复核尚待完成。
- 自本目录执行 `python build_figures.py` 和 `python build_reader.py`。前者使用实验报告中的汇总值重画双语 SVG，后者使用 Pandoc 与 Beautiful Soup 生成内嵌图表、公式和文献的离线 HTML 文件。两项构建均不需要训练数据。原始轨迹和依赖其哈希的审计回执保留在实验服务器。
