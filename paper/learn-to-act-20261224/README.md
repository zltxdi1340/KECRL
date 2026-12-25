# Learn to Act, Act to Learn

**学会行动，在行动中求知** · 2026-12-25 · KECRL v29

[中英对照阅读器](reader.html) 内嵌图表、MathML 公式、双方附录和 33 条参考文献。下载后用支持 MathML 的现代浏览器打开，可切换中文、英文和对照。The reader works offline. Choose either language or synchronized parallel text. External paper links require internet access.

|内容 / Contents|中文|English|
|---|---|---|
|正文 / Manuscript|[中文稿](manuscript.zh.md)|[English](manuscript.en.md)|
|附录 / Appendix|[A–F](appendix.zh.md)|[A–F](appendix.en.md)|
|参考文献 / References|[调研与定位](literature.md)|[References](references.md) · [BibTeX](references.bib)|

这是供作者讨论的双语 Markdown 初稿。图表、公式和结果在两版按顺序对齐。会议排版、匿名检查及最终页数尚未处理。审稿前需要将内部版本标识和复现索引换为可匿名访问的材料。主张只覆盖预设的局部响应读出，未将跨环境历史组件测试作为完整方法迁移。

## 复核材料 / Checks

- 原主实验为 64 根，补充交叉为 48 个新根，均使用已锁定 v29。两者分开分析。正文图 1 与 530、107、13 次事件为事后轨迹分析。
- 项目内复算入口为 `docs/kecrl-icml-final-v29-20261224/reproduction.md` 和 `docs/icml-v29-factorial-20261224/results.md`。其他环境的证据出处见 `docs/kecrl-icml-final-v29-20261224/evidence.md`，首根片段与完整事件定义见 `paper/kecrl-v29-cn-20261224/trajectory.md`。
- 在规范项目目录下按上述复算环境运行 `"$MP" -m experiments.plot_icml_v29_paper` 即可按回执重算图 1 和图 2。运行 `python paper/learn-to-act-20261224/build_reader.py` 由两版 Markdown 重建对照阅读器。已用 Pandoc 2.12、Beautiful Soup 和 Python 3.13 验证。
- The reading bundle contains the drafts, bibliography, editable figures and reader builder. Raw trajectories and original releases stay in the project archive. Appendix F reports both independent studies. The project records listed above identify the files.
