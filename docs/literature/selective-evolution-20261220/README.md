# KECRL　失败归因与选择性演化

2026 年 12 月 20 日定向文献审查。报告仅作研究设计建议，没有改变项目定义、实验结构、冻结记录或原有成绩。

- [阅读 PDF](assessment.pdf)　[Word 版](assessment.docx)　[Markdown 源稿](assessment.md)
- [可筛选竞争矩阵](competition.xlsx)　[文本索引与原文直链](references.md)　[题录 CSV](competition.csv)
- [解析示例图](decision.pdf)　[枚举验证](check_decision.py)

## 取证说明

本次使用网络与 arXiv 全文检索，沿原文标题、摘要、正文方法和参考方向补查。范围覆盖 1994 年至 2026 年 12 月 20 日实际可检索的部分工作。先以能威胁主要贡献的工作为锚点，再补直接替代方法、理论基础和近年 ICML 实例。共选 47 项，归类按本次比较用途，一项只记一次。题录为定位文献的第一作者索引，发表版本以原文为准。表中未被列为 ICML 的 arXiv 记录只按本次查到的版本归档，不用于估计会议论文占比。以主张相关性抽样，未做完整引文网络或付费库穷举。分组排序不能用于估计方法流行度或论文录用率。

检索词族包括 failure attribution + editable assets / counterfactual replay / selective repair、budgeted diagnosis + embodied self-improvement、novelty accommodation + symbolic planning + RL、skill recovery + concept learning、skill applicability + qualification / verification、active interrogation + action models、troubleshooting + value of information、decision regions + active testing、causal interventions + reachability、continual reinforcement learning + skill reuse。限定 proceedings.mlr.press 的检索重点覆盖 ICML 2024–2026，另查 icml.cc 的 2027 投稿、审稿和 AI 政策。不是每篇都进行了全文审阅。8 项针对关键段落核对，其他 39 项按原始摘要或论文集说明入表。

重点核对的段落如下。具体标号可能随版本变动，报告中的 R 编号链接到对应论文入口。

|编号|原文复查入口|重点|
|---|---|---|
|R01|[PRISM-RSI v1](https://arxiv.org/html/2612.08379v1)|第 4 节付费诊断与修改、算法、讨论与局限。核对固定选择、学习选择和脚本实验的差别。|
|R02|[DAAF v1](https://arxiv.org/html/2609.32498v1)|可替换资产、有效干预、部署输入和未决。|
|R03|[ReSYNC v2](https://arxiv.org/html/2606.18328v2)|技能与概念获取路径、第 6 节对课程和失败检测的假设。|
|R05|[PSN v2](https://arxiv.org/html/2601.03509v2)|分层故障定位、成熟度及回滚。|
|R06|[Skill-V v1](https://arxiv.org/html/2610.11781v1)|适用性过滤、修订证据门、限制。|
|R07|[UPS v1](https://arxiv.org/html/2602.22474v1)|语义和动作不确定性、校准与人工介入。|
|R30|[Differential Assessment](https://aair-lab.github.io/Publications/nvs_aaai22.pdf)|旧模型、漂移观测和主动问询的假设。|
|R38|[贝叶斯自适应规划](https://www.gatsby.ucl.ac.uk/~dayan/papers/guez_jair2013.pdf)|扩展状态和基于采样的规划。|

CodeRescue 的 [arXiv 记录](https://arxiv.org/abs/2607.19338) 显示撤回，未用于支撑主张。另一条 Predicate Bridges 检索线索只有局部索引且直接打开时被浏览器验证阻断，未计入核心矩阵。R04 依据 ICML 论文集摘要，未把无法访问的论文 PDF 当作全文核查。新稿提交前仍应复核重要预印本版本、正式题录和同时工作。

## 项目参照

材料中的项目数字使用用户指定 SSD 检出中以下既有记录。旧的 /data 同名检出版本落后。本文材料以 /data 为主存，另将同一份文献材料放在 SSD 检出的 docs/literature 对应子目录，便于从当前工作区阅读。没有同步或改写任何历史版本。

- PROJECT_BIBLE.md 第 6.2、6.3、6.6、7.4、8.4、9、10 节。
- docs/icml-stage3-2026-12-19.md、docs/icml-stage5-2026-12-19.md、docs/icml-stage6-2026-12-20.md。
- docs/alfworld-v5-formal-results-2026-12-17.md、docs/crafter-knowledge-formal-final-results-2026-12-05.md。
- paper/icml-cn-20261220/review.md、data/tables.json 和 data/overlap.json。旧稿不证明本次新问题。

## 复算和导出

在副本目录使用 Python 3 标准库执行 `python -B check_decision.py`，校验第 4 节决策边界。每组包含三种记录、两个世界下各自的四分之一网格概率、两套布尔许可和四种固定费用之一，穷举允许的确定性终止选择。总数为 15 × 15 × 64 × 4。该检查属于代数实现验证，不提供环境实验、统计显著性或算法新颖性证据。

在可写的解压副本中执行 `bash build.sh` 会从本目录源文件重新生成图表、工作簿、文本索引、PDF 和 Word。依赖 Python 3、openpyxl、Matplotlib、NumPy、Pandoc、XeLaTeX、Noto Serif/Sans CJK SC、Droid Sans Fallback 及 TeX Gyre 字体。本机使用 `PY=/opt/anaconda3/bin/python`。Word 未经桌面排版检查，以 PDF 为准。包内 SHA256SUMS 用于校验交付时文件，重新导出可能因时间信息和依赖版本产生不同摘要。
