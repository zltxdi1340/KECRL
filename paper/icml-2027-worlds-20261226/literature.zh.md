# 文献定位与新颖性判断

2026-12-26 · [投稿建议](README.md) · [英文相关工作](related.tex) · [23 项 BibTeX](references.bib)

下面按最可能改变论文定位的工作排序。会议和期刊优先使用正式出版页。只有 arXiv 信息的文献以预印本引用。检索覆盖技能发现、可供性、主动模型估计和具身探索，不能据此保证首创。

## 哪些论点已经有人提出

| 论文 | 已经覆盖的思想 | 新稿的回答 |
|---|---|---|
| [Metzen 与 Kirchner，2013](https://www.frontiersin.org/journals/neurorobotics/articles/10.3389/fnbot.2013.00011/full)，[Forestier 等，2022](https://www.jmlr.org/papers/v23/21-0808.html)，[CURIOUS，ICML 2019](https://proceedings.mlr.press/v97/colas19a.html) | 无明确外部任务时自主形成目标、积累技能、安排练习，已有长期积累。 | 放弃“首次将自主探索和技能发展结合”的说法。测量熟悉动作对下一次试验条件的影响。 |
| [Deep Skill Graphs，ICML 2021](https://proceedings.mlr.press/v139/bagaria21a.html)，[Bagaria 等，RLJ 2025](https://rlj.org/papers/bagaria2025intrinsically) | 交替发现技能、利用技能探索，并选择值得继续练的边。 | 改变已形成的库中哪些调用可用，对比可重复的响应和到访位置。二者可以反向变化。 |
| [Li 等，ICML 2024](https://proceedings.mlr.press/v235/li24be.html) | 讨论何时技能有益，区分探索收益和对已有数据的学习收益。 | 不重复泛问“技能何时有用”。本稿聚焦原语时长相同的技术规则如何改变采样，区分上游取木与最终采集。 |
| [Khetarpal 等，ICML 2020](https://proceedings.mlr.press/v119/khetarpal20a.html) | 动作可行性与选择集合会影响模型学习和规划。 | 同一份数据分别保留或忽略工具字段。观测条件的变化可能让合并预测对无镐样本更不准。 |
| [DECKARD，ICML 2023](https://proceedings.mlr.press/v202/nottingham23a.html)，[Voyager，TMLR 2024](https://openreview.net/pdf?id=P8E4Br72j3) | 前者已有验证子目标关系、学习模块化策略的循环，后者已有开放世界中的代码库与探索。 | 将“什么前置行为创造后续证据”变成配对开关，并与原语优先级对照。没有进行跨智能体性能排名。 |
| [Practice Makes Perfect，RSS 2024](https://arxiv.org/abs/2402.15025)，[Deliberate Practice，2026 预印本](https://arxiv.org/abs/2608.13415) | 已有根据未来任务成功率、计划回报和练习成本分配预算的方法。 | 保留以未来观测机会为目标的启发式评分。该评分没有独立胜出，不作最大创新。旧实验内的局部规则不等同于重现这些完整算法。 |
| [Plan2Explore，ICML 2020](https://proceedings.mlr.press/v119/sekar20a.html)，[Active World Model Learning，ICML 2020](https://proceedings.mlr.press/v119/kim20e.html)，[Active Model Estimation，UAI 2020](https://proceedings.mlr.press/v124/tarbouriech20a.html) | 预期新颖性、预测进展和转移误差已经可以直接驱动探索。 | 在相同策略历史上干预取证能力，给出逐个矿物、工具和探索流可核查的误差分解。 |
| [Efficient Exploration Is Enough](https://arxiv.org/abs/2609.07575)，[Building World Models from Intrinsic Motivation](https://arxiv.org/abs/2611.13113)，均为 2026 预印本 | 前者从可泛化经验定义探索效率，后者将内在动机、模型表征和下游控制联系起来。 | 不声称首次通过预测评估探索。新稿直接比较相同数据在保留及丢弃同一条件变量时的误差变化。 |

## 环境和评估

[Mars 的 NeurIPS 2024 原文](https://papers.neurips.cc/paper_files/paper/2024/hash/1fb6d0b52f5e41b11392841a66dbfe7d-Abstract-Datasets_and_Benchmarks_Track.html)讨论情境归纳推理。[Crafter](https://arxiv.org/abs/2109.06780)提供生存与能力评估背景。本稿只使用 Mars 默认世界的局部语义视图并扩展划水原语。测试方设置矿物和库存，行为策略看不到测试答案。不能把分数当作 Mars 原榜或像素输入成绩。

[MineExplorer，2026 预印本](https://arxiv.org/abs/2605.30931)适合在讨论目标组合和里程碑测评时引用。当前稿件直接统计环境响应，未将其列作对手。[Causal Curiosity](https://proceedings.mlr.press/v139/sontakke21a.html)讨论能区分潜在因素的实验。本文只把随机种子配对的策略开关解释为行为干预，无镐失败与持镐成功仍是被观察到的模式。没有把模块通过率用作环境因果规律。

## 值得模仿的写法

- [Li 等](https://proceedings.mlr.press/v235/li24be.html)把宏大问题缩到可定义的环境条件。本文对应地先写能力、取证和预测三个不同对象。
- [Khetarpal 等](https://proceedings.mlr.press/v119/khetarpal20a.html)从一个行动选择问题推进到模型学习。本文用砍树、制镐、采石给出同一条可干预链。
- [DECKARD](https://proceedings.mlr.press/v202/nottingham23a.html)把任务场景与模型修正关系写具体。本文让“有技能库就有帮助”的直觉与更简单的材料记忆正面对比。

这些选择来自具体论文与本项目的证据。ICML 官方要求的是论点清楚、研究有意义、证据可复核，并和前人工作说明差异，详见[征稿与评审标准](https://icml.cc/Conferences/2027/CallForPapers)。
