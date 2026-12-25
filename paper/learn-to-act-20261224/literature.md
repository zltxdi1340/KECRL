# Learn to Act, Act to Learn · 文献调研与定位

检索截至 2026-12-24。按相同研究问题和可比决策筛选，覆盖原始论文、会议论文集、期刊与预印本。近作查至 12 月 22 日修订的 [Feng 等](https://arxiv.org/abs/2607.04409)。重点复核了选择性练习、分离迁移和程序库复用。以下为定向查新，时间按论文公开记录，预印本的结论按作者报告处理。[33 项带链接文献](references.md)和 [BibTeX](references.bib) 与中英文稿共用。

## 哪些主张已经有直接先例

|研究问题|最接近的工作|论文应如何定位|
|---|---|---|
|没有指定任务时，如何产生学习目标？|[IMGEP](https://www.jmlr.org/papers/v23/21-0808.html) 自动形成课程，[CURIOUS](https://proceedings.mlr.press/v97/colas19a.html) 按能力进度分配目标，[Jin 等](https://proceedings.mlr.press/v119/jin20d.html) 分开探索和后续奖励规划|以指定任务和取证动机开篇，紧接着承认自主目标已有深厚基础。将问题落在取得新行动方式之前如何估计它的取证机会。|
|为什么用预测评价探索？|[主动动力学估计](https://proceedings.mlr.press/v124/tarbouriech20a.html)、[主动世界模型](https://proceedings.mlr.press/v119/kim20e.html)、[Plan2Explore](https://proceedings.mlr.press/v119/sekar20a.html)、[EPIG](https://proceedings.mlr.press/v206/bickfordsmith23a.html) 区分学到的表示、模型不确定性与预测表现。[Malagón 等，2026 预印本](https://arxiv.org/abs/2609.07575) 用可泛化经验评价无外奖探索|明确读出器和目标题目分布。新位置、见到新材料与预测改善分开统计。|
|能否让好奇心与掌控能力共同指导探索？|[Mantiuk 等，CogSci 2025](https://escholarship.org/uc/item/0f04713z) 对照信息与控制动机。[Keller 等，2026 预印本](https://arxiv.org/abs/2611.13113) 在共同框架比较 24 项内在目标并分离世界模型与策略迁移。[Feng 等，2026 预印本](https://arxiv.org/abs/2607.04409) 研究主动探查与任务充分表示共同演化|分离迁移是强先例。本文具体操纵环境计数、风险等摘要和经资格验证的程序，再比较同一旧计数下的新增预测贡献。不可把通行邻格数称为信息论赋能。|
|练什么、预算投给谁？|[EES](https://arxiv.org/abs/2402.15025) 外推能力并预测任务成功。[Deliberate Practice，2026 预印本](https://arxiv.org/abs/2608.13415) 同时估计掌握时长与解锁计划的回报，求解预算最优分配|两者有任务分布或计划回报。本文对局部后续取证机会定价，分别比较学前价值与学后调用价值。在相同局部菜单中翻译评分原则，未运行原机器人的全局规划器。|
|技能能否主动拓展探索范围？|[深度技能图](https://proceedings.mlr.press/v139/bagaria21a.html) 和 [Bagaria 等，RLJ 2025](https://rlj.org/papers/bagaria2025intrinsically) 已学习可规划技能图并选择性练习。[2026 后续预印本](https://arxiv.org/abs/2609.36473) 研究子目标特征抽象。[针对性因果干预](https://proceedings.mlr.press/v267/khorasani25a.html) 利用子目标结构选择干预|我们的技能模板固定，知识输出是局部动作响应计数。独立测量程序资格、真实调用、紧随其后的有效样本及整段预测收益。|
|积累与复用能否形成闭环？|[Voyager](https://arxiv.org/abs/2305.16291)、[RoboSkill，2026 预印本](https://arxiv.org/abs/2609.37810) 已把可执行经验反馈给后续行动。[ProPlay，2026 预印本](https://arxiv.org/abs/2606.12780) 用程序世界模型预演行动。[Ye 等](https://arxiv.org/abs/2605.16143) 分析过早依赖先验，[Zhang 等](https://arxiv.org/abs/2604.18131) 以训练期下游反馈学习任务前探索|主要贡献写成对“信息有用”与“信息使采样更有用”的可复算区分。状态覆盖是过程指标，不能推出泛化优势。|

## 写入稿件的判断

1. 最接近方法贡献的是“在看不到障碍之后的结果时，为取证而练习”和“在具体位置为调用重新估值”的组合。联合使用好奇心与能力、技能库、分离迁移各有先例。
2. 最直接的证据缺口是固定对照同时改了两项规则。若要归因于某一项，应独立交叉两个开关，并保持原探针、风险与资格不变。禁调用和计数对照仍须作为独立强参照。
3. 一项有力的实验设计是对既有证据做逐检查点统一叠加。它能排除直接携带计数的机械优势，保留在线知识对整条轨迹的改变。旧计数只加一次。仍需区分继承整套知识与单个决策公式的效应。
4. 文献检索组合覆盖 intrinsic motivation、autotelic goals、active world model learning、option discovery、practice allocation、knowledge transfer、procedural memory、skill reuse、reward-free exploration。按论文原题、后续工作与项目页交叉追踪。检索到的邻近学科成果只在决策对象或评价方式一致时纳入正文。
