# KECRL 选择性演化文献索引

**范围**　截至 2026-12-20 的定向竞争审查。47 项工作和 6 个官方页面。非系统综述。未按录用与否估计成功概率。

**核对**　正文指核对原文方法或局限段落，含作者 PDF。其余只记来源摘要或论文集说明，不由摘要缺失推断论文没有实现某功能。

**题录**　arXiv 按初次上传年，表示本次引用版本，不断言未发表。ICML 共 16 项，含 R43 立场论文。年份不代表版本最后变更时间。

**优先级**　R01 至 R10 是最影响题目或方法辨识度的工作。列表顺序为阅读建议。比较建议由本项目提出。

**原则**　同接口迁移的基线只能称为受原作启发的对照。不同环境的分数无法直接排名。新方法和机制尚未实证。

## 近邻

**R01　[What Carries Forward After Failure? Budgeted Recursive Self-Improvement in Embodied Agents](https://arxiv.org/abs/2612.08379)**　Hanbo Ma · 2026 · arXiv · 正文核对

付费诊断与轻量恢复竞争环境预算，版本修改影响余下任务。　固定优先和学习路由均须比，观察先练能否改变以后可验证的命题。

**R02　[DAAF: From Failure Localization to Editable System Assets in LLM Agents](https://arxiv.org/abs/2609.32498)**　Xiaoyang Yuan · 2026 · arXiv · 正文核对

用替换回放训练资产级归因，允许不改或未决，部署时免反事实重放。　和同样使用开发干预标签的直接价值预测器比，单靠找错资产不新。

**R03　[Recover, Discover, Plan: Learning Skills and Concepts from Robot Failures](https://arxiv.org/abs/2606.18328)**　Bowen Li · 2026 · arXiv · 正文核对

从恢复策略和恢复经验中发明、细化关系谓词以改进规划。　固定能力表下检验为了取证先练技能的价值。不能主张首次联合学习。

**R04　[On Information Self-Locking in Reinforcement Learning for Active Reasoning of LLM agents](https://proceedings.mlr.press/v306/zou26b.html)**　Deyu Zou · 2026 · ICML · 摘要核对

动作选择与信念跟踪形成双向瓶颈，用方向性批评重加权轨迹。　区分当次信用分配与跨任务的合法知识写入。双向瓶颈本身已被研究。

**R05　[Evolving Programmatic Skill Networks](https://arxiv.org/abs/2601.03509)**　Haochen Shi · 2026 · arXiv · 正文核对

在 Crafter 等环境为程序技能定位故障，按成熟度更新并验证重构回滚。　加入按技能成熟度保护的局部更新，检查是否仍需环境反证。

**R06　[Skill-V: Verifiable Self-Evolving Skill Library for Interactive Agents](https://arxiv.org/abs/2610.11781)**　Jie Ma · 2026 · arXiv · 正文核对

在 ALFWorld 等环境用可证伪契约、历史回放和适用性筛选维护技能。　比较回放筛选和付费新资格。契约与筛选本身不能充当创新。

**R07　[When to Act, Ask, or Learn: Uncertainty-Aware Policy Steering](https://arxiv.org/abs/2602.22474)**　Jessie Yuan · 2026 · arXiv · 正文核对

按语义歧义和动作可行性选择执行、澄清或请求人类动作干预。　固定不提供人工标签，比双不确定性阈值路由。任务歧义不等同于环境规律错误。

**R08　[Diagnosis Before Recovery: Turning Agent Failures into Selective Self-Correction](https://arxiv.org/abs/2608.11772)**　Pan Wang · 2026 · arXiv · 摘要核对

在开发集剔除不匹配的恢复干预并冻结成本敏感决策，包含 ALFWorld。　同样允许开发集择优的静态策略，避免只打败无条件更新。

**R09　[Treating Reasoning as a Cost in Open-World Agentic Planning](https://arxiv.org/abs/2612.20708)**　Ron Berger · 2026 · arXiv · 摘要核对

比较在线重规划、回合后模型修订和统计验证，关注推理成本。　保留只重规划、只修规则及混合对照。令牌与环境步分列。

**R10　[Which Failure Does an Intervention Repair? When Agent Interventions Help, and Where Self-Evolving Skills Stall](https://arxiv.org/abs/2611.29290)**　Zihan Jin · 2026 · arXiv · 摘要核对

跨模型、技能、外层控制与预算做配对因子干预，观察正负效应与短规则。　先报告强手写技能和预算交互，再解释模型能力。

## 归因与修复

**R11　[Failure-Driven Workflow Refinement](https://proceedings.mlr.press/v306/zhang26f.html)**　Jusheng Zhang · 2026 · ICML · 摘要核对

按高密度失败模式修改工作流并验证停止。　与按失败频次排序比，在罕见但高代价的误改上检验差异。

**R12　[Localizing Emergent Failures in Agentic AI: Recovering Minimal Repair Families via Counterfactual Replay](https://arxiv.org/abs/2608.29228)**　Bingjie Li · 2026 · arXiv · 摘要核对

在限定依赖图内重放单项和联合改动，识别多个最小修复集。　真值可多解，单一故障分类准确率只作辅助。

**R13　[Attributing Agent Failures to Their History Needs an Executed Counterfactual: Toward a Reporting Standard](https://arxiv.org/abs/2611.05650)**　Egor Pakhomov · 2026 · arXiv · 摘要核对

主张冻结状态、更改历史并真实续跑来验证历史归因。　检验复原误差与配对外生任务键，不能把评判器意见当真值。

**R14　[Large Language Model Agents Are Not Always Faithful Self-Evolvers](https://proceedings.mlr.press/v306/zhao26aw.html)**　Weixiang Zhao · 2026 · ICML · 摘要核对

干预原始与压缩经验以测试智能体是否真正依赖经验。　屏蔽证据读出，但保持采集费用，检验方法是否只利用费用信号。

**R15　[When Planning Fails Despite Correct Execution: On Epistemic Calibration for LLM-Based Multi-Agent Systems](https://proceedings.mlr.press/v306/wang26ct.html)**　Zehao Wang · 2026 · ICML · 摘要核对

研究执行正确时仍因计划可行性判断失准而失败。　设纯重规划即可修复的情形，防止把所有失败都归入知识或技能。

**R16　[Robot Action Diagnosis and Experience Correction by Falsifying Parameterised Execution Models](https://arxiv.org/abs/2105.09599)**　Alex Mitrevski · 2021 · arXiv · 摘要核对

用动作前提约束诊断参数问题并引导经验修正。　参数纠错与机制撤回分开，加入局部参数修复基线。

**R17　[Why did I fail? A Causal-based Method to Find Explanations for Robot Failures](https://arxiv.org/abs/2204.04483)**　Maximilian Diehl · 2022 · arXiv · 摘要核对

由模拟数据学习因果贝叶斯网络，构造失败的对比解释。　区分可解释原因和实施后有效的修复。

**R18　[Don't Forget What You Just Learned: Self-Directed Repair Turns Agent Mistakes Into Lasting Lessons](https://arxiv.org/abs/2610.31846)**　Yuval Kansal · 2026 · arXiv · 摘要核对

将失败反思蒸馏成持久的轻量适配器并路由复用。　给技能侧相同的持久更新机会，冻结主模型不代表不耗算力。

## 神经符号与迁移

**R19　[RAPid-Learn: A Framework for Learning to Recover for Handling Novelties in Open-World Environments](https://arxiv.org/abs/2206.12493)**　Shivam Goel · 2022 · ICDL (作者标注) · 摘要核对

遇到新机制导致的执行障碍时，用规划知识学习恢复执行器。　加入失败后固定练技能再规划的恢复对照。

**R20　[Neuro-Symbolic World Models for Adapting to Open World Novelty](https://arxiv.org/abs/2301.06294)**　Jonathan Balloch · 2023 · arXiv · 摘要核对

以符号转移模型识别新异性，并通过模型模拟辅助策略适应。　比较先修模型再练策略，区分真实交互与想象样本。

**R21　[A Framework for Neurosymbolic Goal-Conditioned Continual Learning in Open World Environments](https://publications.ait.ac.at/en/publications/a-framework-for-neurosymbolic-goal-conditioned-continual-learning/)**　Pierrick Lorang · 2024 · IROS · 摘要核对

在连续新异事件下由规划器识别目标，配合目标条件学习。　必须含连续变化和回访，不能只做独立单次扰动。

**R22　[Symskill: Symbol and Skill Co-Invention for Data-Efficient and Reactive Long-Horizon Manipulation](https://arxiv.org/abs/2510.01661)**　Yifei Simon Shao · 2025 · arXiv · 摘要核对

从未切分示范联合学习谓词、算子和技能。　不以符号技能共存为新颖性，区分在线证据与离线示范。

**R23　[ASPIRE: Agentic /Skills Discovery for Robotics](https://arxiv.org/abs/2607.00272)**　Runyu Lu · 2026 · arXiv · 摘要核对

由闭环执行痕迹诊断和修复控制程序，逐步构建技能库。　把技能侧独立修复做强，避免只比较静态系统。

**R24　[Practice Makes Perfect: Planning to Learn Skill Parameter Policies](https://arxiv.org/abs/2402.15025)**　Nishanth Kumar · 2024 · arXiv · 摘要核对

外推练习后的熟练度，以未来任务分布评估练哪项技能。　比较直接练习收益与包含未来取证价值的练习收益。

**R25　[Bayesian Policy Reuse](https://arxiv.org/abs/1505.00284)**　Benjamin Rosman · 2015 · arXiv · 摘要核对

根据观察信号更新任务信念并选择库中策略。　把低成本检索与另付费扩域分开。

**R26　[Modular Lifelong Reinforcement Learning via Neural Composition](https://arxiv.org/abs/2207.00429)**　Jorge A. Mendez · 2022 · arXiv · 摘要核对

用可重用神经模块组合解决长期强化学习问题。　控制策略容量与结构，避免把模块化本身当成处理效应。

**R27　[XSkill: Continual Learning from Experience and Skills in Multimodal Agents](https://proceedings.mlr.press/v306/jiang26aq.html)**　Guanyu Jiang · 2026 · ICML · 摘要核对

把动作经验和任务级技能分流，依靠视觉观测提取和检索。　经验文本与经干预支持的环境机制含义不同。比较同接口双存储。

**R28　[Learning Task-Sufficient World Models by Synergizing Agentic Exploration and Structured Modeling](https://arxiv.org/abs/2607.04409)**　Fan Feng · 2026 · arXiv · 摘要核对

主动探查与任务相关世界模型学习形成闭环。　需证明技能改变合法取证范围的独立增量。

## 决策与取证

**R29　[Asking the Right Questions: Learning Interpretable Action Models Through Query Answering](https://arxiv.org/abs/1912.12613)**　Pulkit Verma · 2021 · AAAI (作者标注) · 摘要核对

使用分层询问学习黑盒智能体的关系动作模型。　区分智能体的内部模型与环境机制，比较区分性查询。

**R30　[Differential Assessment of Black-Box AI Agents](https://aair-lab.github.io/Publications/nvs_aaai22.pdf)**　Rashmeet Kaur Nayyar · 2022 · 作者 PDF · 正文核对

用旧模型和漂移后观测主动询问，选择性修订黑盒智能体模型。　用稀疏差异复核取代从头学习，测试合法干预不可达时的表现。

**R31　[Troubleshooting Under Uncertainty](https://www.microsoft.com/en-us/research/publication/troubleshooting-under-uncertainty/)**　David Heckerman · 1994 · MSR 技术报告 · 摘要核对

建立含观察、部件故障和动作效果不确定性的故障排查模型。　诊断和维修联合决策是经典问题。

**R32　[Near-Optimal Bayesian Active Learning with Noisy Observations](https://proceedings.neurips.cc/paper_files/paper/2010/hash/1e6e0a04d20f50967c64dac2d639a577-Abstract.html)**　Daniel Golovin · 2010 · NeurIPS · 摘要核对

在有噪昂贵测试中尽快确定等价决策类。　比较按成本削减决策歧义。先检查假设，不照搬近似保证。

**R33　[Near Optimal Bayesian Active Learning for Decision Making](https://proceedings.mlr.press/v33/javdani14.html)**　Shervin Javdani · 2014 · AISTATS · 摘要核对

支持重叠决策区域，目标是作出足够好的选择。　允许多种修复同时有效，停止条件不要求确定唯一病因。

**R34　[Efficient Online Learning for Optimizing Value of Information: Theory and Application to Interactive Troubleshooting](https://proceedings.mlr.press/r15/chen17a.html)**　Yuxin Chen · 2017 · UAI · 摘要核对

用抽样与后验学习低成本测试选择，讨论在线遗憾。　必须纳入按预期决策改善排序的强基线。

**R35　[Loss-Driven Bayesian Active Learning](https://proceedings.mlr.press/v300/huang26b.html)**　Zhuoyue Huang · 2026 · AISTATS · 摘要核对

以实际下游损失驱动贝叶斯主动采样。　按任务损失比较，不能只比较熵下降。

**R36　[Identifying Best Interventions through Online Importance Sampling](https://proceedings.mlr.press/v70/sen17a.html)**　Rajat Sen · 2017 · ICML · 摘要核对

在固定总预算和干预成本约束下识别最佳软干预。　区分已给定干预集合与需先习得技能才能执行的试验。

**R37　[Causal Curiosity: RL Agents Discovering Self-supervised Experiments for Causal Representation Learning](https://proceedings.mlr.press/v139/sontakke21a.html)**　Sumedh A Sontakke · 2021 · ICML · 摘要核对

主动执行实验，从轨迹识别环境变化因子。　避免把主动探查本身作为首创。

**R38　[Scalable and Efficient Bayes-Adaptive Reinforcement Learning Based on Monte-Carlo Tree Search](https://www.gatsby.ucl.ac.uk/~dayan/papers/guez_jair2013.pdf)**　Arthur Guez · 2013 · JAIR · 正文核对

在扩充的信念状态空间中，用蒙特卡洛树搜索近似贝叶斯自适应规划。　同预算通用搜索是关键反证。只改写成 POMDP 不足以构成新算法。

## 持续学习与评价

**R39　[When Do Skills Help Reinforcement Learning? A Theoretical Analysis of Temporal Abstractions](https://proceedings.mlr.press/v235/li24be.html)**　Zhening Li · 2024 · ICML · 摘要核对

在明确的确定性条件下研究解的可压缩性、技能与探索增益。　预言技能在何种条件下失效并作条件扫描。

**R40　[Tackling Non-Stationarity in Reinforcement Learning via Causal-Origin Representation](https://proceedings.mlr.press/v235/zhang24ah.html)**　Wanpeng Zhang · 2024 · ICML · 摘要核对

沿非平稳性的潜在因果来源学习稳定表示。　同时纳入环境变化和静态知识初始化错误，分开分析。

**R41　[Modularity in Reinforcement Learning via Algorithmic Independence in Credit Assignment](https://proceedings.mlr.press/v139/chang21b.html)**　Michael Chang · 2021 · ICML · 摘要核对

用反馈间算法独立性约束形式化模块化信用分配。　接口隔离不能自动推出独立性或最优性。

**R42　[Knowledge Retention in Continual Model-Based Reinforcement Learning](https://proceedings.mlr.press/v267/fu25f.html)**　Haotian Fu · 2025 · ICML · 摘要核对

在共享动力学、变化奖励的连续任务中研究世界模型的保持。　回访旧任务，把策略遗忘与环境已变分开。

**R43　[Position: Lifetime tuning is incompatible with continual reinforcement learning](https://proceedings.mlr.press/v267/mesbahi25a.html)**　Golnaz Mesbahi · 2025 · ICML 立场 · 摘要核对

指出用完整部署生涯调参再报告该生涯的偏差。　只在独立开发流定参，整体封存评测流。

**R44　[MEAL: A Benchmark for Continual Multi-Agent Reinforcement Learning](https://proceedings.mlr.press/v306/tomilin26a.html)**　Tristan Tomilin · 2026 · ICML · 摘要核对

用长序列多智能体基准发现短序列未显现的失败。　保留多段变化、延迟复现与回访，不能把单次适应当长期证据。

**R45　[The Cost of Commitment in Option-Based Hierarchical RL](https://proceedings.mlr.press/v306/lefebvre26a.html)**　Randy Lefebvre · 2026 · ICML · 摘要核对

研究选项持续时间、审议成本与动力学模型误差的权衡。　把验证支出与错误持续的未来代价放在同一决策内。

**R46　[When Replanning Becomes the Bottleneck: Budgeted Replanning for Embodied Agents](https://proceedings.mlr.press/v306/liu26fo.html)**　Shuaijun Liu · 2026 · ICML · 摘要核对

按令牌和时延约束决定是否重规划、选哪种模式。　加入只调整重规划的控制器，并单列物理环境步。

**R47　[CURIOUS: Intrinsically Motivated Modular Multi-Goal Reinforcement Learning](https://proceedings.mlr.press/v97/colas19a.html)**　Cédric Colas · 2019 · ICML · 摘要核对

在多目标学习中按学习进度调配练习并兼顾遗忘。　加入按能力改善选择练习的基线。

## ICML 官方材料

[G01 ReviewerInstructions](https://icml.cc/Conferences/2027/ReviewerInstructions)　技术可靠性、表达、重要性、原创性分开判断。既有技术的新组合可构成原创。

[G02 ContributionTypes](https://icml.cc/Conferences/2027/ContributionTypes)　主贡献类型选一项。方法走 General。若主贡献是诊断基准，评估数据集、评测和基准类别。

[G03 Dates](https://icml.cc/Conferences/2027/Dates)　摘要 2027-01-14，全文 01-22，均为 AoE。

[G04 CallForPapers](https://icml.cc/Conferences/2027/CallForPapers)　两阶段评审、双盲、八页正文。核对互审资格、费用与豁免。

[G05 AuthorInstructions](https://icml.cc/Conferences/2027/AuthorInstructions)　检查作者名单及匿名代码、影响声明、AI 披露位置。

[G06 UseOfGenerativeAIByAuthors](https://icml.cc/Conferences/2027/UseOfGenerativeAIByAuthors)　披露实质性 AI 参与和核实方式。若构成研究方法，还要在正文说明。
